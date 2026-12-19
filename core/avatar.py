"""
Holographic AI head for the HUD centre — the thing that used to be a ring stack
with the assistant's name in the middle.

Design notes
------------
* **The face is real human geometry.** `core.avatar_mesh` builds the head around
  MediaPipe's canonical face model, so eyelids, nostrils, lips and cheekbones
  are measured anatomy rather than fitted curves. This renderer's whole job is
  to light it, pose it and animate it.
* **Software rendered, on purpose.** Everything is QPainter, so there is no
  OpenGL context, no shader compile, no GPU driver to disagree with us and no
  new pip dependency. It looks the same on a gaming rig, a 2013 laptop, a VM
  and a remote desktop session.
* **Lip-sync comes from the audio pipeline, not from the avatar.** `main.py`
  already computes a real RMS level off the PCM (`_pcm_level`) for both the mic
  and JARVIS's own output. The avatar just consumes that number, so there is no
  second audio path to fall out of sync. The mouth only tracks the level while
  JARVIS is *speaking* — during listening the same level drives the aura, so the
  head never lip-syncs to the user's voice.

The renderer is theme-agnostic: `paint()` takes its colours as arguments, which
is what lets the HueWheel accent picker retint the avatar for free.
"""

from __future__ import annotations

import math
import random

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QConicalGradient,
    QFont,
    QPixmap,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)

from core.avatar_mesh import JAW_MAX, JAW_PIVOT, get_head_mesh

# Perspective camera distance in head-half-heights. Large enough that the nose
# does not balloon, small enough to keep a sense of depth.
_CAM_D = 4.6

# Wireframe opacity buckets, so the whole lattice draws in a handful of batched
# drawLines() calls instead of one call per line.
_BUCKETS = 4
_MIN_ALPHA = 0.05

# Resolution of the surface-shading colour ramp. Banding across a filled facet
# is far more visible than banding in line alpha, so this is fine-grained — and
# being a lookup it costs nothing per face.
_LUT_N = 192

# How far the brows travel at full lift, in head-half-heights. Derived, not
# tuned: the brow-to-eye gap is 0.198 and a real raise covers about a third of
# it, then the drawn landmarks only carry half the rig weight.
_BROW_LIFT = 0.14

# Mouth timing, as time constants in seconds rather than per-frame fractions.
# A fixed per-frame lerp silently changes speed with the frame rate: the HUD
# runs at 60 Hz here, throttles its paint to 30, and drops to 20 when idle, so
# the same constant meant three different mouths. These do not.
#
# Shutting is the fastest of the three, and it is measured rather than chosen.
# A short closure occupies a single 20 ms schedule frame, so the mouth has one
# step to reach it: at 20 ms the jaw got a third of the way and the closure
# vanished, at 12 ms it arrives, and going below that changes nothing because
# the analysis window is then the limit, not the smoothing. Halving it doubled
# the closures the mouth visibly makes across a test paragraph, 5 of 21 to 10,
# with no loss of opening on the vowels. Only the return to rest, once talking
# has actually stopped, is leisurely.
_TAU_OPEN = 0.022  # jaw dropping toward a vowel
_TAU_SHUT = 0.012  # lips closing on a consonant, mid-word
_TAU_REST = 0.055  # settling back to rest after speech ends
_TAU_SHAPE = 0.018  # viseme openness following the schedule

# Only the microphone path needs a level floor: it has one coarse RMS and no way
# to tell speech from room tone. JARVIS's own voice arrives as a per-20 ms
# schedule whose silences are already silent, so it needs no floor and must not
# have one — a floor there swallows the gaps between words.
_MIC_FLOOR = 0.14

# How far below this voice's own loud level counts as a closure: -20 dB, which
# is what a stop consonant actually drops to. Expressed as a ratio so it holds
# at any speaker volume.
_CLOSE_FRAC = 0.10


def _rate(dt: float, tau: float) -> float:
    """Per-frame lerp factor for an exponential approach with time constant
    `tau`. Frame-rate independent: the motion takes the same wall-clock time at
    20, 30 or 60 fps, and a long frame catches up instead of stalling."""
    return 1.0 - math.exp(-dt / tau)


def _c(col: QColor, a: float) -> QColor:
    """Copy of `col` at alpha `a` (0-255, clamped)."""
    q = QColor(col)
    q.setAlpha(int(max(0.0, min(255.0, a))))
    return q


def _blend(bg: QColor, col: QColor, a: float) -> QColor:
    """`col` at alpha `a` pre-mixed onto `bg`, returned fully **opaque**.

    Qt's raster engine has a fast path for opaque antialiased lines and a much
    slower blended path for everything else — measured at 1.0 ms versus 2.9 ms
    for the same 780 lines. The HUD paints a flat background behind the avatar,
    so mixing the alpha in by hand is visually equivalent and three times cheaper.
    """
    f = max(0.0, min(1.0, a / 255.0))
    return QColor(
        int(bg.red() + (col.red() - bg.red()) * f),
        int(bg.green() + (col.green() - bg.green()) * f),
        int(bg.blue() + (col.blue() - bg.blue()) * f),
    )


# ── code rain ─────────────────────────────────────────────────────────────────
#
# Faint columns of falling code inside her silhouette, so she reads as a
# being made of data. Deliberately subtle: a shimmer under the face, never
# strong enough to compete with the eyes and mouth.

_RAIN_GLYPHS = "0123456789ABCDEF<>=+*:/"
_RAIN_ALPHA = 0.55  # overall strength; the face must stay the subject


class CodeRain:
    def __init__(self, columns: int = 34, rows: int = 52) -> None:
        self.columns, self.rows = columns, rows
        rnd = random.Random(7)
        self.heads = [rnd.uniform(-rows, rows) for _ in range(columns)]
        self.speeds = [rnd.uniform(7.0, 15.0) for _ in range(columns)]
        self.lengths = [rnd.randint(8, 18) for _ in range(columns)]
        self.grid = [[rnd.randrange(len(_RAIN_GLYPHS)) for _ in range(rows)] for _ in range(columns)]
        self._rnd = rnd
        self._atlas_key = None
        self._atlas: list[QPixmap] = []
        self._head_atlas: list[QPixmap] = []

    def step(self, dt: float, boost: float = 0.0) -> None:
        for c in range(self.columns):
            self.heads[c] += self.speeds[c] * dt * (1.0 + boost)
            if self.heads[c] - self.lengths[c] > self.rows:
                self.heads[c] = -self._rnd.uniform(0, self.rows * 0.5)
                self.speeds[c] = self._rnd.uniform(7.0, 15.0)
        # A few glyphs change each frame so the columns flicker as they fall.
        for _ in range(6):
            c = self._rnd.randrange(self.columns)
            self.grid[c][self._rnd.randrange(self.rows)] = self._rnd.randrange(len(_RAIN_GLYPHS))

    def _glyphs(self, cell: int, color: QColor) -> None:
        key = (cell, color.rgb())
        if key == self._atlas_key:
            return
        self._atlas_key = key
        font = QFont("Consolas")
        font.setPixelSize(max(6, int(cell * 0.95)))
        font.setBold(True)

        def bake(col: QColor) -> list[QPixmap]:
            out = []
            for ch in _RAIN_GLYPHS:
                pm = QPixmap(cell, cell)
                pm.fill(Qt.GlobalColor.transparent)
                g = QPainter(pm)
                g.setFont(font)
                g.setPen(col)
                g.drawText(QRectF(0, 0, cell, cell), Qt.AlignmentFlag.AlignCenter, ch)
                g.end()
                out.append(pm)
            return out

        self._atlas = bake(color)
        self._head_atlas = bake(QColor(255, 250, 235))

    def paint(self, p: QPainter, clip: QPainterPath, left: float, top: float, width: float, height: float,
              color: QColor, strength: float = 1.0) -> None:
        cell = max(6, int(width / self.columns))
        rows = min(self.rows, int(height / cell) + 1)
        self._glyphs(cell, color)
        p.save()
        p.setClipPath(clip, Qt.ClipOperation.IntersectClip)
        base = _RAIN_ALPHA * max(0.0, min(1.0, strength))
        for c in range(self.columns):
            x = left + c * cell
            head = self.heads[c]
            length = self.lengths[c]
            for k in range(length):
                row = int(head) - k
                if row < 0 or row >= rows:
                    continue
                fade = (1.0 - k / length) ** 1.6
                atlas = self._head_atlas if k == 0 else self._atlas
                p.setOpacity(base * (0.9 if k == 0 else 0.55 * fade))
                p.drawPixmap(int(x), int(top + row * cell), atlas[self.grid[c][row]])
        p.restore()


# ── hair ──────────────────────────────────────────────────────────────────────
#
# Long hair as 3D strands in head-local units (crown y = +1, chin y = -1), so it
# turns with the head. Each strand starts on the skull, drapes outside the
# head's width and hangs to the shoulders; a fringe sweeps across the forehead
# from a side part. Only the tips sway.

_HAIR_PTS = 8


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_hair(seed: int = 11):
    rnd = np.random.default_rng(seed)
    strands, phases = [], []
    s = np.linspace(0.0, 1.0, _HAIR_PTS)

    def drape(phi, elev, end_y, out_r, bulge):
        # Root on the cranium, then out past the head's width and down.
        rx, ry, rz, cyy, czz = 0.74, 0.88, 0.80, 0.12, -0.08
        root = np.array([
            rx * math.cos(elev) * math.sin(phi),
            cyy + ry * math.sin(elev),
            czz + rz * math.cos(elev) * math.cos(phi),
        ])
        dirx, dirz = math.sin(phi), math.cos(phi)
        y = root[1] + (end_y - root[1]) * s
        h0 = math.hypot(root[0], root[2] - czz)
        h = h0 + (out_r - h0) * _smooth(s * 2.2) + bulge * np.sin(np.pi * s) * 0.5
        pts = np.stack([dirx * h, y, czz + dirz * h], axis=1)
        pts[0] = root
        return pts

    # Back and side curtain.
    for _ in range(80):
        side = rnd.choice([-1.0, 1.0])
        phi = side * rnd.uniform(math.radians(48), math.radians(178))
        elev = rnd.uniform(math.radians(12), math.radians(80))
        end_y = rnd.uniform(-1.75, -1.35)
        strands.append(drape(phi, elev, end_y, rnd.uniform(0.80, 0.90), rnd.uniform(0.0, 0.06)))
    # Locks framing the face, falling in front of the shoulders.
    for _ in range(28):
        side = rnd.choice([-1.0, 1.0])
        phi = side * rnd.uniform(math.radians(58), math.radians(78))
        elev = rnd.uniform(math.radians(30), math.radians(70))
        strands.append(drape(phi, elev, rnd.uniform(-1.62, -1.25), rnd.uniform(0.76, 0.84), 0.02))
    # Fringe: from a side part over the forehead to the opposite temple.
    for i in range(20):
        f = i / 19.0
        p0 = np.array([0.16 + 0.05 * rnd.standard_normal(), 0.99, 0.10 + 0.40 * f])
        p1 = np.array([-0.05, 0.92, 0.70])
        p2 = np.array([-0.45, 0.70 - 0.10 * f, 0.62])
        p3 = np.array([-0.80, 0.25 - 0.45 * f, 0.30])
        b = s[:, None]
        pts = (1 - b) ** 3 * p0 + 3 * (1 - b) ** 2 * b * p1 + 3 * (1 - b) * b ** 2 * p2 + b ** 3 * p3
        strands.append(pts)
    # Crown cover: from the part line down both sides over the skull.
    for _ in range(28):
        side = rnd.choice([-1.0, 1.0])
        zr = rnd.uniform(-0.75, 0.35)
        p0 = np.array([0.14, 1.0, zr])
        p3 = np.array([side * 0.86, rnd.uniform(-0.2, 0.3), zr * 0.9 - 0.1])
        p1 = p0 + np.array([side * 0.35, 0.05, 0.0])
        p2 = p3 + np.array([0.0, 0.45, 0.0])
        b = s[:, None]
        pts = (1 - b) ** 3 * p0 + 3 * (1 - b) ** 2 * b * p1 + 3 * (1 - b) * b ** 2 * p2 + b ** 3 * p3
        strands.append(pts)
    for _ in strands:
        phases.append(rnd.uniform(0.0, 2 * math.pi))
    return np.array(strands, dtype=np.float32), np.array(phases, dtype=np.float32)


# ── Iron Man HUD effects ──────────────────────────────────────────────────────
#
# Everything that moves *around* the face rather than *in* it: the boot-up
# sequence, the targeting rings, the thinking radar and the speaking ripples.
# Kept apart from HoloAvatar so the face stays a face; the avatar only steps it
# and asks it to paint behind and in front of the portrait.

BOOT_SECONDS = 2.8
_RIPPLE_LIFE = 1.15
_RIPPLE_GAP = 0.28


def _ease_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def _phase(x: float, start: float, end: float) -> float:
    """0..1 progress of x through [start, end]."""
    return max(0.0, min(1.0, (x - start) / (end - start)))


class IronHudFx:
    def __init__(self) -> None:
        self.t = 0.0
        self.boot = 0.0  # 0..1 through the start-up sequence
        self.think = 0.0  # 0..1 smoothed "thinking" weight
        self.talk = 0.0  # 0..1 smoothed "speaking" weight
        self.level = 0.0  # 0..1 smoothed voice level
        self.spin = [0.0, 0.0, 0.0]  # ring angles, radians
        self.ripples: list[float] = []  # birth times
        self._last_ripple = -9.0

    def step(self, dt: float, state: str, speaking: bool, muted: bool, amp: float) -> None:
        self.t += dt
        self.boot = min(1.0, self.boot + dt / BOOT_SECONDS)
        thinking = str(state).upper() in ("THINKING", "PROCESSING")
        live = speaking and not muted

        def toward(cur, tgt, tau):
            return cur + (tgt - cur) * (1.0 - math.exp(-dt / tau))

        self.think = toward(self.think, 1.0 if thinking else 0.0, 0.25)
        self.talk = toward(self.talk, 1.0 if live else 0.0, 0.18)
        self.level = toward(self.level, amp, 0.08)

        speed = (0.25 if muted else 1.0) * (1.0 + 2.6 * self.think + 0.7 * self.talk)
        # Spinning up from rest during boot reads as the suit powering on.
        speed *= 0.15 + 0.85 * _ease_out(self.boot * 1.6)
        for i, rate in enumerate((0.42, -0.24, 0.15)):
            self.spin[i] = (self.spin[i] + rate * speed * dt) % (2 * math.pi)

        if live and amp > 0.22 and self.t - self._last_ripple >= _RIPPLE_GAP:
            self.ripples.append(self.t)
            self._last_ripple = self.t
        self.ripples = [b for b in self.ripples if self.t - b < _RIPPLE_LIFE]

    # ── painting ──────────────────────────────────────────────────────────────

    def paint_back(self, p, cx, cy, r, primary, accent, bg, muted: bool) -> None:
        """Rings and radar, behind the portrait."""
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setBrush(Qt.BrushStyle.NoBrush)
        hc = QPointF(cx, cy + 0.12 * r)  # rings centre on the head and shoulders
        energy = 0.55 + 0.25 * self.level + 0.2 * self.think
        draw_in = _ease_out(_phase(self.boot, 0.0, 0.45))
        if draw_in <= 0.0:
            p.restore()
            return
        col = accent if self.think > 0.5 and not muted else primary

        def arc(radius, start_rad, span_rad, width, alpha):
            rect = QRectF(hc.x() - radius, hc.y() - radius, radius * 2, radius * 2)
            p.setPen(QPen(_c(col, alpha), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
            p.drawArc(
                rect,
                int(math.degrees(start_rad) * 16),
                int(math.degrees(span_rad * draw_in) * 16),
            )

        # Ring 1: four heavy segments.
        r1 = 1.14 * r
        for k in range(4):
            arc(r1, self.spin[0] + k * math.pi / 2, math.radians(58), max(2.0, r * 0.022), 150 * energy)

        # Ring 2: a fine scale with long ticks every 30 degrees.
        r2 = 1.25 * r
        arc(r2, 0.0, 2 * math.pi, max(1.0, r * 0.004), 90 * energy)
        ticks = int(72 * draw_in)
        for k in range(ticks):
            a = self.spin[1] + k * math.radians(5)
            long_tick = k % 6 == 0
            inner = r2 - (0.045 if long_tick else 0.02) * r
            p.setPen(QPen(_c(col, (170 if long_tick else 95) * energy), max(1.0, r * 0.005)))
            p.drawLine(
                QPointF(hc.x() + math.cos(a) * inner, hc.y() - math.sin(a) * inner),
                QPointF(hc.x() + math.cos(a) * r2, hc.y() - math.sin(a) * r2),
            )

        # Ring 3: three uneven arcs and a pointer, turning slowly.
        r3 = 1.36 * r
        for start, span in ((0.0, 22), (0.9, 88), (3.3, 38)):
            arc(r3, self.spin[2] + start, math.radians(span), max(1.5, r * 0.012), 125 * energy)
        a = self.spin[2] + 0.9
        tip = QPointF(hc.x() + math.cos(a) * (r3 + 0.05 * r), hc.y() - math.sin(a) * (r3 + 0.05 * r))
        left = QPointF(hc.x() + math.cos(a + 0.05) * (r3 + 0.11 * r), hc.y() - math.sin(a + 0.05) * (r3 + 0.11 * r))
        right = QPointF(hc.x() + math.cos(a - 0.05) * (r3 + 0.11 * r), hc.y() - math.sin(a - 0.05) * (r3 + 0.11 * r))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(_c(accent, 200 * draw_in)))
        p.drawPolygon(QPolygonF([tip, left, right]))

        # Thinking: a radar sweep and three dots chasing round ring 2.
        if self.think > 0.02:
            sweep_a = math.degrees(self.t * 2.4) % 360
            cg = QConicalGradient(hc, sweep_a)
            cg.setColorAt(0.00, _c(accent, 120 * self.think))
            cg.setColorAt(0.12, _c(accent, 0))
            cg.setColorAt(1.00, _c(accent, 0))
            p.setBrush(QBrush(cg))
            p.drawEllipse(hc, r2, r2)
            for k in range(3):
                da = self.t * 3.1 + k * 0.32
                dot = QPointF(hc.x() + math.cos(da) * r2, hc.y() - math.sin(da) * r2)
                p.setBrush(QBrush(_c(accent, (230 - 60 * k) * self.think)))
                p.drawEllipse(dot, r * (0.022 - 0.005 * k), r * (0.022 - 0.005 * k))
        p.restore()

    def boot_clip(self, cx, cy, r) -> float | None:
        """Screen y the portrait is revealed down to, or None once booted."""
        reveal = _phase(self.boot, 0.18, 0.78)
        if reveal >= 1.0:
            return None
        top, bottom = cy - 1.08 * r, cy + 1.32 * r
        return top + (bottom - top) * _ease_out(reveal)

    def paint_front(self, p, cx, cy, r, primary, accent, bg, reactor_y: float | None = None) -> None:
        """Speaking ripples, the boot scan line and the power-on flash."""
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setBrush(Qt.BrushStyle.NoBrush)
        rc = QPointF(cx, cy + 1.14 * r if reactor_y is None else reactor_y)  # the reactor
        for born in self.ripples:
            age = (self.t - born) / _RIPPLE_LIFE
            radius = r * (0.08 + 0.95 * _ease_out(age))
            p.setPen(QPen(_c(accent, 190 * (1.0 - age) ** 1.6), max(1.0, r * 0.012 * (1.0 - age) + 1)))
            p.drawEllipse(rc, radius, radius * 0.92)

        scan_y = self.boot_clip(cx, cy, r)
        if scan_y is not None and self.boot > 0.18:
            grad = QLinearGradient(QPointF(0, scan_y - r * 0.08), QPointF(0, scan_y))
            grad.setColorAt(0.0, _c(primary, 0))
            grad.setColorAt(1.0, _c(primary, 110))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(grad))
            p.drawRect(QRectF(cx - 0.75 * r, scan_y - r * 0.08, 1.5 * r, r * 0.08))
            p.setPen(QPen(_c(QColor(255, 255, 255), 230), max(1.0, r * 0.006)))
            p.drawLine(QPointF(cx - 0.75 * r, scan_y), QPointF(cx + 0.75 * r, scan_y))

        flash = _phase(self.boot, 0.74, 0.86) * (1.0 - _phase(self.boot, 0.86, 1.0))
        if flash > 0.0:
            fr = r * (0.2 + 1.4 * _phase(self.boot, 0.74, 1.0))
            g = QRadialGradient(rc, fr)
            g.setColorAt(0.0, _c(QColor(255, 255, 255), 230 * flash))
            g.setColorAt(0.25, _c(accent, 160 * flash))
            g.setColorAt(1.0, _c(accent, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(g))
            p.drawEllipse(rc, fr, fr)
        p.restore()


class HoloAvatar:
    """Animated holographic head. One instance per HUD canvas.

    Lifecycle:
        av = HoloAvatar()
        av.step(dt, amp, speaking=..., muted=...)          # once per tick
        av.paint(painter, cx, cy, r, primary, accent, bg)  # once per frame
    """

    # True selects the smooth illustrated bust; False keeps the animated
    # geometry wireframe for the alternate technical look.
    shaded = True
    # "hologram": the 3D head model, lit and wired. "portrait": the flat
    # illustrated bust. The hologram is the default.
    style = "hologram"

    def __init__(self) -> None:
        mesh = get_head_mesh()
        self._v0 = mesh["verts"]
        self._n0 = mesh["normals"]
        self._jaw = mesh["jaw"]
        self._brow_w = mesh["brow"]
        self._lips_w = mesh["lips"]
        self._lip_c = mesh["lip_centre"]
        self._fade = mesh["fade"]
        self._f = mesh["faces"]
        self._fgroup = mesh["face_group"]
        self._fa, self._fb, self._fc = (self._f[:, i] for i in range(3))
        self._n_head = int(mesh["n_head"])
        # The hologram's glass skin: the lit ramp pre-mixed toward the
        # background, so it reads translucent while drawing as opaque fills.
        self._surface_gain = 1.0
        self._e0 = mesh["edges"][:, 0]
        self._e1 = mesh["edges"][:, 1]
        self._lm = mesh["landmarks"]
        # The inner-lip ring runs lower-lip left→right, then upper-lip back.
        # Splitting it lets the upper arc anchor a strip of teeth, which is what
        # keeps an open mouth from reading as a hole punched in the face.
        lips_in = mesh["landmarks"]["lips_in"]
        self._lip_up = np.concatenate([lips_in[10:], lips_in[:1]])

        # Crown (+1.0) down to the bottom of the neck, in head-half-heights.
        # Callers size the head to the room they have with this.
        self.SPAN = mesh["span"][0] - mesh["span"][1]

        self._lut_cache: list = []
        self._lut_key = None

        n = self._v0.shape[0]
        self._v = np.empty((n, 3), dtype=np.float32)

        self._t = 0.0
        self.fx = IronHudFx()
        self.rain = CodeRain()
        self._hair, self._hair_phase = build_hair()
        self._rot = np.eye(3, dtype=np.float32)
        self._muted = False
        self.lip_color = QColor("#ff3048")
        self._sway = 0.0  # integrated sway phase — see step()
        self._yaw = 0.0
        self._pitch = 0.0
        self._mouth = 0.0  # 0..1 smoothed jaw opening
        self._glow = 0.0  # 0..1 smoothed overall energy
        self._scan = -1.6  # vertical position of the energy sweep
        self._blink = 0.0  # 0 = open, 1 = shut
        self._blink_at = 3.0

        # ── expression ──────────────────────────────────────────────────────
        # Speech is not just a moving jaw. Brows ride the loudness envelope,
        # eyes widen with the brows, and the gaze flicks between fixation
        # points — those three are what make it read as talking rather than as
        # a puppet chewing.
        self._amp_slow = 0.0
        self._expr = 0.0
        self._expr_tgt = 0.0
        self._expr_at = 0.0
        self._brow = 0.0  # smoothed brow lift, -0.4 .. 1.2
        self._emph = 0.0  # syllable emphasis, drives the head nod
        self._gaze = [0.0, 0.0]
        self._gaze_tgt = [0.0, 0.0]
        self._gaze_at = 0.0

        # ── state expression ────────────────────────────────────────────────
        # The face is the fastest status indicator in the app: you read a gaze
        # before you read a word. Saccades orbit a bias that the assistant's
        # state moves — eyes off to the side while it thinks, back on you while
        # it listens, lids low while it sleeps.
        self._gaze_bias = [0.0, 0.0]
        self._bias_tgt = [0.0, 0.0]
        self._bias_at = 0.0
        self._lids = 1.0  # 1 = wide, 0 = shut; low while asleep
        self._brow_bias = 0.0  # concentration pulls the brows down
        self._glance = None  # (dx, dy, until_t) — a deliberate look

        # ── viseme ──────────────────────────────────────────────────────────
        # Loudness alone only answers "how far open", which is why an RMS-driven
        # mouth flaps rather than speaks. These two carry the *shape*: how open
        # the jaw is for this sound, and whether the lips are spread (/i/) or
        # rounded (/u/). They come from a formant read of the audio actually
        # being played — see `_pcm_visemes` in main.py.
        self._v_open = 1.0
        self._v_wide = 0.0
        self._wide = 0.0  # smoothed lip spread, -1 round .. +1 spread
        self._v_peak = 0.18  # running estimate of this voice's loud level

    # ── animation ───────────────────────────────────────────────────────────

    def _mouth_step(
        self,
        dt: float,
        amp: float,
        live: bool,
        v_open: float | None,
        v_level: float | None,
    ) -> None:
        """One increment of the jaw. Called once per viseme frame while JARVIS
        speaks, once per rendered frame otherwise."""
        if v_open is None:
            shape = 1.0
        else:
            self._v_open += (v_open - self._v_open) * _rate(dt, _TAU_SHAPE)
            shape = self._v_open

        if v_level is None:
            gated = max(0.0, (amp - _MIC_FLOOR) / (1.0 - _MIC_FLOOR))
            drive = (gated**0.6) * (shape**0.75)
        else:
            # Speech RMS spends most of its time well below full scale, so the
            # raw value alone would only ever half-open the jaw. Normalise it
            # against a running estimate of this voice's own loud level rather
            # than a constant: it then reads the same whether the user has the
            # volume low or the model happens to be speaking softly.
            self._v_peak = max(v_level, self._v_peak - dt * 0.55)
            ref = max(0.18, self._v_peak)
            # The floor is a fraction of this voice's own loud level, not a
            # fixed number, so it means the same thing at any volume and in any
            # language. A stop consonant drops 20 dB or more below the vowels
            # around it, which is this ratio — so a real closure lands at
            # exactly zero rather than at some small positive value the curve
            # would otherwise lift back up. That lift is what kept the mouth
            # from ever quite shutting between words.
            q = (v_level - _CLOSE_FRAC * ref) / (ref * (1.0 - _CLOSE_FRAC))
            drive = max(0.0, min(1.0, q)) ** 0.85 * (shape**0.75)

        target = min(1.0, drive) if live else 0.0
        if target > self._mouth:
            tau = _TAU_OPEN
        elif live:
            tau = _TAU_SHUT  # mid-word: a consonant, and it must shut now
        else:
            tau = _TAU_REST  # speech is over; settle, don't snap
        self._mouth += (target - self._mouth) * _rate(dt, tau)
        if self._mouth < 0.002:
            self._mouth = 0.0

    def step(
        self,
        dt: float,
        amp: float,
        speaking: bool = False,
        muted: bool = False,
        state: str = "",
        v_open: float | None = None,
        v_wide: float = 0.0,
        v_level: float | None = None,
        v_seq: list | None = None,
        v_hop: float = 0.02,
    ) -> None:
        """Advance the animation.

        `amp` is the 0..1 display audio level. `v_open` / `v_wide` / `v_level`
        are the viseme schedule's shape and true level for this instant; passing
        None falls back to loudness-only articulation, which is what the
        microphone path uses. `v_seq` is every schedule frame the last rendered
        frame spanned, so no closure is lost when the paint rate drops.
        """
        dt = max(0.001, min(0.10, float(dt)))
        self._t += dt
        t = self._t
        amp = max(0.0, min(1.0, float(amp)))
        live = speaking and not muted
        self._muted = muted
        self.fx.step(dt, state, speaking, muted, amp)
        self.rain.step(dt, boost=0.8 * self.fx.think + 0.4 * self.fx.talk)

        # Idle sway. The phase is *integrated* rather than taken as
        # sin(t * rate * speed): multiplying absolute time by a speed that
        # changes when JARVIS starts or stops talking jumps the phase by
        # t * rate * delta, which after a minute of uptime is several radians
        # and visibly teleports the head the instant a sentence ends.
        speed = (1.0 if not muted else 0.55) * (1.25 if live else 1.0)
        self._sway += dt * speed
        s = self._sway
        self._yaw = 0.26 * math.sin(s * 0.31) + 0.09 * math.sin(s * 0.73 + 1.3)
        self._pitch = 0.060 * math.sin(s * 0.23 + 0.7) + 0.024 * math.sin(s * 0.61)

        # Mouth. Which level is driving it matters more than any rate here.
        #
        # `v_level` is this 20 ms frame's own RMS, taken from the very audio
        # about to be heard, so its silences are real silences. `amp` is the
        # waveform display's level, and that one is a *peak hold*: it keeps the
        # loudest value it has seen and decays gently, on purpose, so the bars
        # do not stutter between audio chunks. Driving a mouth from a peak hold
        # is why the gaps between words never closed — the hold spans exactly
        # the consonant it was supposed to reveal. So the schedule drives the
        # jaw whenever there is one, and `amp` is left to the microphone path,
        # which has nothing better.
        # Advance the mouth once per *schedule* frame rather than once per
        # rendered frame. A bilabial closure lasts around 40 ms — two frames of
        # a 50 Hz schedule — and the HUD throttles its paint to 30 fps and to 20
        # when idle. Point-sampling at 20 fps steps 50 ms at a time, so a whole
        # closure can fall between two samples and simply never be seen; that is
        # information loss no smoothing constant can recover. Sub-stepping costs
        # a few float operations per frame and makes the mouth identical at 20,
        # 30 and 60 fps.
        # An empty list is meaningful and is not the same as None: it says a
        # schedule is playing but this tick landed inside a frame already
        # spoken. The mouth's clock is the schedule's, so the right thing then
        # is to do nothing. Re-stepping the same frame — which is what a
        # truthiness test here would do — advances the jaw twice for one 20 ms
        # of audio, and at 60 fps that alone made the mouth behave differently
        # than at 20.
        if v_seq is not None:
            for lv, op, _wd in v_seq:
                self._mouth_step(v_hop, amp, live, op, lv)
        else:
            self._mouth_step(dt, amp, live, v_open, v_level)

        # Syllable emphasis. Applied unconditionally: `_emph` decays to zero on
        # its own once the mouth closes, whereas gating it on `live` deleted the
        # whole offset in a single frame and snapped the head at sentence end.
        self._emph += (self._mouth - self._emph) * _rate(
            dt, 0.055 if self._mouth > self._emph else 0.32
        )
        self._pitch -= self._emph * 0.028
        self._yaw += 0.018 * math.sin(t * 1.7) * self._emph

        # Loudness envelope, deliberately lazier than the mouth: brows track the
        # shape of a phrase, not individual syllables.
        env = amp if live else 0.0
        self._amp_slow += (env - self._amp_slow) * _rate(
            dt, 0.16 if env > self._amp_slow else 0.36
        )

        if live:
            if t >= self._expr_at:
                self._expr_tgt = random.uniform(-0.35, 1.0)
                self._expr_at = t + 1.1 + 2.0 * random.random()
        else:
            self._expr_tgt = 0.0
            self._expr_at = t + 0.8
        self._expr += (self._expr_tgt - self._expr) * 0.075

        brow_t = 0.55 * self._amp_slow + 0.60 * self._expr + self._brow_bias
        self._brow += (max(-0.4, min(1.2, brow_t)) - self._brow) * 0.20

        # ── what the state does to the face ─────────────────────────────────
        st = (state or "").upper()
        thinking = st in ("THINKING", "PROCESSING")
        asleep = st in ("SLEEPING", "STANDBY", "OFFLINE")

        if thinking:
            # People look away to think, and hold it. The direction re-rolls
            # slowly so it reads as thought rather than as scanning.
            if t >= self._bias_at:
                self._bias_tgt = [
                    random.choice((-1.0, 1.0)) * random.uniform(0.45, 0.8),
                    random.uniform(0.25, 0.55),
                ]
                self._bias_at = t + 1.4 + 1.6 * random.random()
            brow_bias, lid_tgt = -0.28, 0.94
        elif asleep:
            self._bias_tgt = [0.0, -0.25]
            brow_bias, lid_tgt = -0.05, 0.22
        else:
            # LISTENING / idle / speaking: eyes come back to the user.
            self._bias_tgt = [0.0, 0.0]
            self._bias_at = 0.0
            brow_bias = 0.10 if st == "LISTENING" else 0.0
            lid_tgt = 1.0

        for i in (0, 1):
            self._gaze_bias[i] += (self._bias_tgt[i] - self._gaze_bias[i]) * 0.06
        self._lids += (lid_tgt - self._lids) * 0.08
        self._brow_bias += (brow_bias - self._brow_bias) * 0.06

        # Gaze: saccades are near-instant jumps between fixations, and they get
        # more frequent when there is something to say. While thinking they slow
        # right down — a darting eye reads as nervous, not thoughtful.
        if t >= self._gaze_at:
            reach = 0.9 if live else (0.35 if thinking else 0.55)
            self._gaze_tgt = [
                random.uniform(-1.0, 1.0) * reach,
                random.uniform(-1.0, 1.0) * reach * 0.55,
            ]
            if live:
                self._gaze_at = t + 0.55 + 1.7 * random.random()
            elif thinking:
                self._gaze_at = t + 1.8 + 2.4 * random.random()
            else:
                self._gaze_at = t + 1.3 + 2.8 * random.random()

        # A deliberate glance (something appeared on screen) overrides the
        # wandering for a moment, then hands control back.
        if self._glance is not None:
            gx, gy, until = self._glance
            if t < until:
                self._gaze_tgt = [gx, gy]
            else:
                self._glance = None

        for i, b in enumerate(self._gaze_bias):
            tgt = max(-1.0, min(1.0, self._gaze_tgt[i] + b))
            self._gaze[i] += (tgt - self._gaze[i]) * 0.30

        # Lips lead the jaw slightly in real speech, so they track a touch
        # faster; they also relax to neutral the moment the voice stops.
        wide_t = v_wide if (live and v_open is not None) else 0.0
        self._wide += (max(-1.0, min(1.0, wide_t)) - self._wide) * _rate(dt, 0.030)

        self._glow += ((0.0 if muted else amp) - self._glow) * (
            0.35 if (0.0 if muted else amp) > self._glow else 0.10
        )

        self._scan += dt * (0.55 + 1.5 * self._glow)
        if self._scan > 1.35:
            self._scan = -1.75

        if self._blink > 0.0:
            self._blink = max(0.0, self._blink - dt * 8.5)
        elif t >= self._blink_at:
            # Concentration suppresses blinking; a sleeping face has no need of
            # it at all, since the lids are already down.
            if asleep:
                self._blink_at = t + 6.0
            else:
                self._blink = 1.0
                gap = 5.5 if thinking else 3.4
                self._blink_at = t + gap + 3.1 * random.random()

    def glance(self, dx: float, dy: float, hold: float = 1.1) -> None:
        """Look deliberately somewhere for `hold` seconds, then wander again.

        Used when something appears on screen: a face that looks at what just
        showed up tells the user it landed, without a word being spoken.
        """
        self._glance = (
            max(-1.0, min(1.0, float(dx))),
            max(-1.0, min(1.0, float(dy))),
            self._t + max(0.1, float(hold)),
        )

    # ── posing ──────────────────────────────────────────────────────────────

    def _pose(self):
        """Jaw drop, brow lift and head rotation, applied to the real geometry."""
        v = self._v
        np.copyto(v, self._v0)

        if self._brow > 0.004 or self._brow < -0.004:
            # The brow-to-eye gap is 0.198 head-half-heights and a real raise
            # moves a third of it. The old 0.045 — halved again by the landmark
            # weights, which average 0.5 — worked out to six pixels on a 250 px
            # head, which is to say invisible.
            v[:, 1] += self._brow_w * (self._brow * _BROW_LIFT)

        if abs(self._wide) > 0.01 and self._mouth > 0.0:
            # Spread pulls the corners out and flattens the lips back; rounding
            # draws them in and pushes them forward into a purse.
            k = self._lips_w * (self._wide * self._mouth)
            v[:, 0] += k * (v[:, 0] - self._lip_c[0]) * 0.55
            v[:, 1] += k * (v[:, 1] - self._lip_c[1]) * 0.30
            v[:, 2] -= k * 0.055

        if self._mouth > 0.004:
            px, py, pz = JAW_PIVOT
            ang = self._jaw * (self._mouth * JAW_MAX)
            ca, sa = np.cos(ang), np.sin(ang)
            dy = v[:, 1] - py
            dz = v[:, 2] - pz
            v[:, 1] = py + dy * ca - dz * sa
            v[:, 2] = pz + dy * sa + dz * ca

        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)
        m = np.array(
            [
                [cy, 0.0, sy],
                [sp * sy, cp, -sp * cy],
                [-cp * sy, sp, cp * cy],
            ],
            dtype=np.float32,
        )

        self._rot = m
        return v @ m.T, self._n0 @ m.T

    # ── rendering ───────────────────────────────────────────────────────────

    def _lut(self, bg: QColor, primary: QColor):
        """Cached ramp of opaque surface brushes from `bg` to `primary`."""
        key = (bg.rgb(), primary.rgb(), self._surface_gain)
        if self._lut_key != key:
            self._lut_cache = [
                QBrush(_blend(bg, primary, self._surface_gain * 255.0 * (i + 0.5) / _LUT_N))
                for i in range(_LUT_N)
            ]
            self._lut_key = key
        return self._lut_cache

    def paint(
        self,
        p: QPainter,
        cx: float,
        cy: float,
        r: float,
        primary: QColor,
        accent: QColor,
        bg: QColor | None = None,
    ) -> None:
        """Draw the avatar with its head centre at (cx, cy).

        `r` is the head's half-height in pixels — the caller owns the layout, so
        the HUD can fit the head to whatever room the status line leaves it.
        """
        if bg is None:
            bg = QColor(0, 0, 0)
        amp = self._glow

        # ── aura ────────────────────────────────────────────────────────────
        ar = r * 1.95
        grad = QRadialGradient(cx, cy, ar)
        grad.setColorAt(0.00, _c(primary, 34 + 66 * amp))
        grad.setColorAt(0.38, _c(primary, 20 + 40 * amp))
        grad.setColorAt(1.00, _c(primary, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(grad))
        p.drawEllipse(QRectF(cx - ar, cy - ar, ar * 2, ar * 2))

        if self.style == "hologram":
            self._paint_hologram(p, cx, cy, r, primary, accent, bg, amp)
            return

        if self.shaded:
            self.fx.paint_back(p, cx, cy, r, primary, accent, bg, self._muted)
            reveal_to = self.fx.boot_clip(cx, cy, r)
            if reveal_to is None:
                self._paint_portrait(p, cx, cy, r, primary, accent, bg, amp)
            elif reveal_to > cy - 1.08 * r:
                p.save()
                p.setClipRect(QRectF(cx - 2.0 * r, cy - 1.2 * r, 4.0 * r, reveal_to - (cy - 1.2 * r)))
                self._paint_portrait(p, cx, cy, r, primary, accent, bg, amp)
                p.restore()
            self.fx.paint_front(p, cx, cy, r, primary, accent, bg)
            return

        verts, norms = self._pose()
        # ── project ─────────────────────────────────────────────────────────
        w = _CAM_D - verts[:, 2]
        np.maximum(w, 0.35, out=w)
        k = (_CAM_D / w) * r
        xs = cx + verts[:, 0] * k
        ys = cy - verts[:, 1] * k

        self._paint_wire(p, xs, ys, norms, verts, primary, bg, amp)
        self._paint_features(p, xs, ys, norms, r, primary, accent, bg, amp)

    def _paint_portrait(
        self,
        p: QPainter,
        cx: float,
        cy: float,
        r: float,
        primary: QColor,
        accent: QColor,
        bg: QColor,
        amp: float,
    ) -> None:
        """Smooth, illustrated hologram bust with human proportions."""

        def pt(x, y):
            return QPointF(cx + x * r, cy - y * r)

        def closed(commands):
            out = QPainterPath()
            out.moveTo(pt(*commands[0]))
            for c in commands[1:]:
                if len(c) == 6:
                    out.cubicTo(pt(*c[:2]), pt(*c[2:4]), pt(*c[4:]))
                else:
                    out.lineTo(pt(*c))
            out.closeSubpath()
            return out

        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)

        # Long hair falls behind the head and past the shoulders. It is drawn
        # first so the neck, shoulders and face all sit in front of it.
        sway = math.sin(self._t * 0.9) * 0.012
        back_hair = closed(
            [
                (0.0, 1.02),
                (0.40, 1.03, 0.62, 0.74, 0.62, 0.30),
                (0.63, -0.15, 0.58 + sway, -0.62, 0.66 + sway, -1.12),
                (0.40, -1.02, 0.30, -0.80, 0.24, -0.58),
                (0.0, -0.40),
                (-0.24, -0.58),
                (-0.30, -0.80, -0.40, -1.02, -0.66 + sway, -1.12),
                (-0.58 + sway, -0.62, -0.63, -0.15, -0.62, 0.30),
                (-0.62, 0.74, -0.40, 1.03, 0.0, 1.02),
            ]
        )
        bh = QLinearGradient(pt(0.0, 1.0), pt(0.0, -1.12))
        bh.setColorAt(0.0, _blend(bg, primary, 112))
        bh.setColorAt(0.65, _blend(bg, primary, 70))
        bh.setColorAt(1.0, _blend(bg, primary, 22))
        p.setBrush(QBrush(bh))
        p.drawPath(back_hair)

        shoulders = closed(
            [
                (-0.14, -0.60),
                (-0.20, -0.88, -0.42, -0.97, -0.52, -1.20),
                (0.0, -1.29),
                (0.52, -1.20),
                (0.42, -0.97, 0.20, -0.88, 0.14, -0.60),
            ]
        )
        p.setBrush(QBrush(_blend(bg, primary, 76)))
        p.drawPath(shoulders)
        neck = closed(
            [
                (-0.13, -0.50),
                (-0.13, -0.76, -0.18, -0.90, -0.27, -1.02),
                (0.0, -1.08),
                (0.27, -1.02),
                (0.18, -0.90, 0.13, -0.76, 0.13, -0.50),
            ]
        )
        ng = QLinearGradient(pt(-0.2, -0.5), pt(0.2, -1.0))
        ng.setColorAt(0.0, _blend(bg, primary, 115))
        ng.setColorAt(0.55, _blend(bg, primary, 52))
        ng.setColorAt(1.0, _blend(bg, primary, 82))
        p.setBrush(QBrush(ng))
        p.drawPath(neck)

        # A small reactor glows at the collarbone; it brightens as she talks.
        rc = pt(0.0, -1.14)
        rr = r * 0.055
        glow = QRadialGradient(rc, rr * 2.6)
        glow.setColorAt(0.0, _c(accent, 150 + 90 * amp))
        glow.setColorAt(0.45, _c(accent, 55 + 60 * amp))
        glow.setColorAt(1.0, _c(accent, 0))
        p.setBrush(QBrush(glow))
        p.drawEllipse(rc, rr * 2.6, rr * 2.6)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(primary, 215), max(1.0, r * 0.009)))
        p.drawEllipse(rc, rr, rr)
        p.setPen(QPen(_c(accent, 230), max(1.0, r * 0.006)))
        p.drawEllipse(rc, rr * 0.55, rr * 0.55)
        p.setPen(Qt.PenStyle.NoPen)

        # High cheekbones taper into a soft, narrow jaw and a gentle chin.
        face = closed(
            [
                (0.0, 0.90),
                (0.28, 0.91, 0.45, 0.70, 0.46, 0.38),
                (0.48, 0.10, 0.42, -0.22, 0.28, -0.48),
                (0.19, -0.64, 0.09, -0.74, 0.0, -0.75),
                (-0.09, -0.74, -0.19, -0.64, -0.28, -0.48),
                (-0.42, -0.22, -0.48, 0.10, -0.46, 0.38),
                (-0.45, 0.70, -0.28, 0.91, 0.0, 0.90),
            ]
        )
        fg = QLinearGradient(pt(-0.4, 0.55), pt(0.38, -0.48))
        fg.setColorAt(0.0, _blend(bg, primary, 128))
        fg.setColorAt(0.48, _blend(bg, primary, 90))
        fg.setColorAt(1.0, _blend(bg, primary, 58))
        p.setBrush(QBrush(fg))
        p.drawPath(face)

        for side in (-1, 1):
            cheek = QRadialGradient(pt(side * 0.26, -0.08), r * 0.30)
            cheek.setColorAt(0.0, _c(primary, 30 + 18 * amp))
            cheek.setColorAt(1.0, _c(primary, 0))
            p.setBrush(QBrush(cheek))
            p.drawEllipse(
                QRectF(cx + (side * 0.26 - 0.3) * r, cy - 0.22 * r, 0.6 * r, 0.6 * r)
            )

        # Front hair: a side part, a fringe swept across the forehead, and two
        # long locks framing the cheeks that fall to the shoulders.
        hair = closed(
            [
                (-0.47, 0.30),
                (-0.53, 0.72, -0.32, 0.98, 0.04, 0.99),
                (0.32, 1.00, 0.52, 0.78, 0.48, 0.34),
                (0.44, 0.52, 0.30, 0.66, 0.10, 0.70),
                (-0.06, 0.73, -0.22, 0.60, -0.33, 0.48),
                (-0.40, 0.40, -0.44, 0.34, -0.47, 0.30),
            ]
        )
        hg = QLinearGradient(pt(-0.3, 0.98), pt(0.3, 0.42))
        hg.setColorAt(0.0, _blend(bg, primary, 150))
        hg.setColorAt(0.55, _blend(bg, primary, 92))
        hg.setColorAt(1.0, _blend(bg, primary, 46))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(hg))
        p.drawPath(hair)
        for side in (-1, 1):
            lock = closed(
                [
                    (side * 0.47, 0.34),
                    (side * 0.52, 0.00, side * 0.44, -0.40, side * (0.50 + sway), -0.92),
                    (side * 0.40, -0.80, side * 0.36, -0.40, side * 0.39, -0.05),
                    (side * 0.42, 0.20, side * 0.43, 0.28, side * 0.47, 0.34),
                ]
            )
            p.setBrush(QBrush(_blend(bg, primary, 96)))
            p.drawPath(lock)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(primary, 120), max(1.0, r * 0.007)))
        for x0, bend in ((-0.22, 0.10), (0.02, 0.14), (0.24, 0.10)):
            strand = QPainterPath()
            strand.moveTo(pt(x0 - 0.08, 0.95))
            strand.cubicTo(pt(x0, 0.95), pt(x0 + bend, 0.82), pt(x0 + bend * 1.4, 0.66))
            p.drawPath(strand)
        for side in (-1, 1):
            strand = QPainterPath()
            strand.moveTo(pt(side * 0.50, 0.55))
            strand.cubicTo(
                pt(side * 0.56, 0.10), pt(side * 0.50, -0.40), pt(side * (0.57 + sway), -0.95)
            )
            p.drawPath(strand)

        # Faint code rain through her hair, face and shoulders.
        silhouette = QPainterPath(back_hair)
        silhouette = silhouette.united(shoulders).united(neck).united(face).united(hair)
        self.rain.paint(
            p, silhouette, cx - 0.70 * r, cy - 1.06 * r, 1.40 * r, 2.36 * r,
            primary, strength=0.0 if self._muted else 1.0,
        )
        p.setOpacity(1.0)

        # Existing eye state, gaze and brow movement remain live.
        visibility = max(0.035, 1.0 - self._blink)
        eye_y, eye_w = 0.16, 0.19
        eye_h = 0.052 * visibility
        for side in (-1, 1):
            ex = side * (0.205 + self._yaw * 0.055)
            brow = QPainterPath()
            lift = self._brow * 0.025
            brow.moveTo(pt(ex - side * 0.10, eye_y + 0.11 + lift))
            brow.cubicTo(
                pt(ex - side * 0.04, eye_y + 0.165 + lift),
                pt(ex + side * 0.04, eye_y + 0.175 + lift),
                pt(ex + side * 0.11, eye_y + 0.12 + lift),
            )
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(_c(primary, 165), max(1.0, r * 0.008)))
            p.drawPath(brow)
            eye = QRectF(
                cx + (ex - eye_w / 2) * r,
                cy - (eye_y + eye_h / 2) * r,
                eye_w * r,
                max(1.0, eye_h * r),
            )
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(_blend(bg, primary, 44)))
            p.drawEllipse(eye)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(_c(primary, 205), max(1.0, r * 0.012)))
            p.drawArc(eye, 180 * 16, 180 * 16)
            p.setPen(QPen(_c(primary, 240), max(1.2, r * 0.018)))
            p.drawArc(eye, 0, 180 * 16)
            if visibility > 0.25:
                outer_x = ex + side * eye_w / 2
                lash = QPainterPath()
                lash.moveTo(pt(outer_x - side * 0.01, eye_y + eye_h * 0.15))
                lash.cubicTo(
                    pt(outer_x + side * 0.02, eye_y + eye_h * 0.4),
                    pt(outer_x + side * 0.035, eye_y + eye_h * 0.7 + 0.01),
                    pt(outer_x + side * 0.05, eye_y + eye_h * 0.6 + 0.025),
                )
                p.setPen(QPen(_c(primary, 225), max(1.0, r * 0.011)))
                p.drawPath(lash)
            if visibility > 0.25:
                pupil = pt(
                    ex + self._gaze[0] * eye_w * 0.18,
                    eye_y + self._gaze[1] * eye_h * 0.18,
                )
                iris = max(1.4, r * 0.027)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(_c(accent, 90)))
                p.drawEllipse(pupil, iris * 1.45, iris * 1.45 * visibility)
                p.setBrush(QBrush(_c(accent, 245)))
                p.drawEllipse(pupil, iris * 0.68, iris * 0.68 * visibility)
                p.setBrush(QBrush(QColor(235, 255, 250, 220)))
                p.drawEllipse(
                    QPointF(pupil.x() - iris * 0.2, pupil.y() - iris * 0.25), 1.0, 1.0
                )

        nose = QPainterPath()
        nose.moveTo(pt(-0.012, 0.06))
        nose.cubicTo(pt(-0.02, -0.04), pt(-0.05, -0.14), pt(-0.06, -0.19))
        nose.cubicTo(pt(-0.055, -0.235), pt(-0.025, -0.245), pt(0.0, -0.24))
        nose.cubicTo(pt(0.03, -0.245), pt(0.055, -0.235), pt(0.06, -0.19))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(primary, 120), max(1.0, r * 0.008)))
        p.drawPath(nose)
        p.setPen(QPen(_c(bg, 205), max(1.0, r * 0.012)))
        for side in (-1, 1):
            p.drawArc(
                QRectF(
                    cx + (side * 0.058 - 0.025) * r, cy + 0.188 * r, 0.05 * r, 0.028 * r
                ),
                205 * 16,
                130 * 16,
            )

        opening = max(0.0, min(1.0, self._mouth))
        mouth_y = -0.43
        mouth_w = 0.15 + 0.022 * self._wide
        mouth_h = 0.045 + 0.070 * opening
        lips = QPainterPath()
        lips.moveTo(pt(-mouth_w, mouth_y))
        lips.cubicTo(
            pt(-mouth_w * 0.55, mouth_y + 0.040),
            pt(-mouth_w * 0.30, mouth_y + 0.062),
            pt(0.0, mouth_y + 0.038),
        )
        lips.cubicTo(
            pt(mouth_w * 0.30, mouth_y + 0.062),
            pt(mouth_w * 0.55, mouth_y + 0.040),
            pt(mouth_w, mouth_y),
        )
        lips.cubicTo(
            pt(mouth_w * 0.55, mouth_y - mouth_h),
            pt(-mouth_w * 0.55, mouth_y - mouth_h),
            pt(-mouth_w, mouth_y),
        )
        # Lips keep their own red in every state (the accent turns gold while
        # listening); only a muted assistant greys them with everything else.
        lip = accent if self._muted else self.lip_color
        lip_tone = _blend(_blend(bg, primary, 90), lip, 120 + 40 * opening)
        p.setBrush(QBrush(lip_tone))
        p.setPen(QPen(_c(lip, 200), max(1.0, r * 0.009)))
        p.drawPath(lips)
        p.setPen(QPen(_c(bg, 150), max(1.0, r * 0.006)))
        p.drawLine(pt(-mouth_w * 0.85, mouth_y + 0.002), pt(mouth_w * 0.85, mouth_y + 0.002))
        if opening > 0.08:
            cavity = QPainterPath()
            cavity.addEllipse(
                QRectF(
                    cx - mouth_w * 0.64 * r,
                    cy - (mouth_y + mouth_h * 0.24) * r,
                    mouth_w * 1.28 * r,
                    max(1.0, mouth_h * 0.58 * r),
                )
            )
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(_blend(bg, primary, 24)))
            p.drawPath(cavity)
            teeth = QPainterPath()
            teeth.addRoundedRect(
                QRectF(
                    cx - mouth_w * 0.45 * r,
                    cy - (mouth_y + mouth_h * 0.14) * r,
                    mouth_w * 0.90 * r,
                    max(1.0, mouth_h * 0.18 * r),
                ),
                max(1.0, r * 0.008),
                max(1.0, r * 0.008),
            )
            p.setBrush(QBrush(_blend(bg, primary, 175)))
            p.drawPath(teeth)

        # A quiet scanning glint replaces the permanent triangle lattice.
        p.save()
        p.setClipPath(face)
        p.setPen(QPen(_c(primary, 28 + 20 * amp), max(1.0, r * 0.012)))
        p.drawLine(pt(-0.53, self._scan), pt(0.53, self._scan))
        p.restore()
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(primary, 108 + 35 * amp), max(1.0, r * 0.009)))
        p.drawPath(face)
        p.restore()

    def _project(self, pts, cx, cy, r):
        w = _CAM_D - pts[..., 2]
        w = np.maximum(w, 0.35)
        k = (_CAM_D / w) * r
        return cx + pts[..., 0] * k, cy - pts[..., 1] * k

    def _paint_hair(self, p, hx, hy, depth, mask, primary, bg, r, alpha) -> None:
        """Strands as line segments, batched into a few brightness groups.

        One drawLines call per group instead of one path per strand: the hair
        was two thirds of the frame when each strand was its own path.
        """
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        near = np.clip(0.55 + depth[idx] * 0.6, 0.25, 1.0)
        group = np.minimum((near * 4).astype(np.int32), 3)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for g in range(4):
            sel = idx[group == g]
            if sel.size == 0:
                continue
            x0, y0 = hx[sel, :-1].ravel(), hy[sel, :-1].ravel()
            x1, y1 = hx[sel, 1:].ravel(), hy[sel, 1:].ravel()
            quad = np.stack([x0, y0, x1, y1], axis=1).tolist()
            pen = QPen(_c(primary, alpha * (g + 0.5) / 4.0), 1.0)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.drawLines([QLineF(a, b, c, d) for a, b, c, d in quad])

    def _paint_bust(self, p, cx, cy, r, primary, accent, bg, amp, neck_y) -> float:
        """Shoulders under the neck and the reactor at the collarbone."""
        def pt(u, v):
            return QPointF(cx + u * r, neck_y + v * r)

        bust = QPainterPath(pt(-0.36, -0.20))
        bust.cubicTo(pt(-0.42, 0.05), pt(-0.85, 0.10), pt(-1.10, 0.42))
        bust.lineTo(pt(1.10, 0.42))
        bust.cubicTo(pt(0.85, 0.10), pt(0.42, 0.05), pt(0.36, -0.20))
        bust.closeSubpath()
        g = QLinearGradient(pt(0, -0.2), pt(0, 0.42))
        g.setColorAt(0.0, _c(primary, 120))
        g.setColorAt(0.6, _c(primary, 60))
        g.setColorAt(1.0, _c(primary, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawPath(bust)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(primary, 150), max(1.0, r * 0.008)))
        edge = QPainterPath(pt(-1.10, 0.42))
        edge.cubicTo(pt(-0.85, 0.10), pt(-0.42, 0.05), pt(-0.36, -0.20))
        p.drawPath(edge)
        edge = QPainterPath(pt(1.10, 0.42))
        edge.cubicTo(pt(0.85, 0.10), pt(0.42, 0.05), pt(0.36, -0.20))
        p.drawPath(edge)

        return neck_y + 0.12 * r

    def _paint_reactor(self, p, cx, ry, r, primary, accent, amp) -> None:
        rc = QPointF(cx, ry)
        rr = r * 0.07
        glow = QRadialGradient(rc, rr * 2.8)
        glow.setColorAt(0.0, _c(accent, 150 + 90 * amp))
        glow.setColorAt(0.45, _c(accent, 55 + 60 * amp))
        glow.setColorAt(1.0, _c(accent, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(glow))
        p.drawEllipse(rc, rr * 2.8, rr * 2.8)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(primary, 215), max(1.0, r * 0.008)))
        p.drawEllipse(rc, rr, rr)
        p.setPen(QPen(_c(accent, 230), max(1.0, r * 0.006)))
        p.drawEllipse(rc, rr * 0.55, rr * 0.55)

    def _paint_hologram(self, p, cx, cy, r, primary, accent, bg, amp) -> None:
        verts, norms = self._pose()
        xs, ys = self._project(verts, cx, cy, r)

        # Hair, posed with the head; only the lower part of each strand sways.
        hair = self._hair.copy()
        sway = np.sin(self._t * 0.9 + self._hair_phase)[:, None] * 0.03
        tip = np.linspace(0.0, 1.0, _HAIR_PTS)[None, :] ** 2
        hair[:, :, 0] += sway * tip
        hair[:, :, 2] += sway * tip * 0.5
        hair = hair @ self._rot.T
        hx, hy = self._project(hair, cx, cy, r)
        depth = hair[:, :, 2].mean(axis=1)
        behind = depth < 0.05

        self.fx.paint_back(p, cx, cy, r, primary, accent, bg, self._muted)
        reveal_to = self.fx.boot_clip(cx, cy, r)
        p.save()
        if reveal_to is not None:
            p.setClipRect(QRectF(cx - 2.5 * r, cy - 1.6 * r, 5.0 * r, max(0.0, reveal_to - (cy - 1.6 * r))))

        neck_y = cy + 1.20 * r
        self._paint_hair(p, hx, hy, depth, behind, primary, bg, r, 120)
        reactor_y = self._paint_bust(p, cx, cy, r, primary, accent, bg, amp, neck_y)

        # A see-through glass head: the lit surface at partial opacity, the
        # full lattice over it, brightest at the silhouette.
        self._surface_gain = 0.62
        self._paint_surface(p, xs, ys, norms, verts, primary, bg, amp)
        self._surface_gain = 1.0
        self._paint_wire(p, xs, ys, norms, verts, primary, bg, amp)

        n_head = self._n_head
        head = QPainterPath()
        head.addEllipse(QRectF(
            float(xs[:n_head].min()), float(ys[:n_head].min()),
            float(xs[:n_head].max() - xs[:n_head].min()), float(ys[:n_head].max() - ys[:n_head].min()),
        ))
        self.rain.paint(
            p, head, float(xs[:n_head].min()), float(ys[:n_head].min()),
            float(xs[:n_head].max() - xs[:n_head].min()), float(ys[:n_head].max() - ys[:n_head].min()),
            primary, strength=0.0 if self._muted else 0.8,
        )
        p.setOpacity(1.0)

        self._paint_features(p, xs, ys, norms, r, primary, accent, bg, amp)
        self._paint_hair(p, hx, hy, depth, ~behind, primary, bg, r, 150)
        self._paint_reactor(p, cx, reactor_y, r, primary, accent, amp)
        p.restore()
        self.fx.paint_front(p, cx, cy, r, primary, accent, bg, reactor_y=reactor_y)

    def _paint_surface(
        self, p: QPainter, xs, ys, norms, verts, primary: QColor, bg: QColor, amp: float
    ) -> None:
        """Fill the camera-facing triangles so the head reads as a lit volume."""
        a, b, c = self._fa, self._fb, self._fc

        # Interpolate the mesh's smoothed vertex normals per facet. Flat
        # triangle normals exposed every polygon in the low-resolution source
        # model, even when no wire was drawn; averaged normals keep the nose,
        # cheekbones and brow readable without the faceted, armor-like look.
        fn = norms[a] + norms[b] + norms[c]
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9)

        nz = fn[:, 2]
        area = np.abs(
            (xs[b] - xs[a]) * (ys[c] - ys[a]) - (xs[c] - xs[a]) * (ys[b] - ys[a])
        )
        vis = np.flatnonzero((nz > 0.015) & (area > 3.0))
        if vis.size == 0:
            return
        fn = fn[vis]
        nz = nz[vis]

        ax, ay = xs[a][vis], ys[a][vis]
        bx, by = xs[b][vis], ys[b][vis]
        cxx, cyy = xs[c][vis], ys[c][vis]

        # A rim term for the glass edge plus a key light high on the left. The
        # light leans off-axis on purpose: weight it towards the camera and
        # every front-facing facet returns the same value, which is a flat mask.
        fres = np.clip(1.0 - nz, 0.0, 2.0) ** 1.7
        lam = np.clip(fn[:, 0] * -0.55 + fn[:, 1] * 0.50 + nz * 0.52, 0.0, 1.0)
        if self._surface_gain < 1.0:
            # Hologram: a softer, wraparound light so no side drops to black.
            bright = 0.42 + 0.26 * fres + 0.42 * lam
        else:
            bright = 0.26 + 0.20 * fres + 0.66 * lam**1.05
        bright *= (self._fade[a][vis] + self._fade[b][vis] + self._fade[c][vis]) / 3.0
        bright *= 0.88 + 0.24 * amp

        idx = np.clip((bright * _LUT_N).astype(np.int32), 0, _LUT_N - 1)

        # Far facets first: the neck passes behind the jaw and the head is not
        # convex around the chin.
        # Sort far-to-near, but group first: neck facets all draw before head
        # facets, because the two meshes interpenetrate and a pure depth sort
        # interleaves them into a torn seam.
        fz = (verts[a, 2][vis] + verts[b, 2][vis] + verts[c, 2][vis]) * (1.0 / 3.0)
        order = np.argsort(self._fgroup[vis] * 1000.0 + fz, kind="stable")
        tris = np.stack([ax, ay, bx, by, cxx, cyy], axis=1)[order].tolist()
        shade = idx[order].tolist()
        lut = self._lut(bg, primary)

        # Aliased fills: adjacent antialiased polygons leave hairline seams, and
        # the interior of a tiled surface has no silhouette worth smoothing —
        # the antialiased wireframe drawn afterwards covers the outline.
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.setPen(Qt.PenStyle.NoPen)
        last = -1
        for q, sh in zip(tris, shade):
            if sh != last:
                p.setBrush(lut[sh])
                last = sh
            p.drawPolygon(
                QPolygonF([QPointF(q[0], q[1]), QPointF(q[2], q[3]), QPointF(q[4], q[5])])
            )
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    def _paint_wire(
        self, p: QPainter, xs, ys, norms, verts, primary: QColor, bg: QColor, amp: float
    ) -> None:
        nz = norms[:, 2]
        fres = np.abs(1.0 - np.abs(nz)) ** 1.5
        if self.shaded:
            # The lit surface underneath is opaque, so back-facing edges would
            # float on top of the face — cull them and let the wire read as
            # structure lines over skin.
            front = nz > -0.05
            va = np.where(front, 0.10 + 0.42 * fres, 0.0)
            va += 0.30 * np.exp(-(((verts[:, 1] - self._scan) / 0.13) ** 2)) * front
        else:
            va = np.where(nz < 0.0, 0.13 + 0.26 * fres, 0.28 + 0.72 * fres)
            va += 0.42 * np.exp(-(((verts[:, 1] - self._scan) / 0.13) ** 2))
        va *= self._fade * (0.80 + 0.45 * amp)

        ea = 0.5 * (va[self._e0] + va[self._e1])
        keep = np.flatnonzero(ea > _MIN_ALPHA)
        if keep.size == 0:
            return

        # Sort by opacity bucket once so each bucket is a contiguous *slice* of
        # one QLineF list; masking and rebuilding per bucket cost more than the
        # drawing itself.
        bucket = np.clip((ea[keep] * _BUCKETS).astype(np.int32), 0, _BUCKETS - 1)
        order = np.argsort(bucket, kind="stable")
        keep = keep[order]
        bounds = np.searchsorted(bucket[order], np.arange(_BUCKETS + 1))

        e0, e1 = self._e0[keep], self._e1[keep]
        quad = np.stack([xs[e0], ys[e0], xs[e1], ys[e1]], axis=1).tolist()
        lines = [QLineF(q[0], q[1], q[2], q[3]) for q in quad]

        skin = _blend(bg, primary, 132) if self.shaded else bg
        p.setBrush(Qt.BrushStyle.NoBrush)
        for b in range(_BUCKETS):
            lo, hi = int(bounds[b]), int(bounds[b + 1])
            if hi <= lo:
                continue
            seg = lines[lo:hi]
            a = 255.0 * min(1.0, (b + 0.5) / _BUCKETS)
            if self.shaded:
                # These sit on lit skin, so pre-mix against a representative
                # *skin* tone rather than the background — same fast opaque
                # path, and the lines still read as highlights over the face.
                p.setPen(QPen(_blend(skin, primary, a * 0.75), 1.0))
            else:
                p.setPen(QPen(_blend(bg, primary, a), 1.0))
            p.drawLines(seg)

    # ── face ────────────────────────────────────────────────────────────────

    def _ring(self, xs, ys, idx) -> QPolygonF:
        return QPolygonF(
            [QPointF(float(x), float(y)) for x, y in zip(xs[idx], ys[idx])]
        )

    def _paint_features(
        self,
        p: QPainter,
        xs,
        ys,
        norms,
        r: float,
        primary: QColor,
        accent: QColor,
        bg: QColor,
        amp: float,
    ) -> None:
        """Eyes, brows and the mouth cavity, drawn from the real landmark rings.

        The canonical model's eyes and lips are closed skin — the geometry gives
        the *shape* of the lids and mouth but no opening, so the openings are
        painted here, exactly on the landmarks that bound them.
        """
        face = max(0.0, math.cos(self._yaw) * math.cos(self._pitch)) ** 2
        if face < 0.02:
            return

        lm = self._lm
        vis = 1.0 - self._blink

        # ── eyes ────────────────────────────────────────────────────────────
        for key in ("eye_l", "eye_r"):
            idx = lm[key]
            ex, ey = xs[idx], ys[idx]
            mid_y = float(ey.mean())
            if vis < 0.999:
                ey = mid_y + (ey - mid_y) * max(0.04, vis)
            poly = QPolygonF([QPointF(float(a), float(b)) for a, b in zip(ex, ey)])

            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(_blend(bg, primary, 22)))  # socket shadow
            p.drawPolygon(poly)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(_c(primary, 210 * face), 1.3))  # lid line
            p.drawPolygon(poly)

            if vis > 0.35:
                br = poly.boundingRect()
                gx = br.center().x() + self._gaze[0] * br.width() * 0.16
                gy = br.center().y() + self._gaze[1] * br.height() * 0.20
                cpt = QPointF(gx, gy)
                rad = min(br.height() * 0.62, br.width() * 0.20)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(_c(accent, (70 + 60 * amp) * face * vis)))
                p.drawEllipse(cpt, rad, rad * vis)  # iris
                p.setBrush(QBrush(_c(accent, 245 * face * vis)))
                p.drawEllipse(cpt, rad * 0.42, rad * 0.42 * vis)  # pupil

        # ── lashes: a bold upper lid and a flick at the outer corner ───────
        if vis > 0.3:
            for key, outward in (("eye_l", 1.0), ("eye_r", -1.0)):
                idx = lm[key]
                ex, ey = xs[idx], ys[idx]
                mid_y = float(ey.mean())
                upper = [(float(a), float(b)) for a, b in zip(ex, ey) if b <= mid_y]
                upper.sort()
                if len(upper) >= 3:
                    lid = QPainterPath(QPointF(*upper[0]))
                    for q in upper[1:]:
                        lid.lineTo(QPointF(*q))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.setPen(QPen(_c(primary, 245 * face), max(1.6, r * 0.012)))
                    p.drawPath(lid)
                    # The outer corner is the end of the lid furthest from the nose.
                    ox, oy = upper[-1] if (upper[-1][0] - upper[0][0]) * outward > 0 else upper[0]
                    direction = 1.0 if ox > float(ex.mean()) else -1.0
                    flick = QPainterPath(QPointF(ox, oy))
                    flick.quadTo(QPointF(ox + direction * r * 0.03, oy - r * 0.005),
                                 QPointF(ox + direction * r * 0.05, oy - r * 0.035))
                    p.setPen(QPen(_c(primary, 230 * face), max(1.2, r * 0.009)))
                    p.drawPath(flick)

        # ── brows ───────────────────────────────────────────────────────────
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(primary, 150 * face), 1.7))
        for key in ("brow_l", "brow_r"):
            idx = lm[key]
            p.drawPolyline(self._ring(xs, ys, idx))

        # ── mouth ───────────────────────────────────────────────────────────
        inner = self._ring(xs, ys, lm["lips_in"])
        open_h = inner.boundingRect().height()

        # Red lips: the outer lip ring filled, the opening cut out of it.
        lip = accent if self._muted else self.lip_color
        lips_path = QPainterPath()
        lips_path.addPolygon(self._ring(xs, ys, lm["lips_out"]))
        lips_path.closeSubpath()
        hole = QPainterPath()
        hole.addPolygon(inner)
        hole.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(_blend(bg, lip, 200 * face)))
        p.drawPath(lips_path.subtracted(hole) if self._mouth > 0.02 else lips_path)

        p.setPen(Qt.PenStyle.NoPen)
        if self._mouth > 0.02:
            # The cavity is dark but never pure black — a black oval on a glowing
            # head reads as a hole, not a mouth. Tinting it with the theme keeps
            # it part of the hologram.
            p.setBrush(QBrush(_blend(bg, primary, 16 + 26 * self._mouth)))
            p.drawPolygon(inner)

            # Upper teeth: a bright strip hanging from the upper lip. It is the
            # single cheapest thing that makes an open mouth look like speech.
            ux, uy = xs[self._lip_up], ys[self._lip_up]
            th = open_h * 0.30
            pts = [QPointF(float(x), float(y)) for x, y in zip(ux, uy)]
            pts += [
                QPointF(float(x), float(y) + th) for x, y in zip(ux[::-1], uy[::-1])
            ]
            p.setBrush(QBrush(_blend(bg, primary, 150 + 60 * self._mouth)))
            p.drawPolygon(QPolygonF(pts))

            # A warm pool at the back of the throat, strongest when wide open.
            p.setBrush(QBrush(_c(accent, 40 * self._mouth * face)))
            p.drawPolygon(inner)

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(primary, (150 + 70 * self._mouth) * face), 1.3))
        p.drawPolygon(inner)  # lip edge
        p.setPen(QPen(_c(lip, 230 * face), 1.2))
        p.drawPolygon(self._ring(xs, ys, lm["lips_out"]))
