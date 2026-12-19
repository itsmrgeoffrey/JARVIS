"""
Armour helmet for the HUD's command-centre corner.

An original design, drawn in code: a domed red shell with a gold centre crest,
one V-shaped visor that glows, a vented gold mouth guard and two side disks.
It powers on after the face boots, its visor brightens with the assistant's
voice, and a scan runs across the visor while it thinks. Three small status
bars under it read as the suit's systems.

Everything is QPainter with colours passed in, like core.avatar, so the theme
and accent picker retint it for free.
"""

from __future__ import annotations

import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)

# When, as a share of the face's boot, the helmet starts to power on.
POWER_ON_FROM = 0.55


def _c(col: QColor, a: float) -> QColor:
    out = QColor(col)
    out.setAlpha(max(0, min(255, int(a))))
    return out


def _mix(a: QColor, b: QColor, f: float) -> QColor:
    f = max(0.0, min(1.0, f))
    return QColor(
        int(a.red() + (b.red() - a.red()) * f),
        int(a.green() + (b.green() - a.green()) * f),
        int(a.blue() + (b.blue() - a.blue()) * f),
    )


def paint_helmet(
    p: QPainter,
    x: float,
    y: float,
    size: float,
    primary: QColor,
    accent: QColor,
    bg: QColor,
    t: float,
    boot: float = 1.0,
    level: float = 0.0,
    thinking: float = 0.0,
    talking: float = 0.0,
    label: str = "SUIT ONLINE",
) -> None:
    """Draw the helmet panel with its top-left corner at (x, y), `size` wide."""
    power = max(0.0, min(1.0, (boot - POWER_ON_FROM) / (1.0 - POWER_ON_FROM)))
    if power <= 0.0:
        return
    s = size
    cx = x + s / 2
    cy = y + s * 0.52 + math.sin(t * 1.3) * s * 0.008  # a slow idle bob

    def pt(u: float, v: float) -> QPointF:
        return QPointF(cx + u * s, cy + v * s)

    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setOpacity(min(1.0, power * 1.6))

    # Targeting brackets frame the panel.
    p.setPen(QPen(_c(primary, 150), max(1.0, s * 0.012)))
    p.setBrush(Qt.BrushStyle.NoBrush)
    k = s * 0.12
    for bx, by, dx, dy in ((x, y, 1, 1), (x + s, y, -1, 1), (x, y + s * 1.18, 1, -1), (x + s, y + s * 1.18, -1, -1)):
        p.drawLine(QPointF(bx, by), QPointF(bx + dx * k, by))
        p.drawLine(QPointF(bx, by), QPointF(bx, by + dy * k))

    # Shell: a dome that flares at the cheeks and narrows to the chin.
    shell = QPainterPath()
    shell.moveTo(pt(0.0, -0.40))
    shell.cubicTo(pt(0.22, -0.40), pt(0.36, -0.30), pt(0.37, -0.10))
    shell.cubicTo(pt(0.38, 0.06), pt(0.36, 0.18), pt(0.28, 0.30))
    shell.lineTo(pt(0.14, 0.40))
    shell.lineTo(pt(-0.14, 0.40))
    shell.lineTo(pt(-0.28, 0.30))
    shell.cubicTo(pt(-0.36, 0.18), pt(-0.38, 0.06), pt(-0.37, -0.10))
    shell.cubicTo(pt(-0.36, -0.30), pt(-0.22, -0.40), pt(0.0, -0.40))
    red = _mix(bg, accent, 0.82)
    sg = QLinearGradient(pt(-0.3, -0.4), pt(0.35, 0.4))
    sg.setColorAt(0.0, _mix(red, QColor(255, 255, 255), 0.28))
    sg.setColorAt(0.45, red)
    sg.setColorAt(1.0, _mix(bg, accent, 0.45))
    p.setBrush(QBrush(sg))
    p.setPen(QPen(_c(primary, 200), max(1.0, s * 0.012)))
    p.drawPath(shell)

    # Centre crest: a gold ridge from the crown down to the visor.
    crest = QPainterPath()
    crest.moveTo(pt(-0.035, -0.395))
    crest.lineTo(pt(0.035, -0.395))
    crest.lineTo(pt(0.022, -0.13))
    crest.lineTo(pt(-0.022, -0.13))
    crest.closeSubpath()
    p.setBrush(QBrush(_mix(bg, primary, 0.9)))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawPath(crest)

    # Gold mouth guard with three vents.
    guard = QPainterPath()
    guard.moveTo(pt(-0.20, 0.10))
    guard.lineTo(pt(0.20, 0.10))
    guard.lineTo(pt(0.24, 0.24))
    guard.lineTo(pt(0.12, 0.37))
    guard.lineTo(pt(-0.12, 0.37))
    guard.lineTo(pt(-0.24, 0.24))
    guard.closeSubpath()
    gg = QLinearGradient(pt(0, 0.1), pt(0, 0.37))
    gg.setColorAt(0.0, _mix(bg, primary, 0.95))
    gg.setColorAt(1.0, _mix(bg, primary, 0.6))
    p.setBrush(QBrush(gg))
    p.setPen(QPen(_c(_mix(bg, primary, 0.4), 255), max(1.0, s * 0.008)))
    p.drawPath(guard)
    p.setPen(QPen(_c(bg, 200), max(1.0, s * 0.014)))
    for i, w in enumerate((0.13, 0.11, 0.08)):
        vy = 0.17 + i * 0.055
        p.drawLine(pt(-w, vy), pt(w, vy))

    # Side disks with a turning notch.
    for side in (-1, 1):
        dc = pt(side * 0.33, -0.02)
        dr = s * 0.055
        p.setBrush(QBrush(_mix(bg, primary, 0.75)))
        p.setPen(QPen(_c(bg, 220), max(1.0, s * 0.008)))
        p.drawEllipse(dc, dr, dr)
        a = t * 1.7 * side
        p.setPen(QPen(_c(accent, 230), max(1.0, s * 0.012)))
        p.drawLine(dc, QPointF(dc.x() + math.cos(a) * dr * 0.8, dc.y() + math.sin(a) * dr * 0.8))

    # Visor: one V-shaped band. It flickers on, breathes when idle, flares
    # with the voice and carries a scan while thinking.
    visor = QPainterPath()
    visor.moveTo(pt(-0.33, -0.10))
    visor.lineTo(pt(0.0, 0.01))
    visor.lineTo(pt(0.33, -0.10))
    visor.lineTo(pt(0.31, -0.035))
    visor.lineTo(pt(0.0, 0.075))
    visor.lineTo(pt(-0.31, -0.035))
    visor.closeSubpath()
    flicker = 1.0
    if power < 1.0:
        flicker = 0.25 + 0.75 * (0.5 + 0.5 * math.sin(t * 47.0)) * power
    glow = flicker * (0.55 + 0.15 * math.sin(t * 2.2) + 0.45 * level * talking + 0.2 * thinking)
    glow = max(0.0, min(1.0, glow))
    halo = QRadialGradient(pt(0.0, -0.03), s * 0.42)
    halo.setColorAt(0.0, _c(accent, 120 * glow))
    halo.setColorAt(1.0, _c(accent, 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(halo))
    p.drawEllipse(pt(0.0, -0.03), s * 0.42, s * 0.22)
    vg = QLinearGradient(pt(0, -0.1), pt(0, 0.075))
    vg.setColorAt(0.0, _mix(accent, QColor(255, 255, 255), 0.35 + 0.5 * glow))
    vg.setColorAt(1.0, _mix(bg, accent, 0.4 + 0.6 * glow))
    p.setBrush(QBrush(vg))
    p.setPen(QPen(_c(primary, 230), max(1.0, s * 0.010)))
    p.drawPath(visor)
    if thinking > 0.05:
        sx = math.sin(t * 3.0) * 0.30
        p.save()
        p.setClipPath(visor)
        p.setPen(QPen(_c(QColor(255, 255, 255), 230 * thinking), max(1.0, s * 0.02)))
        p.drawLine(pt(sx, -0.12), pt(sx, 0.09))
        p.restore()

    # Status bars: power, systems, link.
    label_y = y + s * 0.98
    p.setOpacity(min(1.0, power * 1.6))
    font = QFont("Segoe UI", 1)
    font.setPixelSize(max(7, int(s * 0.075)))
    font.setBold(True)
    p.setFont(font)
    p.setPen(_c(primary, 230))
    p.drawText(QRectF(x, label_y, s, s * 0.09), Qt.AlignmentFlag.AlignCenter, label)
    bar_y = label_y + s * 0.11
    bar_w = s * 0.26
    for i, base in enumerate((0.92, 0.78, 0.66)):
        bx = x + s * 0.06 + i * (bar_w + s * 0.04)
        fill = power * (base + 0.06 * math.sin(t * (1.1 + i * 0.7) + i))
        if i == 2:
            fill = power * (0.5 + 0.45 * talking + 0.05 * math.sin(t * 4.0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(_c(primary, 60)))
        p.drawRect(QRectF(bx, bar_y, bar_w, s * 0.03))
        p.setBrush(QBrush(_c(accent if i == 2 else primary, 220)))
        p.drawRect(QRectF(bx, bar_y, bar_w * max(0.0, min(1.0, fill)), s * 0.03))
    p.restore()
