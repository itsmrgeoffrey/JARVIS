"""First-run setup can make Groq the brain instead of Gemini."""

import json
from unittest.mock import patch

import pytest
from PyQt6.QtWidgets import QApplication

from gui.app.main_window import MainWindow, _save_groq_pipeline
from gui.onboarding import GROQ_BASE_URL, OnboardingDialog, _GroqKeyCheck
from memory import config_manager


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    path = tmp_path / "api_keys.json"
    monkeypatch.setattr(config_manager, "CONFIG_FILE", path)
    monkeypatch.setattr(config_manager, "ensure_config_dir", lambda: None)
    return path


def test_groq_pipeline_is_saved_as_the_online_engine(config_file):
    config_file.write_text(json.dumps({"os_system": "windows"}), encoding="utf-8")
    _save_groq_pipeline("gsk_test", "openai/gpt-oss-120b")

    assert config_manager.get_provider_environment() == "online"
    assert config_manager.get_provider_mode() == "pipeline"
    assert config_manager.get_pipeline("online") == {
        "stt": "whisper",
        "llm": "openai_compat",
        "tts": "system_tts",
    }
    llm = config_manager.get_provider_config("openai_compat", "online")
    assert llm["base_url"] == GROQ_BASE_URL
    assert llm["model"] == "openai/gpt-oss-120b"
    assert llm["api_key"] == "gsk_test"
    stt = config_manager.get_provider_config("whisper", "online")
    assert stt["backend"] == "api" and stt["api_key"] == "gsk_test"
    # No Gemini key, yet startup counts JARVIS as configured.
    with patch("gui.app.main_window.API_FILE", config_file):
        assert MainWindow._check_config(None) is True


def test_wizard_offers_groq_and_switches_key_hint(app):
    dialog = OnboardingDialog(language="en")
    try:
        index = dialog._provider_combo.findData("groq")
        assert index >= 0
        dialog._api_input.setText("AIza-old")
        dialog._provider_combo.setCurrentIndex(index)
        assert dialog._provider() == "groq"
        assert dialog._api_input.text() == ""
        assert dialog._api_input.placeholderText().startswith("gsk_")
        assert "Groq" in dialog._buttons["open_ai_studio"].text()
    finally:
        dialog.reject()


def test_wizard_emits_groq_payload_after_verification(app):
    dialog = OnboardingDialog(language="en")
    emitted = []
    dialog.completed.connect(emitted.append)
    dialog._provider_combo.setCurrentIndex(dialog._provider_combo.findData("groq"))
    dialog._api_input.setText("gsk_test")
    worker = _GroqKeyCheck("gsk_test", dialog)
    worker.ok, worker.model, worker.message = True, "llama-3.3-70b-versatile", "ok"
    dialog._worker = worker
    dialog._on_key_check_finished()
    assert emitted and emitted[0]["provider"] == "groq"
    assert emitted[0]["groq_api_key"] == "gsk_test"
    assert emitted[0]["groq_model"] == "llama-3.3-70b-versatile"
    assert emitted[0]["gemini_api_key"] == ""


def test_groq_key_check_picks_first_preferred_model(app):
    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {"data": [{"id": "whisper-large-v3"}, {"id": "llama-3.3-70b-versatile"}]}
            ).encode()

    worker = _GroqKeyCheck("gsk_test")
    with patch("urllib.request.urlopen", return_value=_Resp()):
        worker.run()
    assert worker.ok and worker.model == "llama-3.3-70b-versatile"


def test_groq_key_check_refuses_key_without_a_chat_model(app):
    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"data": [{"id": "whisper-large-v3"}]}).encode()

    worker = _GroqKeyCheck("gsk_test")
    with patch("urllib.request.urlopen", return_value=_Resp()):
        worker.run()
    assert not worker.ok and "whisper-large-v3" in worker.message


def test_theme_follows_windows_setting_when_system_is_chosen(monkeypatch):
    from gui.themes import tokens

    monkeypatch.setattr(tokens, "_THEME_SETTINGS", type("S", (), {
        "setValue": lambda self, k, v: None, "sync": lambda self: None})())
    try:
        monkeypatch.setattr(tokens, "system_theme_mode", lambda: "light")
        assert tokens.apply_ui_theme("system")
        assert tokens.current_theme_mode() == "light"
        assert tokens.current_theme_preference() == "system"
        monkeypatch.setattr(tokens, "system_theme_mode", lambda: "dark")
        assert tokens.apply_ui_theme("auto")
        assert tokens.current_theme_mode() == "dark"
    finally:
        tokens.apply_ui_theme("dark")


def test_system_theme_mode_reads_a_real_value():
    from gui.themes.tokens import system_theme_mode

    assert system_theme_mode() in {"light", "dark"}


def test_face_is_default_and_paints_while_talking(app, config_file):
    from PyQt6.QtGui import QColor, QImage, QPainter

    from core.avatar import HoloAvatar

    assert config_manager.get_hud_style() == "face"
    av = HoloAvatar()
    for _ in range(100):  # past the 2.8 s boot reveal
        av.step(1 / 30, 0.7, speaking=True, state="SPEAKING")
    img = QImage(300, 320, QImage.Format.Format_ARGB32)
    img.fill(QColor("#0b0605"))
    p = QPainter(img)
    av.paint(p, 150, 160, 110, QColor("#ffb627"), QColor("#ff2a2a"), QColor("#0b0605"))
    p.end()
    # The hologram is the default, and the reactor at the collarbone glows red.
    assert av.style == "hologram"
    glow = img.pixelColor(150, int(160 + 1.32 * 110))
    assert glow.red() > glow.blue() + 60


def test_hud_effects_boot_think_and_ripple(app):
    from core.avatar import BOOT_SECONDS, IronHudFx

    fx = IronHudFx()
    fx.step(0.1, "INITIALISING", False, False, 0.0)
    assert 0 < fx.boot < 1 and fx.boot_clip(100, 100, 50) is not None
    for _ in range(int(BOOT_SECONDS * 30) + 5):
        fx.step(1 / 30, "THINKING", False, False, 0.0)
    assert fx.boot == 1.0 and fx.boot_clip(100, 100, 50) is None
    assert fx.think > 0.9
    for _ in range(30):
        fx.step(1 / 30, "SPEAKING", True, False, 0.8)
    assert fx.ripples and fx.talk > 0.9
    for _ in range(60):
        fx.step(1 / 30, "LISTENING", False, False, 0.0)
    assert not fx.ripples


def test_helmet_paints_only_after_power_on(app):
    from PyQt6.QtGui import QColor, QImage, QPainter

    from core.armor_helmet import paint_helmet

    def draw(boot):
        img = QImage(200, 240, QImage.Format.Format_ARGB32)
        img.fill(QColor("#000000"))
        p = QPainter(img)
        paint_helmet(p, 20, 20, 160, QColor("#ffb627"), QColor("#ff2a2a"), QColor("#000000"), 1.0, boot=boot)
        p.end()
        return img.pixelColor(100, 70)  # the red shell above the visor

    assert draw(0.3).red() == 0
    assert draw(1.0).red() > 120


def test_code_rain_falls_and_wraps(app):
    from core.avatar import CodeRain

    rain = CodeRain(columns=4, rows=10)
    start = list(rain.heads)
    rain.step(0.1)
    assert all(after > before for before, after in zip(start, rain.heads))
    for _ in range(400):
        rain.step(0.1)
    assert all(h - length <= rain.rows for h, length in zip(rain.heads, rain.lengths))


def test_pasted_groq_key_switches_provider_and_keeps_key(app, config_file):
    from gui.onboarding import OnboardingDialog, provider_for_key

    assert provider_for_key("gsk_abc") == "groq"
    assert provider_for_key("AIzaXYZ") == "gemini"
    assert provider_for_key("other") is None

    dialog = OnboardingDialog(language="en")
    try:
        assert dialog._provider() == "groq"  # Groq is the first choice
        dialog._provider_combo.setCurrentIndex(dialog._provider_combo.findData("gemini"))
        dialog._api_input.setText("gsk_example_not_a_real_key")
        assert dialog._provider() == "groq"
        assert dialog._api_input.text() == "gsk_example_not_a_real_key"
    finally:
        dialog.reject()


def test_groq_key_check_sends_a_user_agent(monkeypatch):
    # Cloudflare in front of Groq answers urllib's default agent with 403.
    import io
    import json as _json

    from gui import onboarding

    seen = {}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(request, timeout=0):
        seen["ua"] = request.get_header("User-agent")
        return _Resp(_json.dumps({"data": [{"id": "llama-3.3-70b-versatile"}]}).encode())

    monkeypatch.setattr(onboarding.urllib.request, "urlopen", fake_urlopen)
    check = onboarding._GroqKeyCheck("gsk_example")
    check.run()
    assert seen["ua"] and "urllib" not in seen["ua"].lower()
    assert check.ok and check.model == "llama-3.3-70b-versatile"
