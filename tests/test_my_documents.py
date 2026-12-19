import json
import time

import pytest

from plugins import my_documents as md


@pytest.fixture
def index_file(tmp_path, monkeypatch):
    path = tmp_path / "data" / "my_documents_index.json"
    monkeypatch.setattr(md, "INDEX_FILE", path)
    return path


@pytest.fixture
def notes(tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "econ.md").write_text(
        "# Economics week 1\nA demand curve slopes downward: when price rises, "
        "quantity demanded falls.\n",
        encoding="utf-8",
    )
    (folder / "bio.txt").write_text(
        "Photosynthesis turns light, water and carbon dioxide into glucose and oxygen.",
        encoding="utf-8",
    )
    skipped = folder / "node_modules"
    skipped.mkdir()
    (skipped / "junk.txt").write_text("demand demand demand", encoding="utf-8")
    return folder


def test_add_folder_indexes_supported_files_and_skips_tool_folders(index_file, notes):
    result = md.run({"action": "add_folder", "folder": str(notes)})
    assert "2 document(s)" in result
    data = json.loads(index_file.read_text(encoding="utf-8"))
    assert data["folders"] == [str(notes.resolve())]
    assert all("node_modules" not in key for key in data["files"])


def test_search_ranks_the_matching_file_first(index_file, notes):
    md.run({"action": "add_folder", "folder": str(notes)})
    result = md.run({"action": "search", "question": "what is a demand curve"})
    assert result.startswith("Best matches: econ.md")


def test_ask_sends_only_matching_passages_and_names_sources(index_file, notes, monkeypatch):
    md.run({"action": "add_folder", "folder": str(notes)})
    seen = {}

    def fake_text(prompt, tier=None, timeout_ms=None):
        seen["prompt"] = prompt
        return "It slopes downward [1]."

    from core import gemini

    monkeypatch.setattr(gemini, "text", fake_text)
    result = md.run({"action": "ask", "question": "how does the demand curve slope"})
    assert result.startswith("It slopes downward [1].")
    assert "From: econ.md" in result
    assert "Photosynthesis" not in seen["prompt"]


def test_ask_reports_when_the_model_gives_no_answer(index_file, notes, monkeypatch):
    md.run({"action": "add_folder", "folder": str(notes)})
    from core import gemini

    monkeypatch.setattr(gemini, "text", lambda *a, **k: "")
    result = md.run({"action": "ask", "question": "photosynthesis"})
    assert "didn't answer" in result and "bio.txt" in result


def test_refresh_rereads_only_changed_files_and_drops_deleted(index_file, notes):
    md.run({"action": "add_folder", "folder": str(notes)})
    time.sleep(0.05)
    (notes / "econ.md").write_text("Supply curves slope upward.", encoding="utf-8")
    (notes / "bio.txt").unlink()
    result = md.run({"action": "refresh"})
    assert "read 1 new or changed" in result
    assert "dropped 1 deleted" in result
    assert md.run({"action": "search", "question": "supply"}).startswith("Best matches: econ.md")


def test_remove_folder_forgets_index_but_keeps_files(index_file, notes):
    md.run({"action": "add_folder", "folder": str(notes)})
    assert "Forgot" in md.run({"action": "remove_folder", "folder": str(notes)})
    assert (notes / "econ.md").exists()
    assert "haven't learned" in md.run({"action": "list"})


def test_missing_folder_and_unknown_action_are_reported(index_file, tmp_path):
    assert "can't find" in md.run({"action": "add_folder", "folder": str(tmp_path / "nope")})
    assert "don't know the action" in md.run({"action": "fly"})


def test_chunks_overlap_and_cover_long_text():
    text = ("Sentence number %d is here. " * 400) % tuple(range(400))
    chunks = md._chunks(text)
    assert len(chunks) > 1
    assert all(len(c) <= md.CHUNK_CHARS for c in chunks)
    assert "Sentence number 399" in chunks[-1]
