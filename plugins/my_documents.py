"""
JARVIS plugin — My Documents: ask questions about your own files.

Point JARVIS at a folder once ("JARVIS, learn my folder Documents\\Miva notes")
and it reads every document in it — PDF, Word, PowerPoint, text, Markdown, CSV,
code — and keeps a search index on this PC. After that, "what did my notes say
about demand curves?" finds the closest passages and answers from them, naming
the files it used.

HOW IT WORKS
    Files are split into overlapping passages and indexed with BM25 keyword
    ranking, in plain Python: no embedding model, no extra download, and no
    quota spent on indexing. Only the handful of passages that match a question
    are sent to the model, through core.gemini like every other plugin, so the
    provider the user picked in ENGINE & PROVIDERS is the one that answers.

    The index lives in <user data>/memory/my_documents_index.json. A refresh
    rereads only files whose size or modified time changed.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
from collections import Counter
from pathlib import Path

try:
    from core.paths import data_dir as _data_dir
except ImportError:  # a core older than core/paths.py
    _data_dir = lambda: Path(__file__).resolve().parent.parent

INDEX_FILE = _data_dir() / "memory" / "my_documents_index.json"

PLUGIN = {
    "level": "basic",
    "label": "My Documents",
    "summary": "Ask questions about your own files and folders.",
    "setup": [
        'Say: "Learn my folder Documents\\School notes" — JARVIS reads every document in it.',
        'Then ask: "What do my notes say about photosynthesis?"',
    ],
    "name": "my_documents",
    "description": (
        "Answers questions from the USER'S OWN FILES in folders they asked JARVIS "
        "to learn (notes, course material, PDFs, Word, PowerPoint, text, code). "
        "Use for: 'learn / index my folder X', 'what do my notes say about Y', "
        "'search my documents for Z', 'which folders do you know', 'forget folder X', "
        "'refresh my documents'. Use this instead of web_search when the user says "
        "'my notes', 'my files', 'my documents' or names a learned folder. "
        "For reading or converting ONE file the user names, use file_processor instead."
    ),
    "brief": (
        "Questions answered from the user's own learned folders: learn a folder, ask, "
        "search, list, forget, refresh."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {
                "type": "STRING",
                "description": (
                    "'add_folder' learn a folder, 'ask' answer a question from the "
                    "documents, 'search' list the best-matching passages without an "
                    "answer, 'list' the learned folders, 'remove_folder' forget one, "
                    "'refresh' reread changed files."
                ),
            },
            "folder": {
                "type": "STRING",
                "description": (
                    "For 'add_folder' / 'remove_folder': the folder path. A path "
                    "without a drive is taken from the user's home folder, e.g. "
                    "'Documents\\Miva notes'."
                ),
            },
            "question": {
                "type": "STRING",
                "description": "For 'ask' / 'search': what the user wants to know.",
            },
        },
        "required": ["action"],
    },
}

TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".log", ".html",
    ".htm", ".xml", ".yaml", ".yml", ".ini", ".py", ".js", ".ts", ".tsx", ".jsx",
    ".java", ".c", ".cpp", ".h", ".cs", ".go", ".rs", ".php", ".rb", ".sql", ".tex",
}
DOC_EXTS = {".pdf", ".docx", ".pptx"}
SUPPORTED = TEXT_EXTS | DOC_EXTS
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".idea", ".vscode", "dist", "build"}

MAX_FILES_PER_FOLDER = 3000
MAX_FILE_BYTES = 25 * 1024 * 1024
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
TOP_K = 6
BM25_K1 = 1.5
BM25_B = 0.75

STOPWORDS = set(
    "a an and are as at be but by for from has have he her his i if in into is it its "
    "me my of on or our she so than that the their them then there these they this to "
    "was we were what when where which who why will with you your do does did about "
    "how can could would should say says said tell".split()
)

_lock = threading.RLock()


# ── storage ────────────────────────────────────────────────────────────────────

def _empty_index() -> dict:
    return {"version": 1, "folders": [], "files": {}}


def _load() -> dict:
    if not INDEX_FILE.is_file():
        return _empty_index()
    data = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    if data.get("version") != 1:
        raise RuntimeError(
            f"Unknown index version in {INDEX_FILE}. Delete that file and learn the folders again."
        )
    return data


def _save(data: dict) -> None:
    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = INDEX_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, INDEX_FILE)


# ── reading files ──────────────────────────────────────────────────────────────

def _read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    import pdfplumber

    parts = []
    with pdfplumber.open(str(path)) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                parts.append(f"[page {page_no}]\n{text}")
    return "\n\n".join(parts)


def _read_docx(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def _read_pptx(path: Path) -> str:
    from pptx import Presentation

    parts = []
    for slide_no, slide in enumerate(Presentation(str(path)).slides, start=1):
        texts = [
            shape.text_frame.text
            for shape in slide.shapes
            if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip()
        ]
        if texts:
            parts.append(f"[slide {slide_no}]\n" + "\n".join(texts))
    return "\n\n".join(parts)


def _extract(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _read_pdf(path)
    if ext == ".docx":
        return _read_docx(path)
    if ext == ".pptx":
        return _read_pptx(path)
    return _read_text_file(path)


# ── chunking and ranking ───────────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def _chunks(text: str) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + CHUNK_CHARS)
        if end < len(text):
            cut = text.rfind("\n", start + CHUNK_CHARS // 2, end)
            if cut == -1:
                cut = text.rfind(". ", start + CHUNK_CHARS // 2, end)
            if cut != -1:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return out


def _rank(data: dict, question: str, top_k: int = TOP_K) -> list[dict]:
    q_terms = set(_tokens(question))
    if not q_terms:
        return []
    passages = [
        (file_path, i, chunk)
        for file_path, info in data["files"].items()
        for i, chunk in enumerate(info["chunks"])
    ]
    if not passages:
        return []
    tokenized = [Counter(_tokens(chunk)) for _, _, chunk in passages]
    n = len(passages)
    avg_len = sum(sum(c.values()) for c in tokenized) / n or 1.0
    df = Counter(term for c in tokenized for term in q_terms if term in c)
    scored = []
    for (file_path, i, chunk), counts in zip(passages, tokenized):
        length = sum(counts.values()) or 1
        score = 0.0
        for term in q_terms:
            tf = counts.get(term, 0)
            if not tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * length / avg_len))
        if score > 0:
            scored.append({"file": file_path, "part": i + 1, "score": score, "text": chunk})
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:top_k]


# ── folder handling ────────────────────────────────────────────────────────────

def _resolve_folder(folder: str) -> Path:
    folder = (folder or "").strip().strip('"')
    if not folder:
        raise ValueError("Tell me which folder, for example 'Documents\\School notes'.")
    path = Path(os.path.expandvars(folder)).expanduser()
    if not path.is_absolute():
        path = Path.home() / path
    return path.resolve()


def _walk(folder: Path) -> list[Path]:
    found = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for name in files:
            p = Path(root) / name
            if p.suffix.lower() in SUPPORTED:
                found.append(p)
                if len(found) > MAX_FILES_PER_FOLDER:
                    raise ValueError(
                        f"{folder} has more than {MAX_FILES_PER_FOLDER} documents. "
                        "Pick a smaller folder inside it."
                    )
    return found


def _index_folder(data: dict, folder: Path) -> dict:
    """(Re)index one folder. Returns counts of what changed."""
    stats = {"read": 0, "unchanged": 0, "skipped": [], "removed": 0}
    present = set()
    for path in _walk(folder):
        key = str(path)
        present.add(key)
        st = path.stat()
        if st.st_size > MAX_FILE_BYTES:
            stats["skipped"].append(f"{path.name} (over 25 MB)")
            continue
        old = data["files"].get(key)
        if old and old["size"] == st.st_size and old["mtime"] == st.st_mtime:
            stats["unchanged"] += 1
            continue
        try:
            text = _extract(path)
        except Exception as exc:  # one unreadable file must not stop the folder
            stats["skipped"].append(f"{path.name} ({type(exc).__name__}: {exc})")
            data["files"].pop(key, None)
            continue
        chunks = _chunks(text)
        if not chunks:
            stats["skipped"].append(f"{path.name} (no text — scanned image?)")
            data["files"].pop(key, None)
            continue
        data["files"][key] = {
            "folder": str(folder),
            "size": st.st_size,
            "mtime": st.st_mtime,
            "chunks": chunks,
        }
        stats["read"] += 1
    for key in [k for k, v in data["files"].items() if v["folder"] == str(folder) and k not in present]:
        del data["files"][key]
        stats["removed"] += 1
    return stats


def _describe(stats: dict) -> str:
    msg = f"read {stats['read']} new or changed file(s), {stats['unchanged']} unchanged"
    if stats["removed"]:
        msg += f", dropped {stats['removed']} deleted file(s)"
    if stats["skipped"]:
        shown = "; ".join(stats["skipped"][:5])
        more = f" and {len(stats['skipped']) - 5} more" if len(stats["skipped"]) > 5 else ""
        msg += f". Could not read {len(stats['skipped'])}: {shown}{more}"
    return msg


# ── actions ────────────────────────────────────────────────────────────────────

def _add_folder(folder: str) -> str:
    path = _resolve_folder(folder)
    if not path.is_dir():
        return f"I can't find the folder {path}. Check the name and try again."
    with _lock:
        data = _load()
        stats = _index_folder(data, path)
        if str(path) not in data["folders"]:
            data["folders"].append(str(path))
        _save(data)
    files = sum(1 for v in data["files"].values() if v["folder"] == str(path))
    if not files:
        return f"I looked through {path} but found no documents I can read ({_describe(stats)})."
    return f"Learned {path}: {files} document(s) — {_describe(stats)}. Ask me anything about them."


def _remove_folder(folder: str) -> str:
    path = str(_resolve_folder(folder))
    with _lock:
        data = _load()
        if path not in data["folders"]:
            known = ", ".join(data["folders"]) or "none yet"
            return f"I wasn't keeping {path}. Folders I know: {known}."
        data["folders"].remove(path)
        data["files"] = {k: v for k, v in data["files"].items() if v["folder"] != path}
        _save(data)
    return f"Forgot {path}. The files themselves are untouched."


def _list() -> str:
    data = _load()
    if not data["folders"]:
        return "I haven't learned any folders yet. Say 'learn my folder' and the folder name."
    lines = []
    for folder in data["folders"]:
        count = sum(1 for v in data["files"].values() if v["folder"] == folder)
        lines.append(f"{folder} ({count} documents)")
    return "Folders I know: " + "; ".join(lines) + "."


def _refresh() -> str:
    with _lock:
        data = _load()
        if not data["folders"]:
            return _list()
        reports = []
        for folder in list(data["folders"]):
            path = Path(folder)
            if not path.is_dir():
                reports.append(f"{folder}: folder no longer exists, kept the old copy — say 'forget' to drop it")
                continue
            reports.append(f"{folder}: {_describe(_index_folder(data, path))}")
        _save(data)
    return "Refreshed. " + " | ".join(reports)


def _search(question: str) -> tuple[str, list[dict]]:
    if not (question or "").strip():
        return "What should I look for?", []
    data = _load()
    if not data["files"]:
        return _list(), []
    hits = _rank(data, question)
    if not hits:
        return "Nothing in your learned folders matches that. Try other words, or learn another folder.", []
    return "", hits


def _hit_label(hit: dict) -> str:
    return f"{Path(hit['file']).name} (part {hit['part']})"


def _ask(question: str) -> str:
    problem, hits = _search(question)
    if problem:
        return problem
    from core import gemini

    sources = "\n\n".join(
        f"[{n}] {_hit_label(h)}\n{h['text']}" for n, h in enumerate(hits, start=1)
    )
    prompt = (
        "Answer the user's question using ONLY the passages from their own files below. "
        "Cite passages like [1]. If the passages don't contain the answer, say so plainly "
        "instead of guessing. Keep it short enough to be spoken aloud.\n\n"
        f"QUESTION: {question}\n\nPASSAGES:\n{sources}"
    )
    answer = gemini.text(prompt, tier=gemini.SMART, timeout_ms=60_000)
    if not answer:
        return (
            "I found matching passages in "
            + ", ".join(dict.fromkeys(Path(h["file"]).name for h in hits))
            + " but the AI model didn't answer. Check your API key or quota in settings, then ask again."
        )
    used = ", ".join(dict.fromkeys(Path(h["file"]).name for h in hits))
    return f"{answer}\n\nFrom: {used}"


def run(parameters: dict, player=None, session_memory=None) -> str:
    action = (parameters.get("action") or "").strip().lower()
    try:
        if action == "add_folder":
            result = _add_folder(parameters.get("folder", ""))
        elif action == "remove_folder":
            result = _remove_folder(parameters.get("folder", ""))
        elif action == "list":
            result = _list()
        elif action == "refresh":
            result = _refresh()
        elif action == "search":
            problem, hits = _search(parameters.get("question", ""))
            result = problem or "Best matches: " + " | ".join(
                f"{_hit_label(h)}: {h['text'][:200]}" for h in hits
            )
        elif action == "ask":
            result = _ask(parameters.get("question", ""))
        else:
            result = (
                f"I don't know the action '{action}'. Use add_folder, ask, search, list, "
                "remove_folder or refresh."
            )
    except Exception as exc:
        result = f"My Documents failed: {type(exc).__name__}: {exc}"
    if player:
        try:
            player.write_log(f"JARVIS: {result}")
        except Exception:
            pass
    return result
