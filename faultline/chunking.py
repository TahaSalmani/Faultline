from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DOC_SUFFIXES = {".md", ".markdown"}
CODE_SUFFIXES = {".py", ".toml", ".json", ".txt", ".cfg", ".ini", ".yml", ".yaml"}
CODE_WINDOW = 40
CODE_OVERLAP = 5
LOG_TARGET_CHARS = 900
# Fixture data is input to tests, not knowledge about the system: indexing it
# makes 40 lines of sample text look like documentation and drowns real hits.
SKIP_PARTS = {"__pycache__", ".git", ".faultline", "_run", "fixtures"}

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
STATUS_RE = re.compile(r"status:?\s*([^\n]*)")


@dataclass(frozen=True)
class Chunk:
    path: str
    anchor: str
    heading: str
    start_line: int
    end_line: int
    kind: str
    status: str
    text: str

    @property
    def citation(self) -> str:
        return f"{self.path}#{self.anchor}"


def slug(text: str) -> str:
    """Approximate GitHub heading slugs, which is what the cases cite."""
    text = text.strip().lower()
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[`*~]", "", text)
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"\s+", "-", text)
    return text.strip("-")


def detect_status(text: str) -> str:
    head = "\n".join(text.splitlines()[:12]).lower()
    match = STATUS_RE.search(head)
    line = match.group(1) if match else ""
    if "superseded" in line:
        return "superseded"
    if "proposed" in line:
        return "proposed"
    return "current"


def chunk_markdown(rel: str, text: str, status: str) -> list[Chunk]:
    lines = text.splitlines()
    marks: list[tuple[int, str]] = []
    for index, line in enumerate(lines):
        match = HEADING_RE.match(line)
        if match:
            marks.append((index, match.group(2).strip()))

    bounds: list[tuple[int, int, str, str]] = []
    if not marks:
        bounds.append((0, len(lines), "intro", Path(rel).name))
    else:
        if marks[0][0] > 0:
            bounds.append((0, marks[0][0], "intro", Path(rel).name))
        for position, (start, title) in enumerate(marks):
            end = marks[position + 1][0] if position + 1 < len(marks) else len(lines)
            bounds.append((start, end, slug(title) or f"section-{position + 1}", title))

    chunks: list[Chunk] = []
    used: dict[str, int] = {}
    for start, end, anchor, title in bounds:
        body = "\n".join(lines[start:end]).strip()
        if not body:
            continue
        count = used.get(anchor, 0)
        used[anchor] = count + 1
        if count:
            anchor = f"{anchor}-{count + 1}"
        chunks.append(
            Chunk(rel, anchor, title, start + 1, end, "docs", status, body)
        )
    return chunks


def chunk_code(rel: str, text: str) -> list[Chunk]:
    lines = text.splitlines()
    if not lines:
        return []
    chunks: list[Chunk] = []
    step = CODE_WINDOW - CODE_OVERLAP
    for start in range(0, len(lines), step):
        end = min(start + CODE_WINDOW, len(lines))
        body = "\n".join(lines[start:end]).strip()
        if body:
            chunks.append(
                Chunk(
                    rel,
                    f"L{start + 1}-{end}",
                    Path(rel).name,
                    start + 1,
                    end,
                    "code",
                    "current",
                    body,
                )
            )
        if end == len(lines):
            break
    return chunks


def chunk_log(rel: str, text: str) -> list[Chunk]:
    lines = text.splitlines()
    blocks: list[tuple[int, int, str]] = []
    start: int | None = None
    for index, line in enumerate(lines):
        if line.strip():
            if start is None:
                start = index
        elif start is not None:
            blocks.append((start, index, "\n".join(lines[start:index])))
            start = None
    if start is not None:
        blocks.append((start, len(lines), "\n".join(lines[start:])))

    chunks: list[Chunk] = []
    group: list[tuple[int, int, str]] = []
    size = 0

    def flush() -> None:
        nonlocal group, size
        if not group:
            return
        body = "\n\n".join(block[2] for block in group)
        chunks.append(
            Chunk(
                rel,
                f"block-{len(chunks) + 1}",
                "",
                group[0][0] + 1,
                group[-1][1],
                "logs",
                "current",
                body,
            )
        )
        group = []
        size = 0

    for block in blocks:
        if group and size + len(block[2]) > LOG_TARGET_CHARS:
            flush()
        group.append(block)
        size += len(block[2]) + 2
    flush()
    return chunks


def iter_chunks(corpus: Path):
    corpus = corpus.resolve()
    for path in sorted(corpus.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_PARTS for part in path.relative_to(corpus).parts):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not text.strip():
            continue

        rel = path.relative_to(corpus).as_posix()
        suffix = path.suffix.lower()

        if suffix in DOC_SUFFIXES:
            yield from chunk_markdown(rel, text, detect_status(text))
        elif rel.startswith("logs/") or suffix == ".log":
            yield from chunk_log(rel, text)
        elif suffix in CODE_SUFFIXES:
            yield from chunk_code(rel, text)
