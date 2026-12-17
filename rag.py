import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DEFAULT_CONTEXT_TOKEN_BUDGET = 6000
MAX_CHUNK_CHARS = 1200


@dataclass(frozen=True)
class NotebookChunk:
    title: str
    text: str


def _cell_source(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def _split_source(source: str, title: str) -> Iterable[NotebookChunk]:
    lines = source.strip().splitlines()
    current: list[str] = []
    current_size = 0

    for line in lines:
        pieces = [
            line[index:index + MAX_CHUNK_CHARS]
            for index in range(0, len(line), MAX_CHUNK_CHARS)
        ] or [""]
        for piece in pieces:
            if current and current_size + len(piece) + 1 > MAX_CHUNK_CHARS:
                yield NotebookChunk(title=title, text="\n".join(current))
                current = []
                current_size = 0
            current.append(piece)
            current_size += len(piece) + 1

    if current:
        yield NotebookChunk(title=title, text="\n".join(current))


def load_notebook_chunks(path: Path) -> list[NotebookChunk]:
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to read notebook at {path}: {error}") from error

    chunks: list[NotebookChunk] = []
    section = "Notebook"
    for cell in notebook.get("cells", []):
        source = _cell_source(cell).strip()
        if not source:
            continue

        if cell.get("cell_type") == "markdown":
            heading = next(
                (line.lstrip("# ").strip() for line in source.splitlines()
                 if line.startswith("#")),
                None,
            )
            if heading:
                section = heading

        chunks.extend(_split_source(source, section))

    if not chunks:
        raise ValueError(f"No source cells found in notebook at {path}")
    return chunks


class NotebookRetriever:
    def __init__(self, chunks: list[NotebookChunk]):
        if not chunks:
            raise ValueError("Notebook retrieval requires at least one source chunk")
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(chunk.text for chunk in chunks)

    @classmethod
    def from_path(cls, path: Path) -> "NotebookRetriever":
        return cls(load_notebook_chunks(path))

    def retrieve(self, question: str, limit: int = 4) -> list[NotebookChunk]:
        query = self.vectorizer.transform([question])
        scores = cosine_similarity(query, self.matrix).ravel()
        ranked = sorted(
            ((score, index) for index, score in enumerate(scores) if score > 0),
            reverse=True,
        )
        return [self.chunks[index] for _, index in ranked[:limit]]


def build_context(
    chunks: list[NotebookChunk],
    token_budget: int = DEFAULT_CONTEXT_TOKEN_BUDGET,
) -> tuple[str, int, list[str]]:
    if token_budget < 1:
        raise ValueError("Context token budget must be positive")

    max_chars = token_budget * 4
    context_parts: list[str] = []
    titles: list[str] = []
    used_chars = 0

    for chunk in chunks:
        rendered = f"[{chunk.title}]\n{chunk.text}".strip()
        separator = "\n\n" if context_parts else ""
        remaining = max_chars - used_chars - len(separator)
        if remaining <= 0:
            break
        if len(rendered) > remaining:
            rendered = rendered[:remaining]
        context_parts.append(separator + rendered)
        used_chars += len(separator) + len(rendered)
        if chunk.title not in titles:
            titles.append(chunk.title)
        if used_chars >= max_chars:
            break

    context = "".join(context_parts)
    estimated_tokens = math.ceil(len(context) / 4)
    return context, estimated_tokens, titles
