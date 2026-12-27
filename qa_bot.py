import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall((text or "").lower())


def cosine_similarity(vec_a: Counter[str], vec_b: Counter[str]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    common = set(vec_a.keys()) & set(vec_b.keys())
    return sum(vec_a[k] * vec_b[k] for k in common) / (norm_a * norm_b)


@dataclass
class ChunkRecord:
    chunk_id: str
    source_id: str
    filename: str
    page: int
    start_word: int
    text: str
    vector: Counter[str] = field(default_factory=Counter)


def chunk_words(text: str, window_size: int = 40, overlap: int = 10) -> list[tuple[int, str]]:
    """Splits text into overlapping word windows and returns (start_offset, chunk_text)."""
    if window_size <= 0:
        raise ValueError("window_size must be positive.")
    if overlap < 0 or overlap >= window_size:
        raise ValueError("overlap must be >= 0 and < window_size.")
    words = text.split()
    if not words:
        return []
    step = window_size - overlap
    chunks = []
    start = 0
    while start < len(words):
        end = start + window_size
        chunks.append((start, " ".join(words[start:end])))
        if end >= len(words):
            break
        start += step
    return chunks


# Approved corpus manifest with metadata
MANIFEST = [
    {"filename": "lib_hours.txt", "source_id": "SRC-LIB-01", "pub_date": "2026-01-10", "audience": "all_students", "status": "READY"},
    {"filename": "lib_borrowing.txt", "source_id": "SRC-LIB-02", "pub_date": "2026-01-12", "audience": "all_students", "status": "READY"},
    {"filename": "exam_hall.txt", "source_id": "SRC-EXM-01", "pub_date": "2026-01-15", "audience": "candidates", "status": "READY"},
    {"filename": "exam_reval.txt", "source_id": "SRC-EXM-02", "pub_date": "2026-01-18", "audience": "candidates", "status": "READY"},
]

# 8 labeled evaluation queries (6 supported + 2 unsupported/no-evidence)
LABELED_QUERIES = [
    {"id": "Q01", "question": "What time does the library open on Sundays?", "expected_source": "SRC-LIB-01"},
    {"id": "Q02", "question": "How long are reading room hours during final examination weeks?", "expected_source": "SRC-LIB-01"},
    {"id": "Q03", "question": "How many books can postgraduate students borrow?", "expected_source": "SRC-LIB-02"},
    {"id": "Q04", "question": "Can I renew a borrowed book if there is a hold request?", "expected_source": "SRC-LIB-02"},
    {"id": "Q05", "question": "Are smartwatches allowed inside the examination hall?", "expected_source": "SRC-EXM-01"},
    {"id": "Q06", "question": "Are practical lab evaluations eligible for re-evaluation?", "expected_source": "SRC-EXM-02"},
    {"id": "Q07", "question": "What is the Wi-Fi password for the campus cafeteria?", "expected_source": "NO_EVIDENCE"},
    {"id": "Q08", "question": "How much is the monthly hostel mess fee?", "expected_source": "NO_EVIDENCE"},
]


class KnowledgeBaseQA:
    """Offline RAG-style Q&A engine with explicit source IDs, page numbers, and abstention."""

    def __init__(self, docs_dir: str = "docs", window_size: int = 40, overlap: int = 10, threshold: float = 0.18):
        self.docs_dir = Path(docs_dir)
        self.window_size = window_size
        self.overlap = overlap
        self.threshold = threshold
        self.chunks: list[ChunkRecord] = []

    def ingest_manifest(self, manifest: list[dict[str, str]]) -> int:
        self.chunks.clear()
        for entry in manifest:
            path = self.docs_dir / entry["filename"]
            if not path.exists():
                entry["status"] = "MISSING_FILE"
                continue
            text = path.read_text(encoding="utf-8").strip()
            entry["status"] = "EXTRACTED" if text else "EMPTY_FILE"
            windows = chunk_words(text, window_size=self.window_size, overlap=self.overlap)
            for idx, (offset, chunk_text) in enumerate(windows, start=1):
                self.chunks.append(
                    ChunkRecord(
                        chunk_id=f"{entry['source_id']}-C{idx:02d}",
                        source_id=entry["source_id"],
                        filename=entry["filename"],
                        page=1,
                        start_word=offset,
                        text=chunk_text,
                        vector=Counter(tokenize(chunk_text)),
                    )
                )
        return len(self.chunks)

    def retrieve(self, question: str, top_k: int = 2) -> list[tuple[float, ChunkRecord]]:
        q_vec = Counter(tokenize(question))
        if not q_vec:
            return []
        scored = [(cosine_similarity(q_vec, c.vector), c) for c in self.chunks]
        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [(s, c) for s, c in scored[:top_k] if s >= self.threshold]

    def answer(self, question: str) -> dict[str, Any]:
        hits = self.retrieve(question, top_k=2)
        if not hits:
            return {
                "status": "NO_EVIDENCE_ABSTAIN",
                "source_id": "NONE",
                "page": None,
                "score": 0.0,
                "excerpt": "",
                "answer": "[ABSTAIN] No approved document met the similarity threshold to answer this question.",
            }
        top_score, top_chunk = hits[0]
        return {
            "status": "GROUNDED_ANSWER",
            "source_id": top_chunk.source_id,
            "chunk_id": top_chunk.chunk_id,
            "page": top_chunk.page,
            "score": round(top_score, 4),
            "excerpt": top_chunk.text,
            "answer": f"[OFFLINE_RAG] Based on {top_chunk.source_id} (p.{top_chunk.page}): {top_chunk.text}",
        }


def run_cli() -> None:
    kb = KnowledgeBaseQA(docs_dir=str(Path(__file__).parent / "docs"))
    total_chunks = kb.ingest_manifest(MANIFEST)
    print(f"=== Library & Exam FAQ Q&A Bot (OFFLINE_RAG | chunks={total_chunks}) ===")
    print("Type a question or 'exit' to quit.\n")
    while True:
        try:
            q = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting cleanly.")
            break
        if q.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not q:
            print("  [REJECTED] Please enter a non-empty question.\n")
            continue
        res = kb.answer(q)
        print(f"  status={res['status']} | source={res['source_id']} | page={res['page']} | score={res['score']}")
        if res["excerpt"]:
            print(f"  excerpt: {res['excerpt']}")
        print(f"  answer: {res['answer']}\n")


if __name__ == "__main__":
    run_cli()
