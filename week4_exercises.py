import json
from pathlib import Path
from qa_bot import (
    LABELED_QUERIES,
    MANIFEST,
    KnowledgeBaseQA,
    chunk_words,
)


def step_1_rag_vs_general() -> None:
    print("=== STEP 1: GENERAL ANSWER VS HANDBOOK-GROUNDED ANSWER ===")
    general = "General LLM: Most organizations grant 12 to 15 days of paid annual leave."
    grounded = (
        "Grounded RAG [SRC-HANDBOOK-01, p.4]: 'Employees accrue 1.5 days of annual leave per "
        "completed calendar month and must apply 5 working days in advance.'"
    )
    print(general)
    print(grounded)


def step_2_rag_workflow_sketch() -> None:
    print("\n=== STEP 2: RAG INGESTION & QUERY WORKFLOW ===")
    diagram = """
    INGESTION PATH: Approved Docs (.txt/.pdf) -> Loader/Parser -> Chunker (40w, 10w overlap) -> Vectorizer -> [Vector Store + Metadata]
    QUERY PATH:     User Question -> Vectorizer -> Similarity Search (threshold>=0.18) -> Context Builder -> Answer / Abstain
    STORED BETWEEN: Chunk ID, Source ID, Page Number, Raw Excerpt Text, and Lexical/Dense Vector.
    """
    print(diagram.strip())


def step_3_manifest() -> None:
    print("\n=== STEP 3: INGESTION MANIFEST ===")
    for item in MANIFEST:
        print(json.dumps(item))


def step_4_pdf_extraction_notes() -> None:
    print("\n=== STEP 4: PDF EXTRACTION VERIFICATION NOTES (2 PAGES) ===")
    print(
        "To inspect an approved 2-page PDF locally with pypdf:\n"
        "  reader = PdfReader('approved_faq.pdf'); page_texts = [p.extract_text() for p in reader.pages[:2]]\n"
        "Visual comparison checklist: check hyphenated line wraps, multi-column reading order, table cells, and headers/footers."
    )


def step_5_chunking_100_words() -> None:
    print("\n=== STEP 5: 100-WORD CHUNKING (WINDOW=40, OVERLAP=10) ===")
    words = [f"w{i:02d}" for i in range(1, 101)]
    sample_text = " ".join(words)
    windows = chunk_words(sample_text, window_size=40, overlap=10)
    for idx, (offset, txt) in enumerate(windows, start=1):
        wlist = txt.split()
        print(f"Chunk {idx}: start_offset={offset:>2}, length={len(wlist):>2}, range={wlist[0]}..{wlist[-1]}")
    print("Boundary test: A sentence spanning words w38..w43 is split in Chunk 1 but preserved intact in Chunk 2 via the 10-word overlap.")


def step_6_three_chunks_storage() -> None:
    print("\n=== STEP 6: THREE-CHUNK STORAGE & RETRIEVAL INSPECTION ===")
    kb = KnowledgeBaseQA(docs_dir=str(Path(__file__).parent / "docs"))
    kb.ingest_manifest(MANIFEST)
    for rec in kb.chunks[:3]:
        print(f"Stored: id={rec.chunk_id} | source={rec.source_id} | page={rec.page} | start_word={rec.start_word}")


def step_7_context_prompt_and_abstention() -> None:
    print("\n=== STEP 7: CONTEXT STRING & NO-EVIDENCE ABSTENTION ===")
    kb = KnowledgeBaseQA(docs_dir=str(Path(__file__).parent / "docs"))
    kb.ingest_manifest(MANIFEST)
    hits = kb.retrieve("library opening hours Sundays", top_k=2)
    context_str = "\n".join(f"[{c.source_id} p.{c.page}] {c.text}" for _, c in hits)
    print("Built context (2 labeled chunks):\n", context_str)
    print("No-threshold-hit output:", kb.answer("What is the Wi-Fi password for the campus cafeteria?"))


def step_8_labeled_evaluation() -> None:
    print("\n=== STEP 8: 8-QUERY EVALUATION (6 SUPPORTED + 2 UNSUPPORTED) ===")
    kb = KnowledgeBaseQA(docs_dir=str(Path(__file__).parent / "docs"))
    kb.ingest_manifest(MANIFEST)
    for q in LABELED_QUERIES:
        res = kb.answer(q["question"])
        got = res["source_id"] if res["status"] == "GROUNDED_ANSWER" else "NO_EVIDENCE"
        match = (got == q["expected_source"])
        print(f"[{q['id']}] expected={q['expected_source']:<12} got={got:<12} match={str(match):<5} score={res['score']:.4f} | {q['question']}")


if __name__ == "__main__":
    step_1_rag_vs_general()
    step_2_rag_workflow_sketch()
    step_3_manifest()
    step_4_pdf_extraction_notes()
    step_5_chunking_100_words()
    step_6_three_chunks_storage()
    step_7_context_prompt_and_abstention()
    step_8_labeled_evaluation()
