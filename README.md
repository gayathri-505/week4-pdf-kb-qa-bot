# PDF and Knowledge-Base Q&A Bot (Week 4 Mini-Lab)

## Overview
An offline Retrieval-Augmented Generation (RAG) Q&A bot for a fictional library and examination FAQ. Ingests four approved TXT documents (`docs/`) with source IDs, page numbers, publication dates, and allowed audience metadata, splits documents into overlapping word windows (`window_size=40`, `overlap=10`), evaluates 8 labeled questions (6 supported + 2 unsupported), and abstains explicitly when no evidence meets the similarity threshold.

## Folder Structure (`week-04/`)
- `docs/`: Four approved fictional TXT documents (`lib_hours.txt`, `lib_borrowing.txt`, `exam_hall.txt`, `exam_reval.txt`).
- `qa_bot.py`: Document manifest, overlapping chunker, `KnowledgeBaseQA` retriever, explicit abstention logic, and interactive CLI loop.
- `week4_exercises.py`: Executable demonstrations for Independent Implementation Sequence Steps 1–8.
- `evaluation.csv`: Test and evidence table (`T01`–`T03`) ready for actual observed results.
- `README.md`: Setup, execution commands, dependencies, execution mode, and known limitations.
- `.gitignore`: Excludes `.env`, virtual environments, `__pycache__/`, model caches, and private data.

## Setup & Execution Commands
- **Dependencies:** Python 3.10+ standard library only (`json`, `math`, `re`, `collections`, `dataclasses`, `pathlib`, `typing`). Optional PDF inspection uses `pypdf` (`pip install pypdf`).
- **Execution Mode:** `OFFLINE_RAG` (local lexical Counter vector retrieval with explicit abstention; zero external API calls).

Run the 8 independent exercises and evaluation suite:
```bash
python week4_exercises.py
```

Run the interactive Q&A CLI loop:
```bash
python qa_bot.py
```

## Known Limitations
1. **Lexical Overlap Scoring:** Uses `Counter` cosine similarity offline rather than dense semantic embeddings; paraphrases without shared keywords may fall below `threshold=0.18` and trigger abstention.
2. **Fixed Word-Window Chunking:** Words overlapping at boundaries can improve recall when `overlap` is tuned, though sentences longer than the window size may still split across consecutive chunks.
