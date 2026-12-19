# RAG Document QnA (MVP)

Single-user RAG app: upload a text PDF, hybrid retrieval (pgvector semantic + Postgres FTS lexical, RRF), LLM answer with citations and a confidence score (0-1).

## Stack
- FastAPI + Postgres + pgvector + FTS
- Embeddings: HuggingFace Inference `BAAI/bge-small-en-v1.5`
- LLM: Groq `llama-3.3-70b-versatile` (fallback `llama-3.1-8b-instant`)

## Setup
1. Start Postgres (with pgvector):
   ```powershell
   docker compose up -d
   ```
2. Create env and install deps:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   Copy-Item .env.example .env
   ```
3. Edit `.env` and set `GROQ_API_KEY` and `HF_API_KEY` (HF key optional for some models, recommended).
4. Run API:
   ```powershell
   uvicorn app.main:app --reload
   ```
5. Open http://localhost:8000

## API
- `POST /api/documents` (multipart `file`) - upload/index PDF
- `GET /api/documents` - list documents
- `GET /api/documents/{id}/status` - ingestion status
- `POST /api/query` `{ "document_id": "...", "question": "..." }`
- `GET /api/documents/{id}/chunks/{chunk_id}` - chunk preview

## Query response
```json
{
  "answer": "... [S1]",
  "confidence": 0.82,
  "citations": [{"source_id":"S1","document_name":"...","page_start":2,"page_end":2,"chunk_id":"...","snippet":"...","score":0.032}],
  "retrieved": []
}
```

## Confidence (0-1)
- 0.55 retrieval strength (mean normalized top-3 fused scores)
- 0.25 citation coverage (valid cited / retrieved)
- 0.20 answerability (`supported=0.20, partial=0.10, none=0`)
- Gated to <=0.25 for no-answer / unsupported cases.

## Notes
- Text-only PDFs (no OCR/tables extraction beyond PyMuPDF text).
- Chunking: ~600 tokens, 13% overlap.
- Eval scaffolding: `eval/run_eval.py` (QASPER/SQuAD subset format).
