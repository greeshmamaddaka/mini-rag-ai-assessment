# Mini RAG — AI Engineer Assessment

A small Retrieval-Augmented Generation application with text/file ingestion, hosted Qdrant vector storage, BGE embeddings, diversity-aware retrieval, Cross-Encoder reranking, grounded Groq answers, inline citations, source snippets, latency and rough token/cost estimates.

## Architecture

```mermaid
flowchart TD
  U[React frontend] -->|paste text / PDF / DOCX / TXT| API[FastAPI]
  API --> EX[Text extraction]
  EX --> CH[Paragraph-aware chunking]
  CH --> EM[BGE small embeddings]
  EM --> Q[(Qdrant Cloud collection)]
  U -->|question| API
  API --> RET[Top-k vector retrieval + MMR-like diversity]
  RET --> RR[Cross-Encoder reranker]
  RR --> CTX[Ranked source context]
  CTX --> LLM[Groq LLM]
  LLM --> ANS[Answer + inline citations]
  ANS --> U
```

## Stack
- Frontend: React 18 + Vite + custom responsive CSS
- API: FastAPI + Uvicorn
- Hosted vector DB: Qdrant Cloud, cosine distance, collection `minirag_documents`
- Embeddings: `BAAI/bge-small-en-v1.5` via FastEmbed (384 dimensions)
- Retrieval: top-k dense vector retrieval followed by a greedy lexical-overlap diversity pass (MMR-inspired)
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Generation: Groq API, default model `llama-3.3-70b-versatile`

## Chunking and index configuration
- Chunk target: 900 characters (paragraph-aware; long paragraphs are split)
- Overlap: 120 characters
- Metadata: source, title, section, position
- Collection: `minirag_documents`
- Vector dimension: 384
- Distance: cosine
- Upsert: UUID point IDs; re-ingesting creates new points (no automatic deduplication). For production, add document-level replacement/deletion and stable IDs.

> Note: The assignment gives token-based chunking as an example. This implementation uses a clearly documented character-based chunker. Character counts are not equivalent to tokens; tune based on corpus and evaluation.

## Local quick start

### 1. Create cloud/API credentials
1. Create a Qdrant Cloud cluster and copy its HTTPS URL and API key.
2. Create a Groq API key.
3. Copy `backend/.env.example` to `backend/.env` and fill in `QDRANT_URL`, `QDRANT_API_KEY`, and `GROQ_API_KEY`.

### 2. Start backend
```bash
cd backend
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

First startup downloads embedding and reranker models. CPU inference can take time.

### 3. Start frontend
```bash
cd frontend
npm install
# copy .env.example to .env if API is not localhost:8000
npm run dev
```
Open http://localhost:5173. API docs: http://localhost:8000/docs.

## API
- `GET /health` — health check
- `POST /api/ingest` — JSON `{ "title": "...", "text": "..." }`
- `POST /api/upload` — multipart file upload (PDF, DOCX, TXT, MD)
- `POST /api/query` — JSON `{ "question": "..." }`

## Evaluation
`backend/evaluation/gold_set.json` contains five starter evaluation prompts. Evaluate manually against a known source document and record whether each expected fact is retrieved and correctly answered. Report Success@5 = correctly answered questions / 5. Precision@k = relevant retrieved chunks / retrieved chunks; Recall@k = relevant retrieved chunks / all relevant chunks in the labeled corpus. The gold set is a template: meaningful numeric precision/recall requires human-labeled relevant chunks for a fixed evaluation corpus. Do not report fabricated scores.

## Security and production notes
- API keys stay server-side in backend environment variables; never put them in frontend variables.
- Configure CORS to the exact deployed frontend origin.
- Add rate limiting, authentication, file-size limits, malware scanning, tenant isolation, deletion controls, and structured observability before production use.
- Upload currently reads files into memory; enforce platform request-size limits for public deployment.
- The rough cost estimate is illustrative, uses a fixed approximation, and is not provider billing data. Confirm current model prices before presenting it as a cost figure.
- Retrieval diversity is MMR-inspired lexical overlap, not exact vector-space MMR. This is disclosed rather than overstated.
- Qdrant collection setup assumes the configured embedding model returns 384-dimensional vectors.

## Deployment
- Backend: Render using `backend/Dockerfile` and `backend/render.yaml`. Set Qdrant/Groq secrets in the Render dashboard.
- Frontend: Vercel; set `VITE_API_URL` to the deployed backend URL and deploy the `frontend` directory.
- Set `FRONTEND_ORIGIN` on backend to the deployed frontend origin.
- Verify `/health`, ingest a test document, query it, check citations and no-answer behavior, then run the evaluation set before submission.

## Remarks / trade-offs
- Character-based chunking was selected to keep dependencies and behavior simple; token-aware chunking is a next improvement.
- The MMR-like pass uses lexical overlap for diversity; true MMR should use document/query embedding similarities.
- Model cold starts and CPU inference can make the first request slow.
- Ingestion is append-only; add stable document IDs and delete/replace semantics for repeated uploads.
- Five question prompts are provided, but evaluation metrics require a labeled corpus and manual relevance judgments.
