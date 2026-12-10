import io, time, logging
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from docx import Document
from .config import settings
from .schemas import IngestRequest, QueryRequest, QueryResponse, Source
from .chunking import split_into_chunks
from .services import store_chunks, retrieve, rerank, generate_answer

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Mini RAG API", version="1.0.0", description="Hosted vector search, reranking and cited LLM answers")
app.add_middleware(CORSMiddleware, allow_origins=[settings.frontend_origin, "http://localhost:5173"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.get("/health")
def health(): return {"status":"ok", "service":"mini-rag-api"}

@app.post("/api/ingest")
def ingest(body: IngestRequest):
    try:
        chunks = split_into_chunks(body.text, settings.chunk_size, settings.chunk_overlap)
        count = store_chunks(chunks, body.title)
        return {"message":"Document indexed successfully", "title":body.title, "chunks_indexed":count,
                "chunk_size_chars":settings.chunk_size, "overlap_chars":settings.chunk_overlap,
                "embedding_model":settings.embedding_model, "collection":settings.qdrant_collection}
    except Exception as e:
        logging.exception("Ingestion failed")
        raise HTTPException(500, str(e))

@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    data = await file.read()
    try:
        if file.filename.lower().endswith(".pdf"):
            reader = PdfReader(io.BytesIO(data)); text = "\n\n".join(p.extract_text() or "" for p in reader.pages)
        elif file.filename.lower().endswith(".docx"):
            doc = Document(io.BytesIO(data)); text = "\n\n".join(p.text for p in doc.paragraphs)
        elif file.filename.lower().endswith((".txt", ".md")):
            text = data.decode("utf-8", errors="replace")
        else: raise HTTPException(400, "Supported formats: PDF, DOCX, TXT, MD")
        if len(text.strip()) < 20: raise HTTPException(400, "No extractable text found in this file")
        chunks = split_into_chunks(text, settings.chunk_size, settings.chunk_overlap)
        count = store_chunks(chunks, file.filename, source=file.filename)
        return {"message":"File indexed successfully", "title":file.filename, "chunks_indexed":count}
    except HTTPException: raise
    except Exception as e:
        logging.exception("File upload failed"); raise HTTPException(500, str(e))

@app.post("/api/query", response_model=QueryResponse)
def query(body: QueryRequest):
    started = time.perf_counter()
    try:
        found = retrieve(body.question)
        ranked = rerank(body.question, found)
        answer, abstained = generate_answer(body.question, ranked)
        sources = [Source(citation_id=i, title=d.get("title","Untitled"), section=d.get("section","General"),
                    position=int(d.get("position",0)), text=d["text"], score=round(d.get("rerank_score",0),4)) for i,d in enumerate(ranked,1)]
        elapsed = int((time.perf_counter()-started)*1000)
        input_est = max(1, len((body.question + " ".join(s.text for s in sources)).split())*1.3)
        output_est = max(1, len(answer.split())*1.3)
        # Transparent rough estimate only; pricing varies by model/provider.
        cost = (input_est*0.00000059) + (output_est*0.00000079)
        return QueryResponse(answer=answer, sources=sources, latency_ms=elapsed,
            input_tokens_estimate=int(input_est), output_tokens_estimate=int(output_est), cost_estimate_usd=round(cost,6),
            retrieved_count=len(found), reranked_count=len(ranked), abstained=abstained)
    except Exception as e:
        logging.exception("Query failed"); raise HTTPException(500, str(e))
