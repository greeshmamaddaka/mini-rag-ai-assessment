import uuid, time
from functools import lru_cache
from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding
from sentence_transformers import CrossEncoder
from groq import Groq
from .config import settings

@lru_cache(maxsize=1)
def embedder():
    return TextEmbedding(model_name=settings.embedding_model)

@lru_cache(maxsize=1)
def reranker():
    return CrossEncoder(settings.reranker_model)

@lru_cache(maxsize=1)
def qdrant():
    if not settings.qdrant_url or not settings.qdrant_api_key:
        raise RuntimeError("Configure QDRANT_URL and QDRANT_API_KEY in backend/.env")
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=30)
    names = {c.name for c in client.get_collections().collections}
    if settings.qdrant_collection not in names:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
        )
    return client

@lru_cache(maxsize=1)
def llm():
    if not settings.groq_api_key:
        raise RuntimeError("Configure GROQ_API_KEY in backend/.env")
    return Groq(api_key=settings.groq_api_key)

def vectorize(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in embedder().embed(texts)]

def store_chunks(chunks, title: str, source: str = "pasted_text") -> int:
    vectors = vectorize([c.text for c in chunks])
    points = []
    for c, vector in zip(chunks, vectors):
        points.append(models.PointStruct(id=str(uuid.uuid4()), vector=vector, payload={
            "text": c.text, "title": title, "source": source,
            "section": c.section, "position": c.position,
        }))
    qdrant().upsert(collection_name=settings.qdrant_collection, points=points, wait=True)
    return len(points)

def retrieve(question: str):
    vector = vectorize([question])[0]
    result = qdrant().query_points(collection_name=settings.qdrant_collection, query=vector,
        limit=settings.top_k, with_payload=True).points
    docs = [{**(p.payload or {}), "vector_score": float(p.score)} for p in result]
    # MMR-like diversity pass: greedily penalize near-duplicate text overlap.
    selected = []
    for doc in docs:
        words = set(doc.get("text", "").lower().split())
        redundancy = max((len(words & set(x.get("text", "").lower().split())) / max(1, len(words | set(x.get("text", "").lower().split()))) for x in selected), default=0)
        doc["mmr_score"] = 0.75 * doc["vector_score"] - 0.25 * redundancy
        selected.append(doc)
    selected.sort(key=lambda x: x["mmr_score"], reverse=True)
    return selected

def rerank(question: str, docs: list[dict]):
    if not docs: return []
    scores = reranker().predict([(question, d["text"]) for d in docs])
    ranked = sorted(zip(docs, scores), key=lambda x: float(x[1]), reverse=True)
    return [{**d, "rerank_score": float(s)} for d, s in ranked[:settings.rerank_top_n]]

def generate_answer(question: str, docs: list[dict]):
    if not docs or max(d["rerank_score"] for d in docs) < settings.min_relevance_score:
        return "I couldn't find sufficiently relevant information in the indexed documents to answer that question. Please add a relevant document or ask a question supported by the available sources.", True
    context = "\n\n".join(f"[{i}] Title: {d.get('title')} | Section: {d.get('section')}\n{d['text']}" for i,d in enumerate(docs,1))
    response = llm().chat.completions.create(model=settings.llm_model, temperature=0.1, max_tokens=700,
        messages=[{"role":"system","content":"Answer only from the supplied context. Cite every factual claim with inline source markers such as [1]. If the context does not support an answer, say so clearly. Never invent citations."},
                  {"role":"user","content":f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nGive a concise, grounded answer with inline citations."}])
    return response.choices[0].message.content or "No answer was generated.", False
