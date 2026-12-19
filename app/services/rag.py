import time
from sqlalchemy.orm import Session
from app.config import get_settings
from app.db.models import Document, QALog
from app.services.retriever import hybrid_search
from app.services.prompt import generate_answer


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def compute_confidence(retrieved: list[dict], valid_citations: list[dict], support: str, not_found: bool) -> float:
    if not_found or support == "none" or not valid_citations:
        # still give a tiny signal from retrieval but cap low
        base = 0.0
        if retrieved:
            top3 = retrieved[:3]
            base = min(1.0, sum(r.get("norm_score", 0.0) for r in top3) / max(1, len(top3))) * 0.15
        return round(_clamp(base, 0.0, 0.25), 2)

    top3 = retrieved[:3]
    retrieval = min(1.0, sum(r.get("norm_score", 0.0) for r in top3) / max(1, len(top3))) * 0.55
    coverage = min(1.0, len(valid_citations) / max(1, len(retrieved))) * 0.25
    answerability = {"supported": 0.20, "partial": 0.10, "none": 0.0}.get(support, 0.10)
    return round(_clamp(retrieval + coverage + answerability, 0.0, 1.0), 2)


def answer_question(db: Session, document_id: str, question: str, top_k: int | None = None) -> dict:
    settings = get_settings()
    t0 = time.time()
    doc = db.get(Document, document_id)
    if not doc:
        raise ValueError("Document not found")
    if doc.status != "done":
        raise ValueError(f"Document is not ready (status={doc.status})")

    search = hybrid_search(db, document_id=document_id, question=question, top_k=top_k)
    retrieved = search["results"]

    # evidence gate
    not_found = False
    if not retrieved:
        not_found = True
    # no lexical/semantic signal at all
    if search.get("semantic_count", 0) == 0 and search.get("lexical_count", 0) == 0:
        not_found = True
    # weak evidence: low best semantic similarity and no lexical match
    if retrieved and not not_found:
        best_sem = max((r.get("sem_score") or -1.0) for r in retrieved)
        has_lex = any(r.get("lex_rank") is not None for r in retrieved)
        if best_sem < 0.20 and not has_lex:
            not_found = True

    source_map = {}
    sources_for_llm = []
    for i, r in enumerate(retrieved, start=1):
        sid = f"S{i}"
        source_map[sid] = r
        sources_for_llm.append({
            "source_id": sid,
            "document_name": doc.name,
            "page_start": r["page_start"],
            "page_end": r["page_end"],
            "chunk_id": r["chunk_id"],
            "text": r["text"],
        })

    if not_found or not sources_for_llm:
        answer = "Not found in the document."
        llm = {"answer": answer, "citations_used": [], "support": "none"}
        valid_citations = []
    else:
        llm = generate_answer(question, sources_for_llm)
        # validate citations
        valid_citations = []
        seen = set()
        for sid in llm.get("citations_used", []):
            r = source_map.get(sid)
            if not r or sid in seen:
                continue
            seen.add(sid)
            snippet = r["text"].strip().replace("\n", " ")
            if len(snippet) > 280:
                snippet = snippet[:277] + "..."
            valid_citations.append({
                "source_id": sid,
                "document_id": doc.id,
                "document_name": doc.name,
                "page_start": r["page_start"],
                "page_end": r["page_end"],
                "chunk_id": r["chunk_id"],
                "snippet": snippet,
                "score": round(float(r.get("rrf_score", 0.0)), 6),
            })
        # if model claimed supported but no valid citations, downgrade
        if not valid_citations and llm.get("support") == "supported":
            llm["support"] = "partial"
        if llm.get("support") == "none":
            llm["answer"] = "Not found in the document."
            valid_citations = []

        answer = llm["answer"]

    confidence = compute_confidence(retrieved, valid_citations, llm.get("support", "none"), not_found=(answer == "Not found in the document." and not valid_citations))

    retrieved_debug = []
    for i, r in enumerate(retrieved, start=1):
        snippet = r["text"].strip().replace("\n", " ")
        retrieved_debug.append({
            "source_id": f"S{i}",
            "chunk_id": r["chunk_id"],
            "page_start": r["page_start"],
            "page_end": r["page_end"],
            "rrf_score": round(float(r.get("rrf_score", 0.0)), 6),
            "norm_score": round(float(r.get("norm_score", 0.0)), 6),
            "sem_rank": r.get("sem_rank"),
            "lex_rank": r.get("lex_rank"),
            "snippet": snippet[:200] + ("..." if len(snippet) > 200 else ""),
        })

    latency_ms = int((time.time() - t0) * 1000)
    log = QALog(
        document_id=doc.id,
        question=question,
        retrieved_ids=[r["chunk_id"] for r in retrieved],
        answer=answer,
        citations=valid_citations,
        confidence=confidence,
        latency_ms=latency_ms,
    )
    db.add(log)
    db.commit()

    return {
        "answer": answer,
        "confidence": confidence,
        "citations": valid_citations,
        "retrieved": retrieved_debug,
    }
