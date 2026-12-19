import math
from sqlalchemy import text
from sqlalchemy.orm import Session
from app.config import get_settings
from app.services.embedder import embed_query


def _normalize_scores(rows: list[dict], key: str) -> None:
    if not rows:
        return
    vals = [r[key] for r in rows]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        for r in rows:
            r["norm"] = 1.0 if hi > 0 else 0.0
    else:
        for r in rows:
            r["norm"] = (r[key] - lo) / (hi - lo)


def hybrid_search(db: Session, document_id: str, question: str, top_k: int | None = None) -> dict:
    settings = get_settings()
    top_k = top_k or settings.top_k
    n_sem = settings.top_n_semantic
    n_lex = settings.top_n_lexical
    rrf_k = settings.rrf_k

    qvec = embed_query(question)
    # pgvector expects string literal for vector param in raw SQL
    qvec_literal = "[" + ",".join(f"{x:.8f}" for x in qvec) + "]"

    sem = db.execute(text(
        """
        SELECT id, document_id, chunk_index, page_start, page_end, text,
               1 - (embedding <=> (:qvec)::vector) AS sem_score
        FROM chunks
        WHERE document_id = :doc_id AND embedding IS NOT NULL
        ORDER BY embedding <=> (:qvec)::vector
        LIMIT :limit
        """
    ), {"qvec": qvec_literal, "doc_id": document_id, "limit": n_sem}).mappings().all()

    lex = db.execute(text(
        """
        SELECT id, document_id, chunk_index, page_start, page_end, text,
               ts_rank_cd(tsv, websearch_to_tsquery('english', :q)) AS lex_score
        FROM chunks
        WHERE document_id = :doc_id
          AND tsv @@ websearch_to_tsquery('english', :q)
        ORDER BY lex_score DESC
        LIMIT :limit
        """
    ), {"q": question, "doc_id": document_id, "limit": n_lex}).mappings().all()

    sem_rows = [dict(r) for r in sem]
    lex_rows = [dict(r) for r in lex]
    for i, r in enumerate(sem_rows, start=1):
        r["sem_rank"] = i
    for i, r in enumerate(lex_rows, start=1):
        r["lex_rank"] = i

    fused: dict[str, dict] = {}
    def add(rows, rank_key):
        for r in rows:
            cid = r["id"]
            if cid not in fused:
                fused[cid] = {
                    "chunk_id": cid,
                    "document_id": r["document_id"],
                    "chunk_index": r["chunk_index"],
                    "page_start": r["page_start"],
                    "page_end": r["page_end"],
                    "text": r["text"],
                    "sem_score": r.get("sem_score"),
                    "lex_score": r.get("lex_score"),
                    "sem_rank": r.get("sem_rank"),
                    "lex_rank": r.get("lex_rank"),
                    "rrf_score": 0.0,
                }
            else:
                # fill missing rank/score from other list
                for k in ("sem_score", "lex_score", "sem_rank", "lex_rank"):
                    if fused[cid].get(k) is None and r.get(k) is not None:
                        fused[cid][k] = r[k]
            fused[cid]["rrf_score"] += 1.0 / (rrf_k + r[rank_key])

    add(sem_rows, "sem_rank")
    add(lex_rows, "lex_rank")

    merged = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
    # normalize for confidence/evidence gate
    if merged:
        vals = [m["rrf_score"] for m in merged]
        lo, hi = min(vals), max(vals)
        for m in merged:
            m["norm_score"] = 1.0 if hi - lo < 1e-9 else (m["rrf_score"] - lo) / (hi - lo)
    top = merged[:top_k]
    return {
        "results": top,
        "semantic_count": len(sem_rows),
        "lexical_count": len(lex_rows),
        "merged_count": len(merged),
        "top_raw_score": merged[0]["rrf_score"] if merged else 0.0,
        "top_norm_score": merged[0]["norm_score"] if merged else 0.0,
    }
