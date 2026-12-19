from datetime import datetime, timezone
from sqlalchemy.orm import Session
from sqlalchemy import select
from app.db.models import Document, IngestionJob, Chunk
from app.services.pdf import extract_pdf_pages
from app.services.chunker import chunk_pages
from app.services.embedder import embed_texts
from app.config import get_settings


def ingest_document(db: Session, document_id: str) -> None:
    settings = get_settings()
    doc = db.get(Document, document_id)
    if not doc:
        return
    job = db.scalar(select(IngestionJob).where(IngestionJob.document_id == document_id).order_by(IngestionJob.created_at.desc()))
    if not job:
        job = IngestionJob(document_id=document_id, status="pending")
        db.add(job)
        db.commit()
        db.refresh(job)

    try:
        doc.status = "running"
        job.status = "running"
        job.started_at = datetime.now(timezone.utc)
        job.error = None
        db.commit()

        pages = extract_pdf_pages(doc.path)
        doc.page_count = len(pages)
        chunks = chunk_pages(pages, chunk_tokens=settings.chunk_tokens, overlap=settings.chunk_overlap)
        if not chunks:
            raise ValueError("No chunks produced from PDF")

        # clear existing chunks for idempotent re-ingest
        db.query(Chunk).filter(Chunk.document_id == doc.id).delete()
        db.commit()

        batch_size = 16
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            vectors = embed_texts([c["text"] for c in batch])
            if len(vectors) != len(batch):
                raise ValueError("Embedding batch size mismatch")
            for c, vec in zip(batch, vectors):
                db.add(Chunk(
                    document_id=doc.id,
                    chunk_index=c["chunk_index"],
                    page_start=c["page_start"],
                    page_end=c["page_end"],
                    text=c["text"],
                    token_count=c["token_count"],
                    embedding=vec,
                    embedding_model=settings.hf_embed_model,
                ))
            db.commit()

        doc.status = "done"
        job.status = "done"
        job.finished_at = datetime.now(timezone.utc)
        db.commit()
    except Exception as e:
        db.rollback()
        doc = db.get(Document, document_id)
        job = db.scalar(select(IngestionJob).where(IngestionJob.document_id == document_id).order_by(IngestionJob.created_at.desc()))
        if doc:
            doc.status = "failed"
        if job:
            job.status = "failed"
            job.error = str(e)[:2000]
            job.finished_at = datetime.now(timezone.utc)
        db.commit()
