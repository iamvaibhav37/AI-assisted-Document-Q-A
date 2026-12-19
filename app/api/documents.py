import os
import hashlib
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from sqlalchemy import select, func
from app.db.session import get_db
from app.db.models import Document, IngestionJob, Chunk
from app.schemas import UploadResponse, DocumentOut, StatusResponse
from app.config import get_settings
from app.services.ingest import ingest_document

router = APIRouter()


def _save_upload(file: UploadFile, dest_path: str) -> str:
    hasher = hashlib.sha256()
    with open(dest_path, "wb") as f:
        while True:
            chunk = file.file.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            f.write(chunk)
    return hasher.hexdigest()


@router.post("/documents", response_model=UploadResponse)
def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported")
    settings = get_settings()
    os.makedirs(settings.data_dir, exist_ok=True)

    tmp_path = os.path.join(settings.data_dir, f"tmp_{os.urandom(6).hex()}.pdf")
    sha = _save_upload(file, tmp_path)

    existing = db.scalar(select(Document).where(Document.sha256 == sha))
    if existing:
        # remove temp file, return existing
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        job = db.scalar(select(IngestionJob).where(IngestionJob.document_id == existing.id).order_by(IngestionJob.created_at.desc()))
        if not job:
            job = IngestionJob(document_id=existing.id, status=existing.status)
            db.add(job)
            db.commit()
            db.refresh(job)
        return UploadResponse(
            document=DocumentOut(id=existing.id, name=existing.name, status=existing.status, page_count=existing.page_count),
            job_id=job.id,
            duplicate=True,
        )

    final_path = os.path.join(settings.data_dir, f"{sha}.pdf")
    os.replace(tmp_path, final_path)
    doc = Document(name=file.filename, path=final_path, sha256=sha, status="pending")
    db.add(doc)
    db.commit()
    db.refresh(doc)

    job = IngestionJob(document_id=doc.id, status="pending")
    db.add(job)
    db.commit()
    db.refresh(job)

    background_tasks.add_task(_run_ingest, doc.id)
    return UploadResponse(
        document=DocumentOut(id=doc.id, name=doc.name, status=doc.status, page_count=doc.page_count),
        job_id=job.id,
        duplicate=False,
    )


def _run_ingest(document_id: str) -> None:
    # run in its own session for background task
    from app.db.session import SessionLocal
    db = SessionLocal()
    try:
        ingest_document(db, document_id)
    finally:
        db.close()


@router.get("/documents/{document_id}/status", response_model=StatusResponse)
def get_status(document_id: str, db: Session = Depends(get_db)):
    doc = db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    chunk_count = db.scalar(select(func.count()).select_from(Chunk).where(Chunk.document_id == doc.id)) or 0
    job = db.scalar(select(IngestionJob).where(IngestionJob.document_id == doc.id).order_by(IngestionJob.created_at.desc()))
    return StatusResponse(
        document_id=doc.id,
        status=doc.status,
        page_count=doc.page_count,
        chunk_count=chunk_count,
        error=job.error if job else None,
    )


@router.get("/documents/{document_id}/chunks/{chunk_id}")
def get_chunk(document_id: str, chunk_id: str, db: Session = Depends(get_db)):
    chunk = db.get(Chunk, chunk_id)
    if not chunk or chunk.document_id != document_id:
        raise HTTPException(status_code=404, detail="Chunk not found")
    return {
        "id": chunk.id,
        "document_id": chunk.document_id,
        "chunk_index": chunk.chunk_index,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "text": chunk.text,
        "token_count": chunk.token_count,
    }


@router.get("/documents")
def list_documents(db: Session = Depends(get_db)):
    docs = db.scalars(select(Document).order_by(Document.created_at.desc())).all()
    return [DocumentOut(id=d.id, name=d.name, status=d.status, page_count=d.page_count) for d in docs]
