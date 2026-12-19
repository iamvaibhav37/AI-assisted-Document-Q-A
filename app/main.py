import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.db.init_db import init_db
from app.api.documents import router as documents_router
from app.api.query import router as query_router

app = FastAPI(title="RAG Document QnA", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/health")
def health():
    return {"status": "ok"}


app.include_router(documents_router, prefix="/api", tags=["documents"])
app.include_router(query_router, prefix="/api", tags=["query"])

# Serve minimal UI
UI_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ui")
if os.path.isdir(UI_DIR):
    @app.get("/")
    def index():
        return FileResponse(os.path.join(UI_DIR, "index.html"))

    app.mount("/static", StaticFiles(directory=UI_DIR), name="static")
