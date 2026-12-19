from sqlalchemy import text
from app.db.session import engine, Base
from app.config import get_settings


def init_db() -> None:
    dim = get_settings().embed_dim
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        # add FTS tsvector column if missing
        conn.execute(text(
            """
            ALTER TABLE chunks
            ADD COLUMN IF NOT EXISTS tsv tsvector
            GENERATED ALWAYS AS (to_tsvector('english', coalesce(text, ''))) STORED
            """
        ))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_chunks_tsv ON chunks USING GIN (tsv)"))
        # vector index (ivfflat works without superuser; hnsw also ok on pg16 pgvector)
        conn.execute(text(
            f"""
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_indexes WHERE indexname = 'ix_chunks_embedding_hnsw'
                ) THEN
                    CREATE INDEX ix_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
                END IF;
            END$$;
            """
        ))
