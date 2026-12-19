import httpx
from app.config import get_settings


class EmbeddingError(RuntimeError):
    pass


def embed_texts(texts: list[str]) -> list[list[float]]:
    settings = get_settings()
    if not texts:
        return []
    url = f"https://api-inference.huggingface.co/pipeline/feature-extraction/{settings.hf_embed_model}"
    headers = {"Content-Type": "application/json"}
    if settings.hf_api_key:
        headers["Authorization"] = f"Bearer {settings.hf_api_key}"
    payload = {"inputs": texts, "options": {"wait_for_model": True}}

    last_err = None
    for attempt in range(3):
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 503:
                last_err = EmbeddingError("HF model loading, retrying")
                continue
            if resp.status_code >= 400:
                raise EmbeddingError(f"HF embedding error {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            # HF returns either list[list[float]] or list[list[list[float]]] (token embeddings)
            if data and isinstance(data[0], list) and data[0] and isinstance(data[0][0], list):
                # mean pool token embeddings
                out = []
                for token_vecs in data:
                    dim = len(token_vecs[0])
                    sums = [0.0] * dim
                    for v in token_vecs:
                        for i, x in enumerate(v):
                            sums[i] += x
                    n = max(1, len(token_vecs))
                    out.append([x / n for x in sums])
                return out
            if data and isinstance(data[0], list) and (not data[0] or isinstance(data[0][0], (float, int))):
                return data
            raise EmbeddingError("Unexpected HF embedding response shape")
        except (httpx.HTTPError, EmbeddingError) as e:
            last_err = e
    raise EmbeddingError(str(last_err) if last_err else "Embedding failed")


def embed_query(text: str) -> list[float]:
    res = embed_texts([text])
    if not res:
        raise EmbeddingError("Empty embedding result")
    return res[0]
