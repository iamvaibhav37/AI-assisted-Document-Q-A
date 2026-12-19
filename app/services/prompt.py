import json
import httpx
from app.config import get_settings


SYSTEM_PROMPT = """You are a document Q&A assistant.
Rules:
- Answer ONLY using the provided sources.
- Cite sources inline using [S1], [S2] etc. Only cite sources you actually used.
- If the answer is not supported by the sources, say exactly: "Not found in the document." and set support to "none".
- Be concise and factual.
Return STRICT JSON only (no markdown) with this schema:
{"answer": string, "citations_used": ["S1"], "support": "supported|partial|none"}"""


def build_prompt(question: str, sources: list[dict]) -> str:
    blocks = []
    for i, s in enumerate(sources, start=1):
        blocks.append(
            f"[S{i}] (doc={s.get('document_name','')}, pages={s['page_start']}-{s['page_end']}, chunk_id={s['chunk_id']})\n{s['text']}"
        )
    context = "\n\n".join(blocks)
    return f"Question:\n{question}\n\nSources:\n{context}\n\nReturn JSON only."


def _call_groq(model: str, messages: list[dict], api_key: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(url, headers=headers, json=payload)
    if resp.status_code >= 400:
        raise RuntimeError(f"Groq error {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def generate_answer(question: str, sources: list[dict]) -> dict:
    settings = get_settings()
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not configured")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(question, sources)},
    ]
    last_err = None
    for model in [settings.groq_model, settings.groq_fallback_model]:
        if not model:
            continue
        try:
            content = _call_groq(model, messages, settings.groq_api_key)
            return parse_llm_json(content)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"LLM generation failed: {last_err}")


def parse_llm_json(content: str) -> dict:
    content = content.strip()
    # strip code fences if any
    if content.startswith("```"):
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].strip()
    try:
        obj = json.loads(content)
    except json.JSONDecodeError:
        # best-effort: extract first JSON object
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            obj = json.loads(content[start:end+1])
        else:
            raise
    answer = str(obj.get("answer", "")).strip()
    citations_used = obj.get("citations_used") or []
    if not isinstance(citations_used, list):
        citations_used = []
    citations_used = [str(c).strip().upper().replace("[", "").replace("]", "") for c in citations_used]
    # normalize S1 format
    norm = []
    for c in citations_used:
        if not c:
            continue
        if not c.startswith("S"):
            c = "S" + c
        norm.append(c)
    support = str(obj.get("support", "partial")).lower().strip()
    if support not in {"supported", "partial", "none"}:
        support = "partial"
    if not answer:
        answer = "Not found in the document."
        support = "none"
    return {"answer": answer, "citations_used": norm, "support": support}
