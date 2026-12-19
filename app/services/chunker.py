import tiktoken

_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def chunk_pages(pages: list[dict], chunk_tokens: int = 600, overlap: float = 0.13) -> list[dict]:
    """Token-aware chunking across pages. Each unit is a paragraph/line block with page metadata."""
    units: list[dict] = []
    for p in pages:
        page = p["page"]
        raw = p.get("text", "")
        if not raw.strip():
            continue
        # split by paragraphs, fall back to lines
        parts = [x.strip() for x in raw.split("\n\n") if x.strip()]
        if not parts:
            parts = [x.strip() for x in raw.split("\n") if x.strip()]
        for part in parts:
            units.append({"page": page, "text": part, "tokens": count_tokens(part)})

    chunks: list[dict] = []
    cur: list[dict] = []
    cur_tokens = 0
    overlap_tokens = max(0, int(chunk_tokens * overlap))
    chunk_index = 0

    def flush():
        nonlocal cur, cur_tokens, chunk_index
        if not cur:
            return
        text = "\n\n".join(u["text"] for u in cur).strip()
        if not text:
            cur, cur_tokens = [], 0
            return
        chunks.append({
            "chunk_index": chunk_index,
            "page_start": min(u["page"] for u in cur),
            "page_end": max(u["page"] for u in cur),
            "text": text,
            "token_count": count_tokens(text),
        })
        chunk_index += 1
        # build overlap tail
        if overlap_tokens > 0:
            tail = []
            t = 0
            for u in reversed(cur):
                tail.insert(0, u)
                t += u["tokens"]
                if t >= overlap_tokens:
                    break
            cur = tail
            cur_tokens = sum(u["tokens"] for u in cur)
        else:
            cur, cur_tokens = [], 0

    for unit in units:
        # if a single unit is huge, split by words
        if unit["tokens"] > chunk_tokens:
            words = unit["text"].split()
            step = max(1, chunk_tokens - overlap_tokens)
            start = 0
            while start < len(words):
                window = words[start:start + chunk_tokens]
                txt = " ".join(window).strip()
                if txt:
                    chunks.append({
                        "chunk_index": chunk_index,
                        "page_start": unit["page"],
                        "page_end": unit["page"],
                        "text": txt,
                        "token_count": count_tokens(txt),
                    })
                    chunk_index += 1
                start += step
            cur, cur_tokens = [], 0
            continue

        if cur_tokens + unit["tokens"] > chunk_tokens and cur:
            flush()
        cur.append(unit)
        cur_tokens += unit["tokens"]

    flush()
    # reindex
    for i, c in enumerate(chunks):
        c["chunk_index"] = i
    return chunks
