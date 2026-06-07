from functools import lru_cache
from typing import Dict, List, Optional

from . import config


@lru_cache(maxsize=1)
def get_openai_client():
    from openai import OpenAI

    kwargs = {}
    if config.OPENAI_BASE_URL:
        kwargs["base_url"] = config.OPENAI_BASE_URL
    return OpenAI(**kwargs)  # OPENAI_API_KEY is picked up from env by the SDK


@lru_cache(maxsize=1)
def get_pinecone_index():
    import os

    from pinecone import Pinecone

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    return pc.Index(config.PINECONE_INDEX)


def embed_texts(texts: List[str]) -> List[List[float]]:
    client = get_openai_client()
    resp = client.embeddings.create(model=config.EMBED_MODEL, input=texts)
    return [item.embedding for item in sorted(resp.data, key=lambda d: d.index)]


def embed_query(question: str) -> List[float]:
    return embed_texts([question])[0]


def query_index(
    vector: List[float],
    top_k: Optional[int] = None,
    namespace: Optional[str] = None,
    max_chunks_per_article: Optional[int] = None,
) -> List[Dict]:
    top_k = top_k or config.TOP_K
    namespace = namespace or config.PINECONE_NAMESPACE
    cap = max_chunks_per_article or config.MAX_CHUNKS_PER_ARTICLE

    index = get_pinecone_index()
    result = index.query(
        vector=vector,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
    )

    contexts: List[Dict] = []
    per_article: Dict[str, int] = {}
    for m in result.matches:
        md = m.metadata or {}
        article_id = str(md.get("article_id", ""))
        # don't let one article hog the context (see config.MAX_CHUNKS_PER_ARTICLE)
        if per_article.get(article_id, 0) >= cap:
            continue
        per_article[article_id] = per_article.get(article_id, 0) + 1
        contexts.append(
            {
                "article_id": article_id,
                "title": md.get("title", ""),
                "authors": md.get("authors", ""),
                "url": md.get("url", ""),
                "tags": md.get("tags", ""),
                "timestamp": md.get("timestamp", ""),
                "chunk": md.get("chunk", ""),
                "score": float(m.score),
            }
        )
    return contexts


def chat_completion(system_prompt: str, user_prompt: str) -> str:
    client = get_openai_client()
    resp = client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content or ""
