"""All the knobs in one place. Everything can be overridden through env vars,
which also keeps /api/stats honest about what the deployment actually runs."""

import os

# chosen values - reasoning is in the README
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "512"))
OVERLAP_RATIO = float(os.getenv("RAG_OVERLAP_RATIO", "0.15"))
TOP_K = int(os.getenv("RAG_TOP_K", "8"))

# cap chunks coming from the same article, otherwise one long article can
# fill the whole context and "list 3 articles" questions break
MAX_CHUNKS_PER_ARTICLE = int(os.getenv("RAG_MAX_CHUNKS_PER_ARTICLE", "3"))

EMBED_MODEL = os.getenv("EMBED_MODEL", "4UHRUIN-text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "4UHRUIN-gpt-5-mini")
EMBED_DIMENSIONS = int(os.getenv("EMBED_DIMENSIONS", "1536"))

# the course's OpenAI-compatible endpoint, set in .env / Vercel settings
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")

PINECONE_INDEX = os.getenv("PINECONE_INDEX", "medium-rag")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "prod")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")


class ConfigError(ValueError):
    pass


def validate() -> None:
    # the limits from the assignment
    if not (1 <= CHUNK_SIZE <= 1024):
        raise ConfigError(f"chunk_size must be in [1, 1024], got {CHUNK_SIZE}")
    if not (0.0 <= OVERLAP_RATIO <= 0.3):
        raise ConfigError(f"overlap_ratio must be in [0, 0.3], got {OVERLAP_RATIO}")
    if not (1 <= TOP_K <= 30):
        raise ConfigError(f"top_k must be in [1, 30], got {TOP_K}")
    if MAX_CHUNKS_PER_ARTICLE < 1:
        raise ConfigError("MAX_CHUNKS_PER_ARTICLE must be >= 1")


def stats() -> dict:
    # exact field names required by GET /api/stats
    return {
        "chunk_size": CHUNK_SIZE,
        "overlap_ratio": OVERLAP_RATIO,
        "top_k": TOP_K,
    }
