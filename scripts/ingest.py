"""Chunk + embed the Medium CSV and upsert everything into Pinecone.

Run from the project root:
  python scripts/ingest.py --csv data/medium-english-50mb.csv --dry-run
  python scripts/ingest.py --csv data/medium-english-50mb.csv --limit 100
  python scripts/ingest.py --csv data/medium-english-50mb.csv

--dry-run only counts tokens and prints the estimated cost, no API calls.
Progress is saved to .ingest_progress.json, so rerunning the script skips
articles that already made it into the index (nothing gets embedded twice).

Needs OPENAI_API_KEY, OPENAI_BASE_URL and PINECONE_API_KEY (see .env.example).
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

from rag_core import config
from rag_core.chunking import chunk_text, get_default_tokenizer

EMBED_PRICE_PER_1M_TOKENS = 0.02  # text-embedding-3-small pricing
PROGRESS_FILE = PROJECT_ROOT / ".ingest_progress.json"
EMBED_BATCH = 100
UPSERT_BATCH = 100
METADATA_TEXT_LIMIT = 8000  # chars of chunk text kept in Pinecone metadata


def load_articles(csv_path: Path, limit: int | None, start: int):
    # article_id = row index in the CSV, stable as long as the file isn't edited
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        count = 0
        for i, row in enumerate(reader):
            if i < start:
                continue
            if limit is not None and count >= limit:
                break
            count += 1
            yield str(i), row


def load_progress() -> set:
    if PROGRESS_FILE.exists():
        return set(json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))["done"])
    return set()


def save_progress(done: set) -> None:
    PROGRESS_FILE.write_text(json.dumps({"done": sorted(done)}), encoding="utf-8")


def build_chunks(article_id: str, row: dict, encode, decode):
    title = (row.get("title") or "").strip()
    text = (row.get("text") or "").strip()
    # put the title inside the text so it gets embedded with every chunk
    full_text = f"{title}\n\n{text}" if title else text
    chunks = chunk_text(full_text, config.CHUNK_SIZE, config.OVERLAP_RATIO,
                        encode=encode, decode=decode)
    out = []
    for j, chunk in enumerate(chunks):
        metadata = {
            "article_id": article_id,
            "title": title[:512],
            "authors": (row.get("authors") or "")[:512],
            "url": (row.get("url") or "")[:512],
            "tags": (row.get("tags") or "")[:512],
            "timestamp": (row.get("timestamp") or "")[:64],
            "chunk": chunk[:METADATA_TEXT_LIMIT],
            "chunk_index": j,
        }
        out.append((f"{article_id}-{j}", chunk, metadata))
    return out


def ensure_index():
    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    existing = {idx["name"] for idx in pc.list_indexes()}
    if config.PINECONE_INDEX not in existing:
        print(f"Creating Pinecone index '{config.PINECONE_INDEX}' "
              f"({config.EMBED_DIMENSIONS} dims, cosine)...")
        pc.create_index(
            name=config.PINECONE_INDEX,
            dimension=config.EMBED_DIMENSIONS,
            metric="cosine",
            spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION),
        )
        while not pc.describe_index(config.PINECONE_INDEX).status["ready"]:
            time.sleep(2)
    return pc.Index(config.PINECONE_INDEX)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="Path to medium-english-50mb.csv")
    parser.add_argument("--limit", type=int, default=None,
                        help="Ingest only the first N articles")
    parser.add_argument("--start", type=int, default=0,
                        help="Skip the first N rows")
    parser.add_argument("--namespace", default=None,
                        help=f"Pinecone namespace (default: {config.PINECONE_NAMESPACE})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only count tokens & estimate cost; no API calls")
    parser.add_argument("--reset-progress", action="store_true",
                        help="Ignore the checkpoint file and start fresh")
    args = parser.parse_args()

    config.validate()
    namespace = args.namespace or config.PINECONE_NAMESPACE
    encode, decode = get_default_tokenizer()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        sys.exit(f"CSV not found: {csv_path}")

    done = set() if args.reset_progress else load_progress()

    # first pass: chunk everything and count tokens, so the cost is known
    # before a single API call is made
    print(f"Chunking (chunk_size={config.CHUNK_SIZE} tokens, "
          f"overlap_ratio={config.OVERLAP_RATIO})...")
    all_items = []  # (vector_id, chunk, metadata)
    total_tokens = 0
    n_articles = 0
    skipped = 0
    for article_id, row in load_articles(csv_path, args.limit, args.start):
        n_articles += 1
        if article_id in done:
            skipped += 1
            continue
        for item in build_chunks(article_id, row, encode, decode):
            total_tokens += len(encode(item[1]))
            all_items.append(item)

    est_cost = total_tokens / 1_000_000 * EMBED_PRICE_PER_1M_TOKENS
    print(f"Articles seen: {n_articles} (already ingested, skipped: {skipped})")
    print(f"Chunks to embed: {len(all_items)}")
    print(f"Tokens to embed: {total_tokens:,}")
    print(f"Estimated embedding cost: ${est_cost:.4f} "
          f"(@ ${EMBED_PRICE_PER_1M_TOKENS}/1M tokens)")

    if args.dry_run:
        print("Dry run — no API calls made.")
        return
    if not all_items:
        print("Nothing to do.")
        return

    # second pass: embed and upsert
    from rag_core.retrieval import embed_texts

    index = ensure_index()
    print(f"Upserting into index '{config.PINECONE_INDEX}', namespace '{namespace}'...")

    # an article only counts as done once ALL of its chunks were upserted
    # (its chunks may be spread over several embed batches)
    chunks_total: dict[str, int] = {}
    for _, _, metadata in all_items:
        chunks_total[metadata["article_id"]] = chunks_total.get(metadata["article_id"], 0) + 1
    chunks_upserted: dict[str, int] = {}

    def record_upserted(vectors: list) -> None:
        for v in vectors:
            aid = v["metadata"]["article_id"]
            chunks_upserted[aid] = chunks_upserted.get(aid, 0) + 1
            if chunks_upserted[aid] == chunks_total[aid]:
                done.add(aid)

    buffer = []
    t0 = time.time()
    for i in range(0, len(all_items), EMBED_BATCH):
        batch = all_items[i : i + EMBED_BATCH]
        vectors = embed_texts([chunk for _, chunk, _ in batch])
        for (vec_id, _, metadata), vec in zip(batch, vectors):
            buffer.append({"id": vec_id, "values": vec, "metadata": metadata})

        while len(buffer) >= UPSERT_BATCH:
            index.upsert(vectors=buffer[:UPSERT_BATCH], namespace=namespace)
            record_upserted(buffer[:UPSERT_BATCH])
            buffer = buffer[UPSERT_BATCH:]
        save_progress(done)

        pct = 100 * (i + len(batch)) / len(all_items)
        rate = (i + len(batch)) / max(time.time() - t0, 1e-9)
        print(f"  {pct:5.1f}%  ({i + len(batch)}/{len(all_items)} chunks, "
              f"{rate:.0f} chunks/s)", flush=True)

    if buffer:
        index.upsert(vectors=buffer, namespace=namespace)
        record_upserted(buffer)
        save_progress(done)

    print(f"Done. {len(all_items)} chunks upserted in {time.time() - t0:.0f}s.")
    print(f"Actual embedded tokens ~{total_tokens:,} (~${est_cost:.4f}).")


if __name__ == "__main__":
    main()
