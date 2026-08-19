#!/usr/bin/env python3
"""
embed_and_upsert.py

Reads java_chunks.jsonl (from chunk_java.py), embeds each chunk using
BAAI/bge-m3, and upserts them into your local Qdrant instance with
repo/path/class/method metadata attached -- so later you can filter
retrieval by any of those fields, not just similarity.

Usage:
    python3 embed_and_upsert.py
"""

import json
import uuid
import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

try:
    from tqdm import tqdm
    HAVE_TQDM = True
except ImportError:
    HAVE_TQDM = False

INPUT_FILE = "java_chunks.jsonl"
COLLECTION_NAME = "java_code_chunks"
MODEL_NAME = "BAAI/bge-m3"
BATCH_SIZE = 8          # reduced from 32 -- 6GB VRAM can't hold large batches of long code chunks
MAX_SEQ_LENGTH = 2048    # caps any unusually long method chunk so it can't spike memory
VECTOR_SIZE = 1024  # BGE-M3's embedding dimension

print(f"Loading embedding model: {MODEL_NAME} (this may take a minute the first time)...")
model = SentenceTransformer(
    MODEL_NAME,
    model_kwargs={"torch_dtype": torch.float16},  # half precision -- roughly halves VRAM use
)
model.max_seq_length = MAX_SEQ_LENGTH
print(f"Model loaded. Using device: {model.device}\n")

print("Connecting to local Qdrant instance...")
client = QdrantClient(host="localhost", port=6333)

# Create the collection if it doesn't already exist
existing_collections = [c.name for c in client.get_collections().collections]
if COLLECTION_NAME not in existing_collections:
    print(f"Creating collection '{COLLECTION_NAME}'...")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )
else:
    print(f"Collection '{COLLECTION_NAME}' already exists -- will add to it.")

# Load all chunks into memory (fine at this scale; switch to streaming batches if this grows huge)
print(f"\nReading chunks from {INPUT_FILE}...")
chunks = []
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            chunks.append(json.loads(line))
        except json.JSONDecodeError:
            continue

print(f"Loaded {len(chunks):,} chunks.\n")

print(f"Embedding and upserting in batches of {BATCH_SIZE}...")

iterator = range(0, len(chunks), BATCH_SIZE)
if HAVE_TQDM:
    iterator = tqdm(iterator, desc="Embedding+Upserting", total=(len(chunks) // BATCH_SIZE) + 1)

total_upserted = 0

for start in iterator:
    batch = chunks[start:start + BATCH_SIZE]
    texts = [c["text"] for c in batch]

    embeddings = model.encode(texts, show_progress_bar=False)

    points = []
    for chunk, vector in zip(batch, embeddings):
        points.append(PointStruct(
            id=str(uuid.uuid4()),
            vector=vector.tolist(),
            payload={
                "repo": chunk.get("repo"),
                "path": chunk.get("path"),
                "class_name": chunk.get("class_name"),
                "method_name": chunk.get("method_name"),
                "chunk_type": chunk.get("chunk_type"),
                "text": chunk.get("text"),
            }
        ))

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    total_upserted += len(points)

    torch.cuda.empty_cache()  # prevent memory fragmentation from building up over the run

print(f"\n{'=' * 60}")
print("EMBEDDING + UPSERT COMPLETE")
print(f"{'=' * 60}")
print(f"Total chunks embedded and stored: {total_upserted:,}")
print(f"Collection: {COLLECTION_NAME}")
print(f"View it at: http://localhost:6333/dashboard")
print(f"{'=' * 60}")
