#!/usr/bin/env python3
"""
index_project.py

Points RAG at a REAL project folder on disk (not the JSONL dataset) --
walks it recursively, chunks every .java file by class/method, embeds
with BGE-M3, and stores it in its own Qdrant collection named after the
project folder, so it doesn't get mixed in with the general 1,000-repo
knowledge base.

Usage:
    python3 index_project.py /path/to/your/project
"""

import sys
import os
import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import uuid

from chunk_java import chunk_file, PACKAGE_RE  # reuse the already-verified chunking logic

try:
    from tqdm import tqdm
    HAVE_TQDM = True
except ImportError:
    HAVE_TQDM = False

EMBED_MODEL_NAME = "BAAI/bge-m3"
BATCH_SIZE = 8
MAX_SEQ_LENGTH = 2048
VECTOR_SIZE = 1024


def find_java_files(root_folder):
    java_files = []
    for dirpath, dirnames, filenames in os.walk(root_folder):
        # skip common noise directories
        dirnames[:] = [d for d in dirnames if d not in
                       {".git", "target", "build", "out", ".idea", ".gradle", "node_modules"}]
        for fname in filenames:
            if fname.endswith(".java"):
                java_files.append(os.path.join(dirpath, fname))
    return java_files


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 index_project.py /path/to/your/project")
        sys.exit(1)

    project_path = os.path.abspath(sys.argv[1])
    if not os.path.isdir(project_path):
        print(f"ERROR: {project_path} is not a folder.")
        sys.exit(1)

    project_name = os.path.basename(project_path.rstrip("/"))
    collection_name = f"project_{project_name}"

    print(f"Indexing project: {project_path}")
    print(f"Target Qdrant collection: {collection_name}\n")

    print("Scanning for .java files...")
    java_files = find_java_files(project_path)
    print(f"Found {len(java_files)} Java files.\n")

    if not java_files:
        print("No .java files found. Nothing to index.")
        sys.exit(0)

    print(f"Loading embedding model: {EMBED_MODEL_NAME}...")
    model = SentenceTransformer(EMBED_MODEL_NAME, model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = MAX_SEQ_LENGTH
    print(f"Model loaded. Using device: {model.device}\n")

    client = QdrantClient(host="localhost", port=6333)
    existing = [c.name for c in client.get_collections().collections]
    if collection_name not in existing:
        print(f"Creating collection '{collection_name}'...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

    # Chunk every file first
    print("Chunking files...")
    all_chunks = []
    iterator = tqdm(java_files, desc="Chunking") if HAVE_TQDM else java_files
    for filepath in iterator:
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except (OSError, IOError) as e:
            print(f"  !! Could not read {filepath}: {e}")
            continue

        rel_path = os.path.relpath(filepath, project_path)
        chunks = chunk_file(text, repo=project_name, path=rel_path)
        all_chunks.extend(chunks)

    print(f"\nProduced {len(all_chunks)} chunks from {len(java_files)} files.\n")

    print(f"Embedding and upserting in batches of {BATCH_SIZE}...")
    iterator = range(0, len(all_chunks), BATCH_SIZE)
    if HAVE_TQDM:
        iterator = tqdm(iterator, desc="Embedding+Upserting", total=(len(all_chunks) // BATCH_SIZE) + 1)

    total_upserted = 0
    for start in iterator:
        batch = all_chunks[start:start + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        embeddings = model.encode(texts, show_progress_bar=False)

        points = []
        for chunk, vector in zip(batch, embeddings):
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector=vector.tolist(),
                payload=chunk,
            ))
        client.upsert(collection_name=collection_name, points=points)
        total_upserted += len(points)
        torch.cuda.empty_cache()

    print(f"\n{'=' * 60}")
    print("PROJECT INDEXING COMPLETE")
    print(f"{'=' * 60}")
    print(f"Files indexed:     {len(java_files)}")
    print(f"Chunks stored:     {total_upserted}")
    print(f"Collection:        {collection_name}")
    print(f"View it at:        http://localhost:6333/dashboard")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
