#!/usr/bin/env python3
"""
rag_ask.py

The FULL RAG pipeline: retrieves relevant code chunks from Qdrant, builds
a prompt that includes them as context, and sends that to your model to
get an actual generated answer -- grounded in your real code instead of
just whatever the model remembers from training.

Usage:
    python3 rag_ask.py "how does the cache eviction work in this codebase"
"""

import sys
import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from unsloth import FastLanguageModel

COLLECTION_NAME = "java_code_chunks"
EMBED_MODEL_NAME = "BAAI/bge-m3"
GENERATION_MODEL_PATH = "qwen_java_finetuned"
TOP_K = 5
MAX_SEQ_LENGTH = 4096


def retrieve_context(query, embed_model, qdrant_client):
    query_vector = embed_model.encode(query).tolist()
    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=TOP_K,
    ).points
    return results


def build_prompt(query, retrieved_chunks):
    context_blocks = []
    for hit in retrieved_chunks:
        p = hit.payload
        label = f"{p.get('class_name')}.{p.get('method_name')}" if p.get('method_name') else p.get('class_name')
        context_blocks.append(f"// From: {p.get('path')} ({label})\n{p.get('text')}")

    context_text = "\n\n".join(context_blocks)

    prompt = f"""You are a Java coding assistant. Use the following code context from the project to answer the question. If the context doesn't fully answer it, say so honestly rather than guessing.

--- RETRIEVED CONTEXT ---
{context_text}
--- END CONTEXT ---

Question: {query}

Answer:"""
    return prompt


def main():
    if len(sys.argv) < 2:
        print('Usage: python3 rag_ask.py "your question here"')
        sys.exit(1)

    query = sys.argv[1]

    print(f"Loading embedding model: {EMBED_MODEL_NAME}...")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME, model_kwargs={"torch_dtype": torch.float16})

    print("Connecting to Qdrant...")
    qdrant_client = QdrantClient(host="localhost", port=6333)

    print(f"\nRetrieving relevant code for: \"{query}\"")
    retrieved = retrieve_context(query, embed_model, qdrant_client)
    print(f"Retrieved {len(retrieved)} chunks.\n")

    prompt = build_prompt(query, retrieved)

    print(f"Loading generation model: {GENERATION_MODEL_PATH}...")
    gen_model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=GENERATION_MODEL_PATH,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(gen_model)

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    print("Generating answer (grounded in retrieved context)...\n")
    outputs = gen_model.generate(
        **inputs,
        max_new_tokens=400,
        temperature=0.3,   # lower than default -- we want grounded, not creative, for RAG answers
        do_sample=True,
    )

    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Only show what the model generated after our prompt, not the prompt echoed back
    answer = full_output[len(prompt):] if full_output.startswith(prompt) else full_output

    print("=" * 70)
    print("ANSWER (grounded in retrieved code)")
    print("=" * 70)
    print(answer.strip())
    print("=" * 70)


if __name__ == "__main__":
    main()
