#!/usr/bin/env python3
"""java_ai_engine.py

Local Java AI Engine:
1. Prompt Enhancer
2. Qdrant RAG Retrieval (BGE-M3)
3. Local Model Interfacing (Ollama)
4. javac Self-Healing / Auto-Correction Loop
5. Code Enhancer / Polish Pass
6. Local Folder Memory (.java_ai/chat_history.json)

Usage:
    python3 java_ai_engine.py "write a recursive array sort in java" --temperature 0
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import torch

try:
    import ollama
except ImportError:
    print("Please install ollama: pip install ollama")
    sys.exit(1)

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# ------------------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------------------
MODEL_NAME = "qwen-java"  # your fine-tuned model
COLLECTION_NAME = "java_code_chunks"
EMBED_MODEL_NAME = "BAAI/bge-m3"

MEMORY_DIR = Path.cwd() / ".java_ai"
HISTORY_FILE = MEMORY_DIR / "chat_history.json"


# ------------------------------------------------------------------------------
# HELPER FUNCTIONS
# ------------------------------------------------------------------------------
def load_history():
    if HISTORY_FILE.exists():
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    return []


def save_history(history):
    MEMORY_DIR.mkdir(exist_ok=True)
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


def extract_java_code(text):
    pattern = r"```(?:java)?\s*(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return matches[0].strip()
    return text.strip()


# ------------------------------------------------------------------------------
# STAGE 1: PROMPT ENHANCER
# ------------------------------------------------------------------------------
def enhance_prompt(user_query, temperature=0.2):
    print("\n[STAGE 1/5] Enhancing User Prompt...")
    enhancer_system = (
        "You are a Prompt Engineer. Expand short developer requests into"
        " precise, explicit Java requirements."
    )
    enhancer_prompt = f"Expand this user query into a structured Java implementation request: '{user_query}'"

    res = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": enhancer_system},
            {"role": "user", "content": enhancer_prompt},
        ],
        options={"temperature": temperature},
    )
    print("  -> Prompt enhanced successfully.")
    return res["message"]["content"]


# ------------------------------------------------------------------------------
# STAGE 2: RAG RETRIEVAL
# ------------------------------------------------------------------------------
def retrieve_rag_context(embed_model, qdrant_client, query_text, top_k=3):
    print("\n[STAGE 2/5] Retrieving Relevant Code from Qdrant...")
    query_vec = embed_model.encode(query_text, normalize_embeddings=True).tolist()

    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME, query=query_vec, limit=top_k
    )

    context_str = "RELEVANT PROJECT SNIPPETS FROM QDRANT:\n"
    for idx, hit in enumerate(results.points, start=1):
        p = hit.payload
        context_str += f"\n--- Snippet #{idx} (Class: {p.get('class_name')} | Repo: {p.get('repo')}) ---\n"
        context_str += f"```java\n{p.get('text')}\n```\n"

    print(f"  -> Retrieved {len(results.points)} code chunks.")
    return context_str


# ------------------------------------------------------------------------------
# STAGE 3 & 4: MODEL DRAFTING & javac SELF-HEALING LOOP
# ------------------------------------------------------------------------------
CLASS_NAME_RE = re.compile(r'public\s+(?:class|interface|enum)\s+(\w+)')


def compile_check(java_code):
    class_match = CLASS_NAME_RE.search(java_code)

    if class_match:
        # Name the file after the REAL class name -- Java requires this to
        # match exactly, and renaming the code instead (the old approach)
        # broke constructors whose names no longer matched the class.
        class_name = class_match.group(1)
        full_source = java_code
    else:
        # No public class found (a bare snippet) -- wrap it, no renaming needed
        class_name = "TempCheck"
        full_source = (
            "public class TempCheck {\n  public void tempMethod() {\n  "
            + java_code
            + "\n  }\n}"
        )

    temp_file = Path(f"/tmp/{class_name}.java")
    temp_file.write_text(full_source)

    result = subprocess.run(
        ["javac", "-Xlint:none", str(temp_file)], capture_output=True, text=True
    )

    return result.returncode == 0, result.stderr


def generate_and_heal(enhanced_prompt, rag_context, history, temperature=0.0, max_retries=2):
    print("\n[STAGE 3 & 4/5] Generating Code & Executing Self-Healing Loop...")

    system_prompt = (
        "You are JavaArchitect, an expert Java engineer. Write clean, compilable Java code.\n"
        "CRITICAL: Output ONLY valid Java code inside ```java ``` blocks. Do not print plain text explanations."
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history[-4:])

    # Fenced RAG context to prevent hallucination/confusion with the actual requirements
    messages.append({
        "role": "user",
        "content": f"<project_context>\n{rag_context}\n</project_context>\n\nREQUIREMENTS:\n{enhanced_prompt}",
    })

    res = ollama.chat(model=MODEL_NAME, messages=messages, options={"temperature": temperature})
    ai_code = extract_java_code(res["message"]["content"])
    previous_code = None

    for attempt in range(max_retries + 1):
        passed, error_msg = compile_check(ai_code)

        if passed:
            print(f"  -> PASSED javac compilation check (Attempt {attempt + 1})")
            return ai_code, True

        print(f"  -> Compiler error detected (Attempt {attempt + 1}/{max_retries + 1}). Auto-healing...")
        print(f"     Error was:\n{error_msg[:500]}\n")

        if previous_code is not None and ai_code.strip() == previous_code.strip():
            print("  -> Model returned identical code again -- it's stuck. Stopping early.")
            return ai_code, False

        previous_code = ai_code

        fix_prompt = (
            "The Java code failed compilation with this error:\n```\n"
            + str(error_msg[:500])
            + "\n```\nPlease fix syntax/imports and return ONLY corrected code."
        )

        messages.append({"role": "assistant", "content": f"```java\n{ai_code}\n```"})
        messages.append({"role": "user", "content": fix_prompt})

        res = ollama.chat(model=MODEL_NAME, messages=messages, options={"temperature": temperature})
        ai_code = extract_java_code(res["message"]["content"])

    print("  -> Max healing attempts reached. Returning best effort.")
    return ai_code, False


# ------------------------------------------------------------------------------
# STAGE 5: CODE ENHANCER / POLISH PASS
# ------------------------------------------------------------------------------
def enhance_code(working_code, temperature=0.2):
    print("\n[STAGE 5/5] Enhancing & Polishing Code (Javadocs, formatting)...")
    polish_prompt = f"""Review and polish this working Java code:
1. Add standard Javadoc comments to public methods.
2. Ensure proper indentation and clean formatting.
3. Keep the exact logical behavior unchanged.

```java
{working_code}
```

Return ONLY the polished code in a single java code block."""

    res = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": polish_prompt}],
        options={"temperature": temperature},
    )
    polished = extract_java_code(res["message"]["content"])
    print("  -> Polish pass complete.")
    return polished


# ------------------------------------------------------------------------------
# MAIN DRIVER
# ------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Local Java AI Engine")
    parser.add_argument("query", type=str, help="Your request, e.g. 'write a recursive array sort'")
    parser.add_argument("--temperature", type=float, default=0.0,
                         help="0 = deterministic, higher = more varied (default: 0)")
    parser.add_argument("--top-k", type=int, default=3, help="Number of RAG chunks to retrieve (default: 3)")
    parser.add_argument("--skip-polish", action="store_true", help="Skip Stage 5 polish pass")
    args = parser.parse_args()

    print("Initializing Local Java AI Engine...")
    print("  -> Loading BGE-M3 Embedding Model on CUDA...")
    embed_model = SentenceTransformer(
        EMBED_MODEL_NAME,
        device="cuda",
        model_kwargs={"torch_dtype": torch.float16},
    )
    embed_model.max_seq_length = 1024

    print("  -> Connecting to Qdrant Vector DB (localhost:6333)...")
    qdrant_client = QdrantClient(host="localhost", port=6333)
    print("Ready!\n")

    history = load_history()

    enhanced_prompt = enhance_prompt(args.query, temperature=args.temperature)
    rag_context = retrieve_rag_context(embed_model, qdrant_client, args.query, top_k=args.top_k)
    working_code, initial_passed = generate_and_heal(enhanced_prompt, rag_context, history, temperature=args.temperature)

    final_code = working_code
    if not args.skip_polish:
        final_code = enhance_code(working_code, temperature=args.temperature)
        passed, err = compile_check(final_code)
        if passed:
            print("  -> Post-polish compile check: PASSED")
        else:
            print("  -> WARNING: Post-polish compile check FAILED -- polish pass broke something:")
            print(f"     {err[:500]}")
            print("  -> Reverting to pre-polish version.")
            final_code = working_code

    print("\n" + "=" * 70)
    print("FINAL CODE")
    print("=" * 70)
    print(final_code)
    print("=" * 70)

    history.append({"role": "user", "content": args.query})
    history.append({"role": "assistant", "content": final_code})
    save_history(history)


if __name__ == "__main__":
    main()
