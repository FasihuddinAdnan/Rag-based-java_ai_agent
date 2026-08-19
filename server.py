#!/usr/bin/env python3
"""
server.py

Local web backend for the Java AI Engine chat UI. Wraps the same 5-stage
pipeline from java_ai_engine.py (prompt enhance, RAG retrieval, generate +
javac self-heal, polish) behind a small Flask API, and serves the chat
frontend.

IMPORTANT: this file must sit in the SAME folder as java_ai_engine.py,
chunk_java.py -- it imports functions directly from java_ai_engine.py
rather than duplicating the pipeline logic.

Usage:
    python3 server.py
    Then open http://localhost:5000 in your browser.
"""

import sys
import os
import torch
from flask import Flask, request, jsonify, send_from_directory
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# Reuse the exact pipeline you already built and verified -- no duplication
try:
    from java_ai_engine import (
        enhance_prompt,
        retrieve_rag_context,
        generate_and_heal,
        enhance_code,
        compile_check,
        EMBED_MODEL_NAME,
    )
except ImportError as e:
    print(f"ERROR: could not import from java_ai_engine.py: {e}")
    print("Make sure server.py is in the same folder as java_ai_engine.py")
    sys.exit(1)

import database as db

app = Flask(__name__, static_folder="static", static_url_path="")

db.init_db()

print("Loading BGE-M3 embedding model on CUDA...")
embed_model = SentenceTransformer(
    EMBED_MODEL_NAME,
    device="cuda",
    model_kwargs={"torch_dtype": torch.float16},
)
embed_model.max_seq_length = 1024

print("Connecting to Qdrant...")
qdrant_client = QdrantClient(host="localhost", port=6333)
print("Ready. Starting server...\n")


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/chats", methods=["GET"])
def get_chats():
    return jsonify(db.list_chats())


@app.route("/api/chats", methods=["POST"])
def create_chat():
    chat_id = db.create_chat()
    return jsonify({"id": chat_id, "title": "New Chat"})


@app.route("/api/chat/<int:chat_id>", methods=["GET"])
def get_chat(chat_id):
    return jsonify(db.get_chat_history(chat_id))


@app.route("/api/chat/<int:chat_id>", methods=["DELETE"])
def remove_chat(chat_id):
    db.delete_chat(chat_id)
    return jsonify({"status": "deleted"})


@app.route("/api/chat/<int:chat_id>", methods=["POST"])
def chat(chat_id):
    data = request.get_json(force=True)
    query = data.get("query", "").strip()
    temperature = float(data.get("temperature", 0.0))
    top_k = int(data.get("top_k", 3))
    skip_polish = bool(data.get("skip_polish", False))

    if not query:
        return jsonify({"error": "Empty query"}), 400

    history = db.get_chat_history(chat_id)

    # First message in a chat -- auto-title it from the query, ChatGPT-style
    if not history:
        title = query[:50] + ("..." if len(query) > 50 else "")
        db.rename_chat(chat_id, title)

    try:
        enhanced_prompt = enhance_prompt(query, temperature=temperature)
        rag_context = retrieve_rag_context(embed_model, qdrant_client, query, top_k=top_k)
        working_code, initial_passed = generate_and_heal(enhanced_prompt, rag_context, history, temperature=temperature)

        final_code = working_code
        compiled = None
        if not skip_polish:
            final_code = enhance_code(working_code, temperature=temperature)
            passed, _ = compile_check(final_code)
            if not passed:
                final_code = working_code
                compiled = initial_passed
            else:
                compiled = True
        else:
            compiled = initial_passed

        db.save_message(chat_id, "user", query)
        db.save_message(chat_id, "assistant", final_code)

        return jsonify({
            "code": final_code,
            "compiled": compiled,
            "rag_chunks_retrieved": rag_context.count("--- Snippet"),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
