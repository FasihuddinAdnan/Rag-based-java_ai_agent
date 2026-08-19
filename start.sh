#!/bin/bash
set -e

echo "========================================"
echo " Starting Java AI Engine Infrastructure "
echo "========================================"

# Activate the virtual environment -- needed if this script runs from a
# fresh terminal that hasn't already activated it
echo "[1/4] Activating virtual environment..."
source ~/myenv/bin/activate

# 1. Start Qdrant -- idempotent: reuse the existing container if it's
# already there, only create a new one the first time. Avoids the
# "port already allocated" crash from running `docker run` repeatedly.
echo "[2/4] Booting Qdrant Vector Database..."
if sudo docker ps -a --format '{{.Names}}' | grep -q '^qdrant-db$'; then
    sudo docker start qdrant-db
else
    sudo docker run -d --name qdrant-db -p 6333:6333 -p 6334:6334 \
        -v "$(pwd)/qdrant_storage:/qdrant/storage:z" qdrant/qdrant
fi

# 2. Wait for Qdrant to actually be ready, instead of guessing with a fixed sleep
echo "[3/4] Waiting for Qdrant to respond..."
for i in {1..15}; do
    if curl -s http://localhost:6333/collections > /dev/null 2>&1; then
        echo "      Qdrant is up."
        break
    fi
    sleep 1
done

# 3. Start the Flask server (foreground -- Ctrl+C stops this, Qdrant keeps running)
echo "[4/4] Igniting Flask Server and AI Engine..."
python3 server.py
