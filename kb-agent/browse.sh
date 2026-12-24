#!/usr/bin/env bash
# Перегляд колекції в chroma browse.
# chroma browse з chromadb 1.5 читає записи через /search, якого немає в локальному
# сервері (501 Not Implemented), а браузер 1.3.0 не розбирає теги-списки.
# Тому робимо копію колекції з тегами-рядком, піднімаємо на ній сервер
# і відкриваємо браузер 1.3.0. Робочий індекс chroma_data не змінюється.
set -e
COLLECTION=${1:-obsidian_kb}
VIEW=/tmp/chroma_view
PORT=8001

rm -rf "$VIEW"
uv run python - "$COLLECTION" "$VIEW" <<'PY'
import sys

import chromadb

name, view = sys.argv[1], sys.argv[2]
src = chromadb.PersistentClient(path="./chroma_data").get_collection(name)
data = src.get(include=["documents", "metadatas", "embeddings"])
metas = [{k: ", ".join(v) if isinstance(v, list) else v for k, v in m.items()}
         for m in data["metadatas"]]
dst = chromadb.PersistentClient(path=view).get_or_create_collection(
    name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}},
    metadata=src.metadata)
dst.add(ids=data["ids"], embeddings=data["embeddings"], documents=data["documents"],
        metadatas=metas)
print(f"copy of '{name}': {dst.count()} records")
PY

uv run chroma run --path "$VIEW" --port $PORT > /tmp/chroma_view.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
until curl -s "localhost:$PORT/api/v2/heartbeat" > /dev/null; do sleep 0.5; done

uvx --from chromadb==1.3.0 chroma browse "$COLLECTION" --host "http://localhost:$PORT"
