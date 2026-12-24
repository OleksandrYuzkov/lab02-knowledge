import chromadb
import pytest

from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import EmbedderMismatch, KnowledgeStore


def test_index_then_search(vault, store):
    report = index_vault(vault, store)
    assert report.added == 5 and store.count() == report.chunks
    hits = store.search("Redis кешує відповіді FastAPI", k=3)
    assert hits[0].path == "Проєкт/Архітектура.md"


def test_incremental_reindex(vault, store):
    index_vault(vault, store)
    again = index_vault(vault, store)
    assert (again.unchanged, again.chunks, store.embedder.calls) == (5, 0, 5)
    note = vault / "Метрики" / "MRR.md"
    note.write_text(note.read_text(encoding="utf-8") + "\n## Приклад\n\nНовий розділ.\n",
                    encoding="utf-8")
    (vault / "Метрики" / "Recall@k.md").unlink()
    report = index_vault(vault, store)
    assert (report.updated, report.deleted, report.unchanged) == (1, 1, 3)
    assert "Метрики/Recall@k.md" not in store.indexed_hashes()
    assert store.count() == sum(1 for _ in store.col.get()["ids"])


def test_shorter_note_leaves_no_stale_chunks(vault, store):
    index_vault(vault, store)
    before = store.count()
    note = vault / "Пошук" / "Qdrant.md"
    note.write_text("---\ntags: [search]\n---\n# Qdrant\n\nКоротко.\n", encoding="utf-8")
    index_vault(vault, store)
    assert store.count() == before - 2


def test_tag_filter(vault, store):
    index_vault(vault, store)
    hits = store.search("пошук", k=5, tag="metrics")
    assert hits and all(h.path.startswith("Метрики/") for h in hits)


def test_embedder_mismatch_is_detected(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "db"))
    KnowledgeStore(HashEmbedder(dim=256), "kb_one", client=client)
    with pytest.raises(EmbedderMismatch):
        KnowledgeStore(HashEmbedder(dim=128), "kb_one", client=client)


def test_empty_collection_search(store):
    assert store.search("будь-що") == []
