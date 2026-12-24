import pytest

from kb.chunker import chunk_note, split_sections
from kb.vault import iter_notes, parse_note, resolve_note_path, strip_wikilinks


def test_properties_tags_and_links(vault):
    note = parse_note(vault, vault / "Пошук" / "Qdrant.md")
    assert note.path == "Пошук/Qdrant.md"
    assert note.tags == ["search", "qdrant", "vector-db"]
    assert note.aliases == ["Векторна база"]
    assert note.links == ["Семантичний пошук"]
    assert note.properties["source"] == "qdrant.tech/documentation"


def test_service_folders_are_skipped(vault):
    paths = [n.path for n in iter_notes(vault)]
    assert len(paths) == 5
    assert not any(p.startswith(("_templates", ".obsidian")) for p in paths)


def test_strip_wikilinks():
    assert strip_wikilinks("у [[Qdrant|векторній базі]] і [[MRR#Формула]]") == "у векторній базі і MRR"


def test_resolve_note_path(vault):
    assert resolve_note_path(vault, "MRR").name == "MRR.md"
    assert resolve_note_path(vault, "[[Пошук/Qdrant]]").name == "Qdrant.md"
    with pytest.raises(ValueError):
        resolve_note_path(vault, "../../etc/passwd")
    with pytest.raises(FileNotFoundError):
        resolve_note_path(vault, "Неіснуюча")
    with pytest.raises(FileNotFoundError):
        resolve_note_path(vault, "Нотатка")


def test_split_by_headings_ignores_code(vault):
    note = parse_note(vault, vault / "Пошук" / "Семантичний пошук.md")
    headings = [h for h, _ in split_sections(note.body)]
    assert headings == ["Семантичний пошук", "Семантичний пошук > Косинусна подібність",
                        "Семантичний пошук > Код"]


def test_chunk_ids_context_and_size(vault):
    note = parse_note(vault, vault / "Пошук" / "Qdrant.md")
    chunks = chunk_note(note, max_chars=1200)
    assert [c.id for c in chunks] == [f"Пошук/Qdrant.md::{i}" for i in range(3)]
    assert chunks[1].embed_text.startswith("Нотатка: Qdrant\nРозділ: Qdrant > Колекції")
    assert "[[" not in chunks[1].embed_text and "[[" in chunks[1].text
    long_note = parse_note(vault, vault / "Метрики" / "MRR.md")
    long_note.body = "# MRR\n\n" + "слово " * 400
    assert all(len(c.text) <= 300 for c in chunk_note(long_note, max_chars=300))
