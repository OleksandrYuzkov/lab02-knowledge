from kb.indexer import index_vault
from kb.tools import KnowledgeTools


def test_search_returns_fragments_with_sources(tools):
    result = tools.search_knowledge("косинусна подібність векторів")
    assert result.startswith("<fragment")
    assert 'source="[[Семантичний пошук#Косинусна подібність]]"' in result


def test_threshold_gives_not_found(tools):
    strict = KnowledgeTools(tools.store, tools.vault, max_distance=0.01)
    assert strict.search_knowledge("рецепт борщу").startswith("NOT_FOUND")


def test_read_note_and_errors(tools):
    note = tools.read_note("Qdrant")
    assert note.startswith('<note source="[[Qdrant]]" path="Пошук/Qdrant.md"')
    assert "[[" not in note.split("\n", 1)[1]
    assert tools.read_note("Неіснуюча").startswith("NOT_FOUND")
    assert tools.read_note("../../.ssh/id_rsa").startswith("ERROR")


def test_write_note_only_in_inbox(tools):
    assert tools.write_note("Ідея", "Текст ідеї.") == "CREATED: Inbox/Ідея.md"
    assert (tools.vault / "Inbox" / "Ідея.md").read_text(encoding="utf-8").count("tags: [inbox]") == 1
    assert tools.write_note("Ідея", "Інший текст").startswith("ERROR")
    assert tools.write_note("../Пошук/Qdrant", "x").startswith("ERROR")
    assert tools.write_note("../../evil", "x").startswith("ERROR")
    assert not (tools.vault.parent / "evil.md").exists()


def test_inbox_is_not_indexed(tools):
    tools.write_note("Чернетка", "Непровірений текст агента.")
    report = index_vault(tools.vault, tools.store)
    assert (report.added, report.unchanged) == (0, 5)
    assert "Inbox/Чернетка.md" not in tools.store.indexed_hashes()
