# Lab 02: Obsidian knowledge base, Chroma index, agent tools

Лабораторна робота 2 з дисципліни «Штучний інтелект у програмній інженерії».
Автор: Юзков Олександр, ПЗПІ-23-4.

- `kb-agent/`: власний агент з ЛР 1, підключений до бази знань Obsidian через індекс Chroma
- `adk-agent/`: ADK-агент з тими самими інструментами бази знань
- `KB-PASSPORT.md`: паспорт бази знань
- звіт: `ЛБ2_ШІуПІ_Юзков.pdf`

Сховище Obsidian лежить на диску Windows (`C:\Users\<user>\Documents\kb-vault`) і в репозиторій не входить, його архів додано до звіту.

## Запуск kb-agent

```bash
cd kb-agent
cp .env.example .env              # задати OBSIDIAN_VAULT і GEMINI_API_KEY
uv sync
uv run python -m kb.indexer       # інкрементна індексація
uv run python -m kb.search "запит"
uv run python -m eval.eval_retrieval
uv run python main.py "питання"   # --mode rag | oneshot, --allow-write
uv run python -m eval.citations traces/trace_....json
uv run python experiment.py
uv run pytest -q
./browse.sh                       # перегляд колекції в chroma browse
```

## Запуск adk-agent

```bash
cd adk-agent
cp .env.example .env
uv sync
uv run python run_kb.py "питання"
agents-cli playground
```

Для інструментів Obsidian через MCP потрібен запущений Obsidian з плагіном Local REST API with MCP
(увімкнений HTTP-сервер на порту 27123) і рядок `OBSIDIAN_API_KEY=...` у `.env`. У WSL 2 треба
увімкнути `networkingMode=mirrored` у `%USERPROFILE%\.wslconfig`, інакше 127.0.0.1 Windows недоступна.

```bash
uv run python list_mcp_tools.py                       # інструменти MCP-сервера
uv run python compare_search.py "запит 1" "запит 2"   # семантичний і повнотекстовий пошук
```
