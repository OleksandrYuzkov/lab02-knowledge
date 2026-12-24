"""Експеримент: запити типів A-E у режимах oneshot, rag і agent.

Запуск: uv run python experiment.py
"""

import argparse
import json
import time
from pathlib import Path

from agent.loop import run_agent
from agent.reasoning import MODEL
from baseline import build_rag_prompt, one_shot_answer, rag_answer
from eval.citations import check_citations
from kb.tools import build_tools

QUERIES = {
    "A": "Яка довжина вікна і який крок при нарізанні транскрипту відео?",
    "B": "Як пов'язані модель ембеддингів, Qdrant і семантичний пошук у проєкті?",
    "C": "Перелічи всі сигнали активності для рекомендацій і поясни, навіщо потрібен текстовий профіль.",
    "D": "Яку модель розпізнавання мовлення використовує проєкт для отримання транскриптів?",
    "E": "Яка мовна модель запускається локально в нашому ML-сервісі і через який засіб?",
}


def run_case(kind: str, query: str, mode: str, tools) -> dict:
    tools.store.embedder.calls = 0
    started = time.perf_counter()
    if mode == "oneshot":
        answer, llm, citations = one_shot_answer(query), 1, None
    elif mode == "rag":
        prompt = build_rag_prompt(query, tools)
        tools.store.embedder.calls = 0
        answer, llm = rag_answer(query, tools), 1
        citations = check_citations(answer, [prompt])
    else:
        state = run_agent(query, tools, verbose=False)
        answer, llm = state.final_answer, state.llm_calls
        citations = check_citations(answer, state.observations)
        trace = [{"action": r["action"], "arguments": r["arguments"]} for r in state.trace]
    row = {"type": kind, "mode": mode, "query": query, "answer": answer,
           "llm_calls": llm, "embedding_calls": tools.store.embedder.calls,
           "seconds": round(time.perf_counter() - started, 2), "citations": citations}
    if mode == "agent":
        row["trace"] = trace
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--types", default="ABCDE")
    parser.add_argument("--modes", default="oneshot,rag,agent")
    parser.add_argument("--out", default="experiment/results.json")
    args = parser.parse_args()
    out = Path(args.out)
    tools = build_tools()
    rows = []
    for kind, query in QUERIES.items():
        if kind not in args.types:
            continue
        for mode in args.modes.split(","):
            row = run_case(kind, query, mode, tools)
            rows.append(row)
            cit = row["citations"]
            valid = f"{cit['valid']}/{cit['cited']}" if cit else "-"
            print(f"{kind} {mode:<8} llm={row['llm_calls']} emb={row['embedding_calls']} "
                  f"t={row['seconds']:>5}s cit={valid}")
            time.sleep(4)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": MODEL, "rows": rows}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
