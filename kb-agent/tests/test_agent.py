"""Цикл агента з базою знань без звернень до LLM: рішення задає сценарій."""

import pytest

from agent.errors import DecisionError
from agent.loop import run_agent
from agent.reasoning import parse_decision
from agent.validator import validate_decision
from eval.citations import check_citations


def scripted(decisions):
    queue = iter(decisions)
    return lambda goal, observations, step, max_steps: next(queue)


def test_search_read_finish(tools):
    decide = scripted([
        {"action": "search_knowledge", "arguments": {"query": "компоненти FastAPI Redis"}},
        {"action": "read_note", "arguments": {"path": "Проєкт/Архітектура.md"}},
        {"action": "finish", "arguments": {"answer": "FastAPI і Redis [[Архітектура]]"}},
    ])
    state = run_agent("Які компоненти?", tools, decide=decide, verbose=False)
    assert state.stop_reason == "finish" and state.llm_calls == 3
    assert state.observations[0].startswith("<fragment")
    assert state.observations[1].startswith("<note")


@pytest.mark.parametrize("decision, message", [
    ({"action": "delete_note", "arguments": {"path": "x"}}, "unknown action"),
    ({"action": "read_note", "arguments": {}}, "missing arguments"),
    ({"action": "read_note", "arguments": {"path": "x", "mode": "w"}}, "unexpected arguments"),
    ({"action": "search_knowledge", "arguments": {"query": 42}}, "non-empty string"),
    ({"action": "finish", "arguments": "done"}, "JSON object"),
])
def test_validator_rejects(decision, message):
    with pytest.raises(DecisionError, match=message):
        validate_decision(decision)


def test_validator_accepts_optional_tag():
    validate_decision({"action": "search_knowledge", "arguments": {"query": "q", "tag": None}})
    validate_decision({"action": "search_knowledge", "arguments": {"query": "q", "tag": "metrics"}})


def test_parse_decision_rejects_broken_json():
    with pytest.raises(DecisionError):
        parse_decision('{"action": "finish"')
    with pytest.raises(DecisionError):
        parse_decision("[1, 2]")


def test_rejected_action_becomes_observation(tools):
    decide = scripted([
        {"action": "delete_note", "arguments": {"path": "Пошук/Qdrant.md"}},
        {"action": "finish", "arguments": {"answer": "ok"}},
    ])
    state = run_agent("Тест", tools, decide=decide, verbose=False)
    assert state.observations[0].startswith("ERROR: unknown action")
    assert (tools.vault / "Пошук" / "Qdrant.md").exists()


def test_max_steps(tools):
    def endless(*args):
        return {"action": "search_knowledge", "arguments": {"query": "Qdrant"}}

    state = run_agent("Цикл", tools, decide=endless, max_steps=3, verbose=False)
    assert state.stop_reason == "max_steps" and state.step == 3


def test_repeated_search_is_not_executed(tools):
    search = {"action": "search_knowledge", "arguments": {"query": "Qdrant колекції"}}
    again = {"action": "search_knowledge", "arguments": {"query": "  qdrant   Колекції "}}
    done = {"action": "finish", "arguments": {"answer": "ok"}}
    state = run_agent("Повтор", tools, decide=scripted([search, again, done]), verbose=False)
    assert state.observations[1].startswith("REPEATED")
    assert state.actions == 1 and tools.store.embedder.calls == 5 + 1


def test_write_note_requires_confirmation(tools):
    write = {"action": "write_note", "arguments": {"title": "Нова", "text": "Текст"}}
    done = {"action": "finish", "arguments": {"answer": "ok"}}
    denied = run_agent("Збережи", tools, decide=scripted([write, done]), verbose=False)
    assert denied.observations[0].startswith("DENIED")
    assert not (tools.vault / "Inbox" / "Нова.md").exists()
    allowed = run_agent("Збережи", tools, decide=scripted([write, done]),
                        confirm=lambda title, text: True, verbose=False)
    assert allowed.observations[0] == "CREATED: Inbox/Нова.md"


def test_citations_checker():
    observations = ['<fragment source="[[Qdrant#Колекції]]" path="Пошук/Qdrant.md">x</fragment>']
    good = check_citations("Факт [[Qdrant#Колекції]] і [[Qdrant]].", observations)
    assert good == {"cited": 2, "valid": 2, "invalid": [], "grounded": True}
    bad = check_citations("Факт [[MRR#Формула]].", observations)
    assert bad["invalid"] == ["MRR#Формула"] and not bad["grounded"]
    assert not check_citations("Без посилань.", observations)["grounded"]
