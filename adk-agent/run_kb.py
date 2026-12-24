"""Запуск ADK-агента з базою знань без Playground: uv run python run_kb.py "питання" ..."""

import sys
import time

from google.adk.runners import InMemoryRunner
from google.genai import types

from app.agent import root_agent


def ask(runner: InMemoryRunner, question: str) -> None:
    session = runner.session_service.create_session_sync(
        app_name=runner.app_name, user_id="student"
    )
    message = types.Content(role="user", parts=[types.Part.from_text(text=question)])
    started = time.perf_counter()
    llm_calls, answer = 0, ""
    print(f"\nQUESTION: {question}")
    for event in runner.run(
        user_id="student", session_id=session.id, new_message=message
    ):
        if event.author != root_agent.name or event.get_function_responses():
            continue
        llm_calls += 1
        for call in event.get_function_calls():
            print(f"  TOOL CALL: {call.name} {dict(call.args or {})}")
        if event.is_final_response() and event.content and event.content.parts:
            answer = "".join(p.text or "" for p in event.content.parts)
    print(f"ANSWER: {answer.strip()}")
    print(f"[adk] LLM calls: {llm_calls}, time: {time.perf_counter() - started:.2f} s")


def main() -> None:
    runner = InMemoryRunner(agent=root_agent, app_name="app")
    for question in sys.argv[1:]:
        ask(runner, question)


if __name__ == "__main__":
    main()
