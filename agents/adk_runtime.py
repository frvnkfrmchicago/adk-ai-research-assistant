"""Run every agent through the Google ADK ``Runner``.

Two pieces live here:

* ``ClientLlm`` is a thin ADK ``BaseLlm``. ADK hands it the request that an
  ``LlmAgent`` built (system instruction, conversation, generation config) and it
  answers with the configured ``genai.Client``. Live runs use
  ``client.aio.models.generate_content`` so the call never blocks the event loop,
  which is what lets a ``ParallelAgent`` overlap its branches. A client without an
  ``aio`` interface (the fake client used in tests) is called in a worker thread,
  so the overlap is the same.
* ``run_adk`` runs any agent or composed workflow with ``Runner`` and an
  ``InMemorySessionService``, so ``SequentialAgent``, ``ParallelAgent`` and
  ``LoopAgent`` are scheduled by ADK itself.
"""

import asyncio
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Union

from google.adk.agents import BaseAgent, LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# ADK compares this name with the package folder that holds the agents. Using "agents"
# keeps the runner and the agent module in agreement.
APP_NAME = "agents"
USER_ID = "researcher"

# Gemini answers these when it is busy or rate limited. They clear on their own.
TRANSIENT_ERRORS = ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "overloaded", "high demand")


def stamp() -> str:
    """Wall-clock time with milliseconds, e.g. ``[14:03:22.481]``."""
    return datetime.now().strftime("[%H:%M:%S.%f")[:-3] + "]"


class ClientLlm(BaseLlm):
    """ADK model that answers LLM requests with a configured ``genai.Client``."""

    client: Any = None
    max_attempts: int = 6

    @classmethod
    def supported_models(cls) -> List[str]:
        return []

    async def _generate(self, llm_request: LlmRequest) -> Any:
        if self.client is None:
            raise RuntimeError(
                "ClientLlm has no genai.Client. Call bind_client(agent, client) before running."
            )
        kwargs = dict(
            model=self.model,
            contents=llm_request.contents,
            config=llm_request.config,
        )
        for attempt in range(1, self.max_attempts + 1):
            try:
                aio = getattr(self.client, "aio", None)
                if aio is not None:
                    # Non-blocking: yields to the event loop while the model works.
                    return await aio.models.generate_content(**kwargs)
                # Client without an async interface: keep the event loop free anyway.
                return await asyncio.to_thread(self.client.models.generate_content, **kwargs)
            except Exception as exc:  # noqa: BLE001 - retry only the transient ones
                transient = any(code in str(exc) for code in TRANSIENT_ERRORS)
                if not transient or attempt == self.max_attempts:
                    raise
                wait_seconds = min(60, 4 * 2 ** (attempt - 1))
                print(f"   Gemini is busy (attempt {attempt}/{self.max_attempts}). "
                      f"Retrying in {wait_seconds}s...")
                await asyncio.sleep(wait_seconds)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self._maybe_append_user_content(llm_request)
        response = await self._generate(llm_request)
        text = getattr(response, "text", None) or ""
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=text)]),
            usage_metadata=getattr(response, "usage_metadata", None),
        )


def as_llm(model: Union[str, BaseLlm]) -> BaseLlm:
    """Wrap a model name in a ``ClientLlm``. Model objects pass through unchanged."""
    if isinstance(model, BaseLlm):
        return model
    return ClientLlm(model=model)


def model_name(model: Union[str, BaseLlm]) -> str:
    return model if isinstance(model, str) else model.model


def bind_client(agent: BaseAgent, client: Any) -> BaseAgent:
    """Give every ``ClientLlm`` in an agent tree the client it should call."""
    if isinstance(agent, LlmAgent) and isinstance(agent.model, ClientLlm):
        agent.model.client = client
    for sub_agent in agent.sub_agents:
        bind_client(sub_agent, client)
    return agent


def timing_callbacks(timeline: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Callable]:
    """Agent callbacks that log ``[HH:MM:SS.mmm]`` start and finish times.

    The same events are appended to ``timeline`` so tests and the orchestrator can
    check that parallel branches really overlapped.
    """

    def before(callback_context):
        now = datetime.now()
        print(f"      {stamp()} → {callback_context.agent_name} started")
        if timeline is not None:
            timeline.append({"agent": callback_context.agent_name, "event": "start", "at": now})
        return None

    def after(callback_context):
        now = datetime.now()
        print(f"      {stamp()} ✓ {callback_context.agent_name} finished")
        if timeline is not None:
            timeline.append({"agent": callback_context.agent_name, "event": "end", "at": now})
        return None

    return {"before_agent_callback": before, "after_agent_callback": after}


def event_text(event) -> str:
    if not event.content or not event.content.parts:
        return ""
    return "".join(part.text or "" for part in event.content.parts if not getattr(part, "thought", False))


def parse_json(text: Any) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from model text, tolerating ```json fences."""
    if isinstance(text, dict):
        return text
    if not isinstance(text, str) or not text.strip():
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


@dataclass
class AdkRun:
    """What an ADK run produced."""

    events: List[Any] = field(default_factory=list)
    state: Dict[str, Any] = field(default_factory=dict)

    def final_text(self, author: str) -> str:
        """Text of the last final response written by ``author``."""
        for event in reversed(self.events):
            if event.author == author and event.is_final_response():
                text = event_text(event)
                if text:
                    return text
        return ""


async def run_adk(
    agent: BaseAgent,
    user_text: str,
    state: Optional[Dict[str, Any]] = None,
    on_event: Optional[Callable[[Any], None]] = None,
) -> AdkRun:
    """Run ``agent`` with ADK's ``Runner`` and an in-memory session.

    ``state`` seeds the session, so earlier stages can hand data to later ones.
    """
    session_service = InMemorySessionService()
    runner = Runner(app_name=APP_NAME, agent=agent, session_service=session_service)
    session = await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, state=dict(state or {})
    )
    message = types.Content(role="user", parts=[types.Part(text=user_text)])

    run = AdkRun()
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session.id, new_message=message
    ):
        run.events.append(event)
        if on_event:
            on_event(event)

    final_session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session.id
    )
    run.state = dict(final_session.state)
    return run


async def run_json_agent(
    agent: LlmAgent,
    client: Any,
    user_text: str,
    fallback: Dict[str, Any],
    state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run one ``LlmAgent`` through ADK and return its JSON answer as a dict."""
    bind_client(agent, client)
    run = await run_adk(agent, user_text, state=state)
    result = parse_json(run.final_text(agent.name))
    if result is None:
        result = dict(fallback)
        result["_metadata"] = {"agent": agent.name, "error": "json_parse_error"}
        return result
    result["_metadata"] = {
        "agent": agent.name,
        "model": model_name(agent.model),
        "execution": "adk_runner",
    }
    return result
