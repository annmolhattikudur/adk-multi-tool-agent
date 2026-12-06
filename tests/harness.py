"""Shared helpers for the offline tests. Nothing here calls Google Cloud."""

import asyncio
import importlib

import pytest
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from tests.fake_llm import call, install

APP = "multi_tool_agent"


def has_module(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except ModuleNotFoundError:
        return False


def agent_module():
    return importlib.import_module("multi_tool_agent.agent")


def find_agent(agent, name):
    """Find an agent by name anywhere in the tree."""
    if agent.name == name:
        return agent
    for sub in getattr(agent, "sub_agents", []) or []:
        found = find_agent(sub, name)
        if found:
            return found
    return None


def is_multi_agent() -> bool:
    return agent_module().root_agent.name != "weather_time_agent"


def route_to_specialist() -> list:
    """The coordinator's transfer, from step 4 on. Empty in steps 2-3 (one agent)."""
    if is_multi_agent():
        return [[call("transfer_to_agent", agent_name="weather_time_agent")]]
    return []


def user_msg(value: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=value)])


def tool_responses(events) -> dict:
    return {
        part.function_response.name: part.function_response.response
        for e in events if e.content
        for part in e.content.parts or [] if part.function_response
    }


class Harness:
    """The real agent tree, wired to a scripted fake model and in-memory sessions."""

    def __init__(self):
        module = agent_module()
        self.fake = install(module.root_agent)
        self.service = InMemorySessionService()
        if hasattr(module, "app"):          # step 5+: App with plugins
            self.runner = Runner(app=module.app, session_service=self.service)
        else:                               # steps 2-4: plain root agent
            self.runner = Runner(agent=module.root_agent, app_name=APP,
                                 session_service=self.service)

    def run(self, coro):
        return asyncio.run(coro)

    async def new_session(self, user_id="u1"):
        return await self.service.create_session(app_name=APP, user_id=user_id)

    async def turn(self, user_id, session_id, message):
        events = []
        async for event in self.runner.run_async(
            user_id=user_id, session_id=session_id, new_message=user_msg(message)
        ):
            events.append(event)
        return events

    async def state(self, user_id, session_id):
        s = await self.service.get_session(app_name=APP, user_id=user_id, session_id=session_id)
        return s


@pytest.fixture
def h():
    return Harness()
