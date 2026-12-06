"""Step 3: ToolContext, session state, user: state and multi-turn context."""

import pytest

from tests.fake_llm import call, text
from tests.harness import has_module, route_to_specialist, tool_responses

pytestmark = pytest.mark.skipif(
    not has_module("multi_tool_agent.tools"), reason="step 3 not built yet (no tools.py)"
)


def test_tool_writes_session_state(h):
    async def scenario():
        s = await h.new_session()
        h.fake.queue(*route_to_specialist(),
                     [call("get_weather", city="Tokyo")],
                     [text("Clear skies in Tokyo, 22 degrees Celsius.")])
        events = await h.turn("u1", s.id, "What's the weather in Tokyo?")
        return events, await h.state("u1", s.id)

    events, session = h.run(scenario())
    assert "22 degrees Celsius" in tool_responses(events)["get_weather"]["report"]
    assert session.state["last_city"] == "Tokyo"


def test_follow_up_question_uses_state_and_history(h):
    async def scenario():
        s = await h.new_session()
        h.fake.queue(*route_to_specialist(),
                     [call("get_weather", city="Tokyo")], [text("Clear in Tokyo.")])
        await h.turn("u1", s.id, "Weather in Tokyo?")
        n = len(h.fake.requests)
        h.fake.queue([call("get_current_time", city="Tokyo")], [text("It is 10:00 in Tokyo.")])
        events = await h.turn("u1", s.id, "And what time is it there?")
        return h.fake.requests[n], events

    request, events = h.run(scenario())
    # {last_city?} in the instruction was filled in from session state
    assert "use the last city: 'Tokyo'" in request.config.system_instruction
    # the model also receives the earlier turn (conversation history)
    history = " ".join(p.text or "" for c in request.contents for p in c.parts or [])
    assert "Weather in Tokyo?" in history
    assert "get_current_time" in tool_responses(events)


def test_user_prefixed_state_survives_into_a_new_session(h):
    async def scenario():
        s1 = await h.new_session("u2")
        h.fake.queue(*route_to_specialist(),
                     [call("set_temperature_unit", unit="fahrenheit")], [text("Done.")])
        await h.turn("u2", s1.id, "Use Fahrenheit please")
        s2 = await h.new_session("u2")          # a brand-new conversation
        h.fake.queue(*route_to_specialist(),
                     [call("get_weather", city="London")], [text("57 F in London.")])
        return await h.turn("u2", s2.id, "Weather in London?")

    events = h.run(scenario())
    assert "57 degrees Fahrenheit" in tool_responses(events)["get_weather"]["report"]


def test_unknown_city_returns_error_status_not_exception(h):
    async def scenario():
        s = await h.new_session()
        h.fake.queue(*route_to_specialist(),
                     [call("get_weather", city="Atlantis")], [text("Sorry.")])
        return await h.turn("u1", s.id, "Weather in Atlantis?")

    result = tool_responses(h.run(scenario()))["get_weather"]
    assert result["status"] == "error" and "Supported" in result["error_message"]
