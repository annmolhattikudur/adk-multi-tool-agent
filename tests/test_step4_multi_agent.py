"""Step 4: coordinator + sub-agents (transfer), AgentTool, output_key."""

import pytest

from tests.fake_llm import call, text
from tests.harness import agent_module, tool_responses

pytestmark = pytest.mark.skipif(
    not hasattr(agent_module(), "greeter"), reason="step 4 not built yet (no greeter)"
)


def test_coordinator_transfers_to_greeter(h):
    async def scenario():
        s = await h.new_session()
        h.fake.queue([call("transfer_to_agent", agent_name="greeter")], [text("Hello!")])
        return await h.turn("u1", s.id, "hi there")

    events = h.run(scenario())
    assert events[-1].author == "greeter"


def test_follow_up_goes_straight_to_the_agent_that_answered_last(h):
    async def scenario():
        s = await h.new_session()
        h.fake.queue([call("transfer_to_agent", agent_name="weather_time_agent")],
                     [call("get_weather", city="Tokyo")], [text("Clear in Tokyo.")])
        await h.turn("u1", s.id, "Weather in Tokyo?")
        n = len(h.fake.requests)
        h.fake.queue([call("get_current_time", city="Tokyo")], [text("10:00 in Tokyo.")])
        await h.turn("u1", s.id, "And the time there?")
        return h.fake.requests[n]

    first_request_of_turn_2 = h.run(scenario())
    # Turn 2 skipped the coordinator: no extra LLM call to route again.
    assert 'Your internal name is "weather_time_agent"' in first_request_of_turn_2.config.system_instruction


def test_agent_tool_returns_to_caller_and_saves_output_key(h):
    async def scenario():
        s = await h.new_session("u3")
        h.fake.queue(
            [call("transfer_to_agent", agent_name="weather_time_agent")],
            [call("get_weather", city="London")],
            [call("packing_advisor", request="London: light rain, 14 degrees Celsius")],
            [text("- Umbrella\n- Light jacket")],           # packing_advisor's answer
            [text("Pack an umbrella and a light jacket.")],   # weather_time_agent's reply
        )
        events = await h.turn("u3", s.id, "What should I pack for London?")
        return events, await h.state("u3", s.id)

    events, session = h.run(scenario())
    assert "Umbrella" in str(tool_responses(events)["packing_advisor"])
    assert "Umbrella" in session.state["last_packing_advice"]
    assert events[-1].author == "weather_time_agent"   # control came back to the caller
