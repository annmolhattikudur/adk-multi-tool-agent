"""Step 5: before_tool_callback policy, SafetyPlugin, ObservabilityPlugin."""

import json

import pytest

from tests.fake_llm import call, text
from tests.harness import agent_module, tool_responses

pytestmark = pytest.mark.skipif(
    not hasattr(agent_module(), "app"), reason="step 5 not built yet (no App)"
)


def test_safety_plugin_redacts_card_numbers_before_model_and_storage(h):
    async def scenario():
        s = await h.new_session("u5")
        h.fake.queue([call("transfer_to_agent", agent_name="greeter")], [text("Hi!")])
        await h.turn("u5", s.id, "hi, my card is 4111 1111 1111 1111")
        return await h.state("u5", s.id)

    session = h.run(scenario())
    seen_by_model = " ".join(p.text or "" for c in h.fake.requests[0].contents for p in c.parts or [])
    stored = " ".join(p.text or "" for e in session.events if e.content for p in e.content.parts or [])
    for blob in (seen_by_model, stored):
        assert "4111" not in blob and "[REDACTED_CARD]" in blob


def test_tool_policy_rejects_bad_city_and_enforces_turn_budget(h):
    async def scenario():
        s = await h.new_session("u6")
        h.fake.queue(
            [call("transfer_to_agent", agent_name="weather_time_agent")],
            [call("get_weather", city="DROP TABLE;")],
            *[[call("get_current_time", city="Paris")] for _ in range(6)],
            [text("done")],
        )
        turn1 = await h.turn("u6", s.id, "weird place, then Paris time x6")
        h.fake.queue([call("get_current_time", city="Paris")], [text("Paris time.")])
        turn2 = await h.turn("u6", s.id, "time in Paris?")
        return turn1, turn2

    turn1, turn2 = h.run(scenario())
    responses = [p.function_response.response for e in turn1 if e.content
                 for p in e.content.parts or []
                 if p.function_response and p.function_response.name != "transfer_to_agent"]
    assert "not a valid city name" in responses[0]["error_message"]
    assert "budget" in responses[-1]["error_message"]      # 7th tool call in one turn blocked
    assert tool_responses(turn2)["get_current_time"]["status"] == "success"  # temp: reset


def test_observability_plugin_writes_one_json_line_per_step(h, capsys):
    async def scenario():
        s = await h.new_session("u7")
        h.fake.queue([call("transfer_to_agent", agent_name="weather_time_agent")],
                     [call("get_weather", city="Mumbai")], [text("Humid in Mumbai.")])
        await h.turn("u7", s.id, "Weather in Mumbai?")

    h.run(scenario())
    lines = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith("{")]
    events = [l["event"] for l in lines]
    assert events[0] == "turn_start" and events[-1] == "turn_end"
    assert events.count("llm_call") == 3
    assert [l["tool"] for l in lines if l["event"] == "tool_call"] == ["transfer_to_agent", "get_weather"]
    assert lines[-1]["total_tokens"] == 360
