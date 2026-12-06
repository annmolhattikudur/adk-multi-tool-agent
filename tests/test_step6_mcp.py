"""Step 6: the MCP server's tools reach the agent, filtered by tool_filter."""

import json

import pytest

from tests.fake_llm import call, text
from tests.harness import has_module, tool_responses

pytestmark = pytest.mark.skipif(
    not has_module("multi_tool_agent.mcp_tools"), reason="step 6 not built yet (no mcp_tools.py)"
)


def test_mcp_tools_are_filtered_and_callable(h):
    async def scenario():
        s = await h.new_session("u4")
        h.fake.queue([call("transfer_to_agent", agent_name="weather_time_agent")],
                     [call("get_city_facts", city="Doha")], [text("Doha uses QAR.")])
        return await h.turn("u4", s.id, "What currency is used in Doha?")

    events = h.run(scenario())
    tools_shown = set(h.fake.requests[1].tools_dict)
    assert {"get_city_facts", "list_supported_cities"} <= tools_shown
    assert "purge_city_cache" not in tools_shown          # hidden by tool_filter
    assert "QAR" in json.dumps(tool_responses(events)["get_city_facts"])
