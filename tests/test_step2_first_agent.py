"""Step 2: the tutorial agent loads and has its two tools."""

from tests.harness import agent_module, find_agent


def test_weather_time_agent_exists_with_its_tools():
    agent = find_agent(agent_module().root_agent, "weather_time_agent")
    assert agent is not None, "no agent named weather_time_agent in the tree"
    names = {getattr(t, "__name__", getattr(t, "name", "")) for t in agent.tools}
    assert {"get_weather", "get_current_time"} <= names
