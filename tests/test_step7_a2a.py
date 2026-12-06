"""Step 7: the currency agent works on its own, and is added over A2A only when configured."""

import os
import subprocess
import sys

import pytest

from tests.harness import has_module

pytestmark = pytest.mark.skipif(
    not has_module("currency_agent"), reason="step 7 not built yet (no currency_agent)"
)

LIST_SUB_AGENTS = (
    "import multi_tool_agent.agent as m; "
    "print(','.join(a.name for a in m.root_agent.sub_agents))"
)


def sub_agents_with_env(extra_env: dict) -> str:
    env = {k: v for k, v in os.environ.items() if k != "CURRENCY_AGENT_URL"}
    env.update(extra_env)
    env["ADK_DISABLE_LOAD_DOTENV"] = "1"   # ignore any local .env in this check
    out = subprocess.run([sys.executable, "-c", LIST_SUB_AGENTS], env=env,
                         capture_output=True, text=True, check=True)
    return out.stdout.strip().splitlines()[-1]


def test_convert_currency_tool():
    from currency_agent.agent import convert_currency

    ok = convert_currency(100, "usd", "QAR")
    assert ok["status"] == "success" and "364.00 QAR" in ok["result"]
    assert convert_currency(1, "USD", "XYZ")["status"] == "error"


def test_remote_agent_added_only_when_url_is_set():
    assert sub_agents_with_env({}) == "greeter,weather_time_agent"
    with_url = sub_agents_with_env({"CURRENCY_AGENT_URL": "http://localhost:8001"})
    assert with_url == "greeter,weather_time_agent,currency_agent"
