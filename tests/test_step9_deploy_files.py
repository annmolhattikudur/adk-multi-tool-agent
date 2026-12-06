"""Step 9: the files adk deploy gke needs are present and safe."""

from pathlib import Path

import pytest

AGENT_DIR = Path(__file__).resolve().parent.parent / "multi_tool_agent"

pytestmark = pytest.mark.skipif(
    not (AGENT_DIR / "requirements.txt").exists(), reason="step 9 not built yet"
)


def test_requirements_add_mcp_extra_and_tzdata():
    reqs = (AGENT_DIR / "requirements.txt").read_text(encoding="utf-8")
    assert "google-adk[mcp]" in reqs and "tzdata" in reqs


def test_env_file_is_kept_out_of_the_image():
    ignore = (AGENT_DIR / ".gcloudignore").read_text(encoding="utf-8").split()
    assert ".env" in ignore and ".adk" in ignore
