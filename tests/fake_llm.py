"""A scripted stand-in for Gemini, so tests run offline with no GCP calls.

Each test queues the exact responses "the model" should give, in order. The fake
also records every request, so tests can check what the model was shown.
"""

from typing import AsyncGenerator

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types


def call(name: str, **args) -> types.Part:
    """A function-call part, as if the model decided to call a tool."""
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def text(value: str) -> types.Part:
    """A plain text part, as if the model answered the user."""
    return types.Part(text=value)


class FakeLlm(BaseLlm):
    model: str = "fake-llm"
    script: list = []
    requests: list = []

    def queue(self, *turns: list[types.Part]) -> None:
        self.script.extend(turns)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.requests.append(llm_request)
        if not self.script:
            raise AssertionError("FakeLlm script is empty: the agent made an unexpected LLM call")
        parts = self.script.pop(0)
        yield LlmResponse(
            content=types.Content(role="model", parts=parts),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=100, candidates_token_count=20, total_token_count=120
            ),
            model_version="fake-llm",
        )


def all_agents(agent):
    """Yield the agent and every agent below it (sub-agents and AgentTools)."""
    from google.adk.tools.agent_tool import AgentTool

    yield agent
    for sub in getattr(agent, "sub_agents", []) or []:
        yield from all_agents(sub)
    for tool in getattr(agent, "tools", []) or []:
        if isinstance(tool, AgentTool):
            yield from all_agents(tool.agent)


def install(root_agent) -> FakeLlm:
    """Point every agent in the tree at one shared FakeLlm."""
    from google.adk.agents import LlmAgent

    fake = FakeLlm(script=[], requests=[])
    for a in all_agents(root_agent):
        if isinstance(a, LlmAgent):  # remote (A2A) agents have no local model
            a.model = fake
    return fake
