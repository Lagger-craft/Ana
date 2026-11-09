"""Agent loop: run a chat turn, executing tools until a final answer.

run_agent() drives provider stream_turn() through ToolRegistry-backed
tool calls, respecting per-dialect message shapes:
- chat style: assistant tool_calls[] + role="tool" results
- anthropic: tool_use blocks + tool_result blocks in a user message
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


class AgentError(Exception):
    """Raised for agent-level failures (unknown tool, round limit)."""


@dataclass(frozen=True)
class ToolResult:
    """Tool return with an optional same-turn image (S17.

    ``text`` is what the model reads in the tool message; ``image`` is
    the shared {media_type, data(base64)} dict — when present, run_agent
    injects a synthetic user turn with it right after this round's tool
    results, and later rounds switch to the caller's vision model
    (vision_model/image_client, falling back to the same client/model).
    """
    text: str
    image: dict | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[[dict], Any]

    def __post_init__(self) -> None:
        if not self.name or " " in self.name:
            raise AgentError(f"invalid tool name: {self.name!r}")


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def to_spec(self, style: str) -> list[dict]:
        """Tool schemas in the dialect's wire format."""
        tools = sorted(self._tools.values(), key=lambda t: t.name)
        if style == "anthropic":
            return [{
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            } for t in tools]
        return [{
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        } for t in tools]

    def call(self, name: str, arguments: dict) -> Any:
        if name not in self._tools:
            raise AgentError(f"unknown tool: {name}")
        return self._tools[name].fn(arguments)

    def __len__(self) -> int:
        return len(self._tools)


def _stringify(value: Any) -> str:
    if isinstance(value, ToolResult):
        return value.text
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def run_agent(
    client,
    messages: list[dict],
    model: str,
    registry: ToolRegistry,
    emit: Callable[[str], None],
    on_tool: Callable[[str, dict], None] | None = None,
    system: str | None = None,
    max_rounds: int = 4,
    vision_model: str | None = None,
    image_client=None,
) -> list[dict]:
    """Run one user turn with tools; return the updated history.

    ``messages`` must END with the user message. Text is streamed to
    ``emit`` as it arrives; ``on_tool(name, args)`` is called just
    before each tool runs so callers can surface progress. When a tool
    returns a ``ToolResult`` that carries an image, a synthetic user
    message attaches it for the NEXT round, and the remaining rounds
    stream from ``image_client`` with ``vision_model`` (defaulting to
    the same client/model), so tools can "show" the screen mid-turn.
    """
    active_client = client
    active_model = model
    tools = registry.to_spec(active_client.api_style) if len(registry) else None
    if messages[-1]["role"] != "user":
        raise AgentError("messages must end with the user turn")

    for _round in range(max_rounds):
        style = active_client.api_style
        reply_text: list[str] = []
        calls: list[dict] = []
        reasoning_noted = False
        for event in active_client.stream_turn(messages, active_model,
                                               system=system, tools=tools):
            if event["type"] == "text":
                reply_text.append(event["content"])
                emit(event["content"])
            elif event["type"] == "reasoning":
                if not reasoning_noted:
                    # reasoning models stream thinking silently for seconds;
                    # one note prevents the "frozen prompt" feeling
                    reasoning_noted = True
                    emit("(🤔 razonando...)")
            elif event["type"] == "tool_call":
                calls.append(event)
            elif event["type"] == "finish":
                break

        if not calls:
            text = "".join(reply_text)
            messages.append({"role": "assistant", "content": text})
            return messages

        if style == "anthropic":
            blocks: list[dict] = []
            if "".join(reply_text):
                blocks.append({"type": "text", "text": "".join(reply_text)})
            for call in calls:
                blocks.append({
                    "type": "tool_use", "id": call["id"],
                    "name": call["name"], "input": call["arguments"],
                })
            messages.append({"role": "assistant", "content": blocks})
            results: list[dict] = []
            injected_image = None
            for call in calls:
                if on_tool:
                    on_tool(call["name"], call["arguments"])
                try:
                    value = registry.call(call["name"], call["arguments"])
                    results.append({
                        "type": "tool_result", "tool_use_id": call["id"],
                        "content": _stringify(value),
                    })
                except AgentError as exc:
                    results.append({
                        "type": "tool_result", "tool_use_id": call["id"],
                        "content": f"tool error: {exc}",
                    })
                else:
                    if isinstance(value, ToolResult) and value.image:
                        injected_image = value.image
            messages.append({"role": "user", "content": results})
            if injected_image is not None:
                messages[-1]["content"].append({
                    "type": "image", "source": {
                        "type": "base64",
                        "media_type": injected_image["media_type"],
                        "data": injected_image["data"],
                    }})
                active_client = image_client or active_client
                active_model = vision_model or active_model
                tools = None
        else:
            assistant_msg: dict = {"role": "assistant",
                                   "content": "".join(reply_text) or None,
                                   "tool_calls": [{
                                       "type": "function",
                                       "id": c["id"],
                                       "function": {
                                           "name": c["name"],
                                           "arguments": json.dumps(
                                               c["arguments"],
                                               ensure_ascii=False),
                                       },
                                   } for c in calls]}
            messages.append(assistant_msg)
            injected_image = None
            for call in calls:
                if on_tool:
                    on_tool(call["name"], call["arguments"])
                try:
                    value = registry.call(call["name"], call["arguments"])
                    content = _stringify(value)
                except AgentError as exc:
                    content = f"tool error: {exc}"
                else:
                    if isinstance(value, ToolResult) and value.image:
                        injected_image = value.image
                messages.append({
                    "role": "tool", "tool_call_id": call["id"],
                    "content": content,
                })
            if injected_image is not None:
                messages.append({
                    "role": "user",
                    "content": "(the tool attached an image: look at it)",
                    "images": [injected_image],
                })
                active_client = image_client or active_client
                active_model = vision_model or active_model
                # the remaining rounds only need to DESCRIBE the image:
                # some gateways choke (or hang) on vision+tool schemas in
                # the same payload — tools already did their job
                tools = None

    raise AgentError(
        f"model kept requesting tool rounds (limit {max_rounds}); stopping")
