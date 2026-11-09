"""Tests for ana.agent — bounded tool-execution loop over stream_turn."""

import json

import pytest

from ana.agent import AgentError, Tool, ToolRegistry, run_agent
from ana.client import ProviderClient
from tests.test_client import FakeServer, _sse_chunks, _delta


def _chat_tool_call_chunks(name="echo_tool", args='{"text": "hola"}', id="c1"):
    tool_delta = {"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": id, "type": "function",
         "function": {"name": name, "arguments": args}},
    ]}}]}
    finish = {"choices": [{"finish_reason": "tool_calls", "delta": {}}]}
    return _sse_chunks(tool_delta, finish)


def _chat_final_chunks(text="listo!"):
    return _sse_chunks(
        _delta(text),
        {"choices": [{"finish_reason": "stop", "delta": {}}]},
    )


class SeqServer:
    """FakeServer variant serving canned bodies in sequence per request."""

    def __init__(self, bodies):
        import http.server
        import threading

        seq = iter(bodies)
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = next(seq)
                outer.bodies_seen.append(body)
                outer.last_body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.requests.append(outer.last_body)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_port
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.bodies_seen = []
        self.requests = []
        self.last_body = None

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class TestToolRegistry:
    def test_to_spec_chat_format(self):
        reg = ToolRegistry()
        reg.register(Tool(
            name="echo_tool", description="echo things",
            parameters={"type": "object", "properties": {"text": {"type": "string"}}},
            fn=lambda args: args["text"],
        ))
        spec = reg.to_spec("chat")
        assert spec[0]["type"] == "function"
        assert spec[0]["function"]["name"] == "echo_tool"
        assert spec[0]["function"]["parameters"]["properties"]["text"]["type"] == "string"

    def test_to_spec_anthropic_format(self):
        reg = ToolRegistry()
        reg.register(Tool(
            name="echo_tool", description="echo things", parameters={
                "type": "object", "properties": {"text": {"type": "string"}}},
            fn=lambda args: args["text"],
        ))
        spec = reg.to_spec("anthropic")
        assert spec[0]["name"] == "echo_tool"
        assert spec[0]["input_schema"]["properties"]["text"]["type"] == "string"

    def test_call_returns_result(self):
        reg = ToolRegistry()
        reg.register(Tool(name="double", description="d",
                          parameters={"type": "object", "properties": {"n": {}}},
                          fn=lambda args: args["n"] * 2))
        assert reg.call("double", {"n": 2}) == 4

    def test_call_unknown_tool_raises(self):
        reg = ToolRegistry()
        with pytest.raises(AgentError, match="unknown tool"):
            reg.call("nope", {})


class TestAgentLoopChat:
    def test_tool_round_then_final_answer(self):
        server = SeqServer([_chat_tool_call_chunks(), _chat_final_chunks()])
        try:
            client = ProviderClient(base_url=f"http://127.0.0.1:{server.port}",
                                    api_style="chat")
            reg = ToolRegistry()
            seen_calls = []
            reg.register(Tool(name="echo_tool", description="d",
                              parameters={"type": "object",
                                          "properties": {"text": {}}},
                              fn=lambda a: (seen_calls.append(a),
                                            a["text"])[1]))

            emitted = []
            history = run_agent(
                client, [{"role": "user", "content": "di hola"}], model="m1",
                registry=reg, emit=emitted.append, on_tool=lambda n, a: None)

            assert seen_calls == [{"text": "hola"}]
            assert "listo!" in history[-1]["content"]
            assert history[-1]["role"] == "assistant"
            # second request carried assistant tool_call + tool result msgs
            sent = json.loads(server.requests[1])
            roles = [m["role"] for m in sent["messages"]]
            assert roles == ["user", "assistant", "tool"]
            assert sent["messages"][1]["tool_calls"][0]["function"]["name"] == "echo_tool"
            assert sent["messages"][2]["content"] == "hola"
        finally:
            server.stop()

    def test_text_streamed_as_it_happens(self):
        server = SeqServer([_chat_final_chunks("hola mundo")])
        try:
            client = ProviderClient(base_url=f"http://127.0.0.1:{server.port}",
                                    api_style="chat")
            reg = ToolRegistry()
            emitted = []
            run_agent(client, [{"role": "user", "content": "hola"}],
                      model="m1", registry=reg, emit=emitted.append,
                      on_tool=lambda n, a: None)
            assert "".join(emitted) == "hola mundo"
        finally:
            server.stop()

    def test_round_limit_raises_agent_error(self):
        server = SeqServer([_chat_tool_call_chunks()] * 3)
        try:
            client = ProviderClient(base_url=f"http://127.0.0.1:{server.port}",
                                    api_style="chat")
            reg = ToolRegistry()
            reg.register(Tool(name="echo_tool", description="d",
                              parameters={"type": "object", "properties": {}},
                              fn=lambda a: "ok"))
            with pytest.raises(AgentError, match="tool rounds"):
                run_agent(client, [{"role": "user", "content": "x"}],
                          model="m1", registry=reg,
                          emit=lambda _: None, max_rounds=2)
        finally:
            server.stop()


class TestAgentLoopAnthropic:
    def test_tool_use_round_then_final(self):
        body_tools = "".join([
            'event: content_block_start\ndata: ' + json.dumps({
                "type": "content_block_start", "index": 0,
                "content_block": {"type": "tool_use", "id": "tu_1",
                                  "name": "echo_tool", "input": {}}}) + "\n\n",
            'event: content_block_delta\ndata: ' + json.dumps({
                "type": "content_block_delta", "index": 0,
                "delta": {"type": "input_json_delta",
                          "partial_json": '{"text": "hola"}'}}) + "\n\n",
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
            'event: message_delta\ndata: ' + json.dumps({
                "type": "message_delta", "delta": {"stop_reason": "tool_use"}}) + "\n\n",
        ]).encode()
        body_final = "".join([
            'event: content_block_start\ndata: ' + json.dumps({
                "type": "content_block_start", "index": 0,
                "content_block": {"type": "text", "text": ""}}) + "\n\n",
            'event: content_block_delta\ndata: ' + json.dumps({
                "type": "content_block_delta", "index": 0,
                "delta": {"type": "text_delta", "text": "listo!"}}) + "\n\n",
            'event: message_delta\ndata: ' + json.dumps({
                "type": "message_delta", "delta": {"stop_reason": "end_turn"}}) + "\n\n",
        ]).encode()

        bodies = iter([body_tools, body_final])
        seen_bodies = []

        def route(path):
            seen_bodies.append(None)
            return 200, "text/event-stream", next(bodies), {}

        server = FakeServer_with(path=route, bodies=seen_bodies)
        try:
            client = ProviderClient(base_url=f"http://127.0.0.1:{server.port}",
                                    api_style="anthropic", api_key="ak")
            reg = ToolRegistry()
            seen_calls = []
            reg.register(Tool(name="echo_tool", description="d",
                              parameters={"type": "object",
                                          "properties": {"text": {}}},
                              fn=lambda a: (seen_calls.append(a),
                                            a["text"])[1]))
            history = run_agent(
                client, [{"role": "user", "content": "di hola"}], model="claude",
                registry=reg, emit=lambda _: None)
            assert seen_calls == [{"text": "hola"}]
            assert history[-1]["role"] == "assistant"
            assert history[-1]["content"] == "listo!"
            # last request shows the tool_result user turn next to assistant blocks
            last = json.loads(server.last_body)
            roles = [m["role"] for m in last["messages"]]
            assert roles == ["user", "assistant", "user"]
            blocks = last["messages"][2]["content"]
            assert blocks[0]["type"] == "tool_result"
            assert blocks[0]["tool_use_id"] == "tu_1"
            assert blocks[0]["content"] == "hola"
        finally:
            server.stop()


def FakeServer_with(path, bodies=None):
    # thin helper: FakeServer from test_client expects route(path) tuple
    from tests.test_client import FakeServer as _FS
    return _FS(path)


class TestReasoningNote:
    def test_reasoning_event_noted_once_not_in_reply(self):
        chunks = _sse_chunks(
            {"choices": [{"delta": {"content": "",
                                    "reasoning": "pensando"}}]},
            {"choices": [{"delta": {"content": "",
                                    "reasoning": " mWorking"}}]},
            _delta("respuesta final"),
            {"choices": [{"finish_reason": "stop", "delta": {}}]},
        )
        server = SeqServer([chunks])
        try:
            client = ProviderClient(base_url=f"http://127.0.0.1:{server.port}",
                                    api_style="chat")
            emitted = []
            history = run_agent(
                client, [{"role": "user", "content": "di hola"}], model="m1",
                registry=ToolRegistry(), emit=emitted.append,
                on_tool=lambda n, a: None)
            assert history[-1]["content"] == "respuesta final"
            notes = [t for t in emitted if "razonando" in t]
            assert notes == ["(🤔 razonando...)"]  # exactly one note
            assert all("pensando" not in t for t in emitted)
        finally:
            server.stop()

    def test_no_reasoning_note_without_reasoning_events(self):
        server = SeqServer([_chat_final_chunks("simple")])
        try:
            client = ProviderClient(base_url=f"http://127.0.0.1:{server.port}",
                                    api_style="chat")
            emitted = []
            run_agent(client, [{"role": "user", "content": "hola"}],
                      model="m1", registry=ToolRegistry(),
                      emit=emitted.append, on_tool=lambda n, a: None)
            assert not any("razonando" in t for t in emitted)
        finally:
            server.stop()


# ------------------------------------------------- ToolResult (S17: look v2)


class RecordingClient:
    """In-process streaming client recording every stream_turn call."""

    api_style = "chat"

    def __init__(self, rounds):
        self._rounds = list(rounds)
        self.calls: list = []

    def stream_turn(self, messages, model, system=None, tools=None):
        self.calls.append({"messages": [dict(m) for m in messages],
                           "model": model, "tools": tools})
        for event in self._rounds.pop(0):
            yield event
        if not self._rounds:
            self._rounds.append([{ "type": "finish" }])


def _tool_call_events():
    return [{"type": "tool_call", "id": "t1",
             "name": "screenshot", "arguments": {}}]


class TestToolImageInjection:
    def _run(self, client, reg):
        emitted: list = []
        history = run_agent(
            client, [{"role": "user", "content": "mira la pantalla"}],
            model="m-local",
            registry=reg,
            emit=emitted.append,
            vision_model="m-vision",
            image_client=client,
        )
        return history, emitted

    def test_toolresult_image_injected_same_turn(self):
        from ana.agent import ToolResult
        photo = {"media_type": "image/png", "data": "QUJD"}
        client = RecordingClient([
            _tool_call_events(),
            [{"type": "text", "content": "vi"}, {"type": "finish"}],
        ])
        captured = {}

        def fn(args):
            captured["called"] = True
            return ToolResult(text="screenshot attached", image=photo)

        reg = ToolRegistry()
        reg.register(Tool(name="screenshot", description="cap",
                          parameters={"type": "object"}, fn=fn))
        history, emitted = self._run(client, reg)
        assert captured.get("called")
        # round 2 rides a synthetic user message with the image attached
        second = client.calls[1]
        assert any(m.get("role") == "user" and m.get("images")
                   for m in second["messages"])
        # and the later rounds switched to the vision model
        assert second["model"] == "m-vision"
        assert history[-1]["content"] == "vi"

    def test_toolresult_without_image_keeps_model_and_shape(self):
        from ana.agent import ToolResult
        client = RecordingClient([
            _tool_call_events(),
            [{"type": "text", "content": "listo"}, {"type": "finish"}],
        ])

        reg = ToolRegistry()
        reg.register(Tool(name="screenshot", description="cap",
                          parameters={"type": "object"},
                          fn=lambda a: ToolResult(text="hola")))
        history, _ = self._run(client, reg)
        second = client.calls[1]
        assert second["model"] == "m-local"
        assert not any(m.get("role") == "user" and m.get("images")
                       for m in second["messages"])
        assert history[-1]["content"] == "listo"

    def test_missing_vision_params_keeps_same_model(self):
        client = RecordingClient([
            _tool_call_events(),
            [{"type": "text", "content": "sin vision"},
             {"type": "finish"}],
        ])
        reg = ToolRegistry()
        photo = {"media_type": "image/png", "data": "QUJD"}
        from ana.agent import ToolResult
        reg.register(Tool(name="screenshot", description="cap",
                          parameters={"type": "object"},
                          fn=lambda a: ToolResult(text="ok", image=photo)))
        emitted: list = []
        history = run_agent(
            client, [{"role": "user", "content": "hola"}],
            model="m-local",
            registry=reg, emit=emitted.append)
        assert client.calls[1]["model"] == "m-local"
        assert any(m.get("role") == "user" and m.get("images")
                   for m in client.calls[1]["messages"])
        assert history[-1]["content"] == "sin vision"
