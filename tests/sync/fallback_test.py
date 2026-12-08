import grpc
import portpicker
import pytest

from xai_sdk import Client
from xai_sdk.chat import user
from xai_sdk.fallback import UnavailableCall
from xai_sdk.proto import chat_pb2

from .. import server

# Retries are disabled so that calls against a host with nothing listening fail fast with UNAVAILABLE.
_NO_RETRIES = [("grpc.enable_retries", 0)]


@pytest.fixture
def unavailable_host():
    return f"localhost:{portpicker.pick_unused_port()}"


def _fallback_response(content: str) -> chat_pb2.GetChatCompletionResponse:
    return chat_pb2.GetChatCompletionResponse(
        id="fallback",
        model="backup-model",
        outputs=[
            chat_pb2.CompletionOutput(
                index=0,
                message=chat_pb2.CompletionMessage(content=content, role=chat_pb2.MessageRole.ROLE_ASSISTANT),
            )
        ],
    )


def _fallback_chunks(*parts: str) -> list[chat_pb2.GetChatCompletionChunk]:
    return [
        chat_pb2.GetChatCompletionChunk(
            id="fallback",
            model="backup-model",
            outputs=[
                chat_pb2.CompletionOutputChunk(
                    index=0, delta=chat_pb2.Delta(content=part, role=chat_pb2.MessageRole.ROLE_ASSISTANT)
                )
            ],
        )
        for part in parts
    ]


def test_on_unavailable_replaces_unary_response(unavailable_host):
    calls: list[UnavailableCall] = []

    def on_unavailable(call: UnavailableCall):
        calls.append(call)
        return _fallback_response("served by the backup")

    client = Client(
        api_key=server.API_KEY,
        api_host=unavailable_host,
        channel_options=_NO_RETRIES,
        on_unavailable=on_unavailable,
    )
    chat = client.chat.create(model="grok-3")
    chat.append(user("Hello"))
    response = chat.sample()

    assert response.content == "served by the backup"
    assert len(calls) == 1
    assert calls[0].method == "/xai_api.Chat/GetCompletion"
    assert calls[0].streaming is False
    assert calls[0].error.code() == grpc.StatusCode.UNAVAILABLE  # type: ignore
    assert calls[0].request.messages[0].content[0].text == "Hello"
    assert calls[0].details


def test_on_unavailable_replaces_stream(unavailable_host):
    calls: list[UnavailableCall] = []

    def on_unavailable(call: UnavailableCall):
        calls.append(call)
        return _fallback_chunks("served ", "by the backup")

    client = Client(
        api_key=server.API_KEY,
        api_host=unavailable_host,
        channel_options=_NO_RETRIES,
        on_unavailable=on_unavailable,
    )
    chat = client.chat.create(model="grok-3")
    chat.append(user("Hello"))
    chunks = [chunk.content for _, chunk in chat.stream()]

    assert chunks == ["served ", "by the backup"]
    assert len(calls) == 1
    assert calls[0].method == "/xai_api.Chat/GetCompletionChunk"
    assert calls[0].streaming is True


def test_on_unavailable_returning_none_reraises(unavailable_host):
    calls: list[UnavailableCall] = []

    def on_unavailable(call: UnavailableCall):
        calls.append(call)

    client = Client(
        api_key=server.API_KEY,
        api_host=unavailable_host,
        channel_options=_NO_RETRIES,
        on_unavailable=on_unavailable,
    )

    with pytest.raises(grpc.RpcError) as excinfo:
        client.auth.get_api_key_info()
    assert excinfo.value.code() == grpc.StatusCode.UNAVAILABLE  # type: ignore

    chat = client.chat.create(model="grok-3")
    chat.append(user("Hello"))
    with pytest.raises(grpc.RpcError) as excinfo:
        for _ in chat.stream():
            pass
    assert excinfo.value.code() == grpc.StatusCode.UNAVAILABLE  # type: ignore
    assert len(calls) == 2


def test_on_unavailable_exception_propagates(unavailable_host):
    class BackupFailedError(Exception):
        pass

    def on_unavailable(call: UnavailableCall):
        raise BackupFailedError(call.method)

    client = Client(
        api_key=server.API_KEY,
        api_host=unavailable_host,
        channel_options=_NO_RETRIES,
        on_unavailable=on_unavailable,
    )

    with pytest.raises(BackupFailedError):
        client.auth.get_api_key_info()


def test_on_unavailable_runs_after_retries():
    calls: list[UnavailableCall] = []

    def on_unavailable(call: UnavailableCall):
        calls.append(call)

    # The server fails the first call with UNAVAILABLE; the default retry policy recovers from it, so the
    # hook is never called.
    with server.run_test_server(initial_failures=1) as port:
        client = Client(api_key=server.API_KEY, api_host=f"localhost:{port}", on_unavailable=on_unavailable)
        api_key = client.auth.get_api_key_info()

    assert api_key.redacted_api_key == "1**"
    assert calls == []


def test_on_unavailable_ignores_other_errors():
    calls: list[UnavailableCall] = []

    def on_unavailable(call: UnavailableCall):
        calls.append(call)
        return _fallback_response("should not be used")

    with server.run_test_server() as port:
        client = Client(api_key=server.API_KEY + "bad", api_host=f"localhost:{port}", on_unavailable=on_unavailable)
        with pytest.raises(grpc.RpcError) as excinfo:
            client.auth.get_api_key_info()

    assert excinfo.value.code() != grpc.StatusCode.UNAVAILABLE  # type: ignore
    assert calls == []


def test_on_unavailable_does_not_change_successful_calls():
    def on_unavailable(_call: UnavailableCall):
        raise AssertionError("hook must not be called for successful requests")

    with server.run_test_server() as port:
        client = Client(api_key=server.API_KEY, api_host=f"localhost:{port}", on_unavailable=on_unavailable)
        chat = client.chat.create(model="grok-3")
        chat.append(user("Hello"))
        assert chat.sample().content
        assert [chunk for _, chunk in chat.stream()]


def test_on_unavailable_with_insecure_channel(unavailable_host):
    client = Client(
        api_key=server.API_KEY,
        api_host=unavailable_host,
        channel_options=_NO_RETRIES,
        use_insecure_channel=True,
        on_unavailable=lambda _call: _fallback_response("insecure backup"),
    )
    chat = client.chat.create(model="grok-3")
    chat.append(user("Hello"))
    assert chat.sample().content == "insecure backup"


class _UnavailableError(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.UNAVAILABLE

    def details(self):
        return "connection reset"


def test_stream_failing_after_first_chunk_is_not_replaced():
    from xai_sdk.fallback import _FallbackStream

    def responses():
        yield "first"
        raise _UnavailableError()

    calls: list[UnavailableCall] = []
    stream = _FallbackStream(responses(), lambda call: calls.append(call) or ["backup"], "/m", None)

    assert next(stream) == "first"
    with pytest.raises(_UnavailableError):
        next(stream)
    assert calls == []
