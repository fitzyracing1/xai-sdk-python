"""An optional hook for handling calls that fail because the xAI API is unavailable.

By default the SDK retries `UNAVAILABLE` errors through gRPC's built-in retry policy and then raises
`grpc.RpcError`. Passing `on_unavailable` to `Client` or `AsyncClient` lets an application handle those
failures in one place, for example by serving a cached answer, degrading gracefully or calling a backup
service of its choice. The SDK itself never contacts anything other than the configured API host.
"""

import dataclasses
import inspect
from typing import Any, Callable, Iterator, Optional

import grpc

__all__ = ["OnUnavailable", "UnavailableCall"]


@dataclasses.dataclass(frozen=True)
class UnavailableCall:
    """Describes an RPC that failed with `UNAVAILABLE` after the SDK's retries were exhausted.

    Attributes:
        method: The full gRPC method name, e.g. `"/xai_api.Chat/GetCompletion"`.
        request: The request message that was sent.
        error: The `grpc.RpcError` the call failed with.
        streaming: Whether the RPC is server-streaming (e.g. `chat.stream()`).
    """

    method: str
    request: Any
    error: grpc.RpcError
    streaming: bool

    @property
    def details(self) -> Optional[str]:
        """The error details reported by gRPC, if any."""
        details = getattr(self.error, "details", None)
        if not callable(details):
            return None
        value = details()
        return value if isinstance(value, str) else None


OnUnavailable = Callable[[UnavailableCall], Any]
"""Signature of the `on_unavailable` hook.

The hook receives an `UnavailableCall` and returns one of:

- `None`, to re-raise the original error (the default behaviour without a hook).
- For unary RPCs, a response message of the RPC's response type, which is returned to the caller in
  place of the failed response.
- For streaming RPCs, an iterable of response chunks (an async iterable is also accepted by `AsyncClient`).

With `AsyncClient` the hook may also be a coroutine function. Exceptions raised by the hook propagate to
the caller.
"""


def _method_name(client_call_details: Any) -> str:
    method = client_call_details.method
    return method.decode() if isinstance(method, bytes) else str(method)


def _is_unavailable(error: Any) -> bool:
    code = getattr(error, "code", None)
    return callable(code) and code() == grpc.StatusCode.UNAVAILABLE


# Sync interceptor


class _FallbackResponse(grpc.Call, grpc.Future):
    """A completed unary call whose response was supplied by the `on_unavailable` hook."""

    def __init__(self, response: Any) -> None:
        self._response = response

    def initial_metadata(self):
        return None

    def trailing_metadata(self):
        return None

    def code(self):
        return grpc.StatusCode.OK

    def details(self):
        return None

    def is_active(self):
        return False

    def time_remaining(self):
        return None

    def add_callback(self, callback):  # noqa: ARG002
        return False

    def cancel(self):
        return False

    def cancelled(self):
        return False

    def running(self):
        return False

    def done(self):
        return True

    def result(self, timeout=None):  # noqa: ARG002
        return self._response

    def exception(self, timeout=None):  # noqa: ARG002
        return None

    def traceback(self, timeout=None):  # noqa: ARG002
        return None

    def add_done_callback(self, fn):
        fn(self)


class _FallbackStream:
    """Wraps a server-streaming call and switches to the hook's chunks if it fails before yielding anything."""

    def __init__(self, call: Any, on_unavailable: OnUnavailable, method: str, request: Any) -> None:
        self._call = call
        self._on_unavailable = on_unavailable
        self._method = method
        self._request = request
        self._started = False
        self._fallback: Optional[Iterator[Any]] = None

    def __iter__(self) -> "_FallbackStream":
        return self

    def __next__(self) -> Any:
        if self._fallback is not None:
            return next(self._fallback)
        try:
            chunk = next(self._call)
        except grpc.RpcError as error:
            if self._started or not _is_unavailable(error):
                raise
            result = self._on_unavailable(UnavailableCall(self._method, self._request, error, streaming=True))
            if result is None:
                raise
            self._fallback = iter(result)
            return next(self._fallback)
        self._started = True
        return chunk

    def __getattr__(self, name: str) -> Any:
        # Delegate `cancel()`, `code()`, metadata accessors etc. to the underlying call.
        return getattr(self._call, name)


class FallbackInterceptor(grpc.UnaryUnaryClientInterceptor, grpc.UnaryStreamClientInterceptor):
    """A gRPC interceptor that hands `UNAVAILABLE` failures to a user-supplied `on_unavailable` hook.

    gRPC's built-in retries run below interceptors, so the hook only sees calls that are still failing
    after the configured retry policy has been exhausted.
    """

    def __init__(self, on_unavailable: OnUnavailable) -> None:
        """Initializes the interceptor with the hook to call when the API is unavailable."""
        self._on_unavailable = on_unavailable

    def intercept_unary_unary(self, continuation, client_call_details, request):
        """Intercepts a unary-unary RPC call."""
        call = continuation(client_call_details, request)
        error = call.exception()
        if not _is_unavailable(error):
            return call
        result = self._on_unavailable(
            UnavailableCall(_method_name(client_call_details), request, error, streaming=False)
        )
        if result is None:
            return call
        return _FallbackResponse(result)

    def intercept_unary_stream(self, continuation, client_call_details, request):
        """Intercepts a unary-stream RPC call."""
        call = continuation(client_call_details, request)
        return _FallbackStream(call, self._on_unavailable, _method_name(client_call_details), request)


# Async interceptors


async def _call_hook_async(on_unavailable: OnUnavailable, unavailable_call: UnavailableCall) -> Any:
    result = on_unavailable(unavailable_call)
    if inspect.isawaitable(result):
        result = await result
    return result


class UnaryUnaryFallbackAioInterceptor(grpc.aio.UnaryUnaryClientInterceptor):
    """Async interceptor for unary-unary calls that hands `UNAVAILABLE` failures to `on_unavailable`."""

    def __init__(self, on_unavailable: OnUnavailable) -> None:
        """Initializes the interceptor with the hook to call when the API is unavailable."""
        self._on_unavailable = on_unavailable

    async def intercept_unary_unary(self, continuation, client_call_details, request):
        """Intercepts an async unary-unary RPC call."""
        call = await continuation(client_call_details, request)  # type: ignore[reportAwaitable]
        try:
            await call
        except grpc.aio.AioRpcError as error:
            if not _is_unavailable(error):
                return call
            result = await _call_hook_async(
                self._on_unavailable,
                UnavailableCall(_method_name(client_call_details), request, error, streaming=False),
            )
            if result is None:
                return call
            return result
        return call


class UnaryStreamFallbackAioInterceptor(grpc.aio.UnaryStreamClientInterceptor):
    """Async interceptor for unary-stream calls that hands `UNAVAILABLE` failures to `on_unavailable`."""

    def __init__(self, on_unavailable: OnUnavailable) -> None:
        """Initializes the interceptor with the hook to call when the API is unavailable."""
        self._on_unavailable = on_unavailable

    async def intercept_unary_stream(self, continuation, client_call_details, request):
        """Intercepts an async unary-stream RPC call."""
        call = await continuation(client_call_details, request)  # type: ignore[reportAwaitable]
        method = _method_name(client_call_details)

        async def _responses():
            started = False
            try:
                async for chunk in call:
                    started = True
                    yield chunk
            except grpc.aio.AioRpcError as error:
                if started or not _is_unavailable(error):
                    raise
                result = await _call_hook_async(
                    self._on_unavailable, UnavailableCall(method, request, error, streaming=True)
                )
                if result is None:
                    raise
                if hasattr(result, "__aiter__"):
                    async for chunk in result:
                        yield chunk
                else:
                    for chunk in result:
                        yield chunk

        return _responses()
