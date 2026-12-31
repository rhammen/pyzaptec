"""Tests for the AMQP live stream."""

import asyncio
from collections.abc import Callable, Iterator
from concurrent.futures import Future
import socket
from threading import Thread
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

from proton import Condition, Delivery
from proton.handlers import MessagingHandler
from proton.reactor import Container
import pytest

from pyzaptec import STREAM_TRANSIENT_ERRORS
from pyzaptec.api import Installation, ZaptecStreamHandler
from pyzaptec.redact import Redactor

INSTALLATION_ID = "abcdef01-2345-6789-abcd-ef0123456789"


def _handler(
    process_message: AsyncMock | None = None, on_connect: Callable[[], None] | None = None
) -> ZaptecStreamHandler:
    """Build a stream handler. Must be called from a running event loop."""
    return ZaptecStreamHandler(
        host="host.example",
        port=1234,
        username="user",
        password="secret",  # noqa: S106
        topic="topic",
        subscription="default",
        loop=asyncio.get_running_loop(),
        process_message=process_message or AsyncMock(),
        on_connect=on_connect,
    )


def _installation() -> Installation:
    """Build an installation with fake connection details."""
    redact = Redactor(do_redact=True)
    redact.add_uid(INSTALLATION_ID, "Inst")
    inst = Installation(
        {"Id": INSTALLATION_ID}, SimpleNamespace(redact=redact, show_all_updates=False)
    )
    inst.live_stream_connection_details = AsyncMock(  # type: ignore[method-assign]
        return_value={
            "Host": "host.example",
            "Port": 1234,
            "Username": "user",
            "Password": "secret",
            "Topic": "topic",
            "Subscription": "default",
        }
    )
    return inst


@pytest.mark.asyncio
async def test_stream_main_uses_the_port_from_zaptec(monkeypatch: pytest.MonkeyPatch) -> None:
    """The port comes from the connection details."""
    ports = []

    def run(handler: ZaptecStreamHandler) -> None:
        ports.append(handler.port)
        raise ConnectionError

    _fake_container(monkeypatch, run)
    with pytest.raises(ConnectionError):
        await _installation().stream_main()
    assert ports == [1234]


def _fake_container(
    monkeypatch: pytest.MonkeyPatch, run: Callable[[ZaptecStreamHandler], None]
) -> None:
    """Replace Proton's container by one that calls `run` with the handler."""

    def container(handler: ZaptecStreamHandler) -> SimpleNamespace:
        return SimpleNamespace(run=lambda: run(handler), stop=Mock())

    monkeypatch.setattr("pyzaptec.api.Container", container)


@pytest.mark.asyncio
async def test_connects_with_password_login_and_without_reconnect() -> None:
    """The credentials are used, and Proton doesn't reconnect with old ones."""
    event = Mock()
    _handler().on_start(event)
    kwargs = event.container.connect.call_args.kwargs
    assert kwargs["url"] == "amqps://host.example:1234"
    assert kwargs["user"] == "user"
    assert kwargs["password"] == "secret"  # noqa: S105
    assert kwargs["allowed_mechs"] == "PLAIN"
    assert kwargs["reconnect"] is False


@pytest.mark.asyncio
async def test_verifies_the_hostname_of_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """The credentials are only sent to a server with a certificate for the host."""
    ssl_domain = Mock()
    monkeypatch.setattr("pyzaptec.api.SSLDomain", ssl_domain)
    _handler().on_start(Mock())
    ssl_domain.return_value.set_peer_authentication.assert_called_once_with(
        ssl_domain.VERIFY_PEER_NAME
    )


@pytest.mark.parametrize(
    ("address", "calls"),
    [
        pytest.param("topic/Subscriptions/default", 1, id="accepted"),
        pytest.param(None, 0, id="refused"),
    ],
)
@pytest.mark.asyncio
async def test_on_connect_only_when_access_is_accepted(address: str | None, calls: int) -> None:
    """A refused link is also opened, but without a source address."""
    on_connect = Mock()
    event = Mock()
    event.link.remote_source.address = address
    _handler(on_connect=on_connect).on_link_opened(event)
    await asyncio.sleep(0)
    assert on_connect.call_count == calls


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"data", id="bytes"),
        pytest.param(bytearray(b"data"), id="bytearray"),
        pytest.param(memoryview(b"data"), id="memoryview"),
        pytest.param([b"da", b"ta"], id="list"),
    ],
)
@pytest.mark.asyncio
async def test_message_body_types(body: bytes | bytearray | memoryview | list[bytes]) -> None:
    """All body types reach the processing, and the message is accepted."""
    process_message = AsyncMock()
    event = Mock()
    event.message.body = body
    await asyncio.to_thread(_handler(process_message).on_message, event)
    process_message.assert_awaited_once_with(b"data")
    event.delivery.update.assert_called_once_with(Delivery.ACCEPTED)
    event.delivery.settle.assert_called_once_with()


class _Server(MessagingHandler):
    """Local AMQP server that runs an action when a receiver connects."""

    def __init__(self, action: Callable[[Any], None]) -> None:
        """Initialize the server."""
        super().__init__()
        self.action = action
        self.port: Future[int] = Future()

    def on_start(self, event: Any) -> None:
        """Listen on a free port."""
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        event.container.listen(f"127.0.0.1:{port}")
        self.port.set_result(port)

    def on_link_opening(self, event: Any) -> None:
        """Accept the receiver."""
        event.link.source.address = event.link.remote_source.address

    def on_link_opened(self, event: Any) -> None:
        """Run the action."""
        self.action(event)


@pytest.fixture
def amqp_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., None]]:
    """Let the stream connect to a local server, without TLS and login."""
    running: list[Container] = []
    connect = Container.connect

    def start(action: Callable[[Any], None]) -> None:
        server = _Server(action)
        container = Container(server)
        Thread(target=container.run, daemon=True).start()
        running.append(container)
        url = f"amqp://127.0.0.1:{server.port.result(5)}"
        monkeypatch.setattr(
            Container,
            "connect",
            lambda self, reconnect, **_: connect(
                self, url, reconnect=reconnect, sasl_enabled=False
            ),
        )

    yield start
    for container in running:
        container.stop()  # Takes a few seconds, so don't wait for it


def _close(endpoint: str, condition: Condition | None = None) -> Callable[[Any], None]:
    """Return a server action that closes the connection, session or link."""

    def action(event: Any) -> None:
        target = getattr(event, endpoint)
        target.condition = condition
        target.close()

    return action


def _drop(event: Any) -> None:
    """Server action that drops the connection without closing it."""
    event.transport.close_head()
    event.transport.close_tail()


ERROR = Condition("amqp:some-error", f"Failed for installation_{INSTALLATION_ID}")
FORCED = Condition("amqp:connection:forced", "The connection was inactive")


@pytest.mark.parametrize(
    ("action", "message"),
    [
        pytest.param(_close("connection"), "closed by the server", id="connection"),
        pytest.param(_close("session"), "closed by the server", id="session"),
        pytest.param(_close("link"), "closed by the server", id="link"),
        pytest.param(_close("connection", ERROR), "amqp:some-error", id="connection_error"),
        pytest.param(_close("session", ERROR), "amqp:some-error", id="session_error"),
        pytest.param(_close("link", ERROR), "amqp:some-error", id="link_error"),
        pytest.param(_close("connection", FORCED), "amqp:connection:forced", id="forced"),
        pytest.param(_drop, "connection aborted", id="dropped"),
    ],
)
@pytest.mark.asyncio
async def test_stream_main_raises_when_the_connection_ends(
    amqp_server: Callable[..., None],
    caplog: pytest.LogCaptureFixture,
    action: Callable[[Any], None],
    message: str,
) -> None:
    """Every unexpected end is raised as a transient error, so the caller reconnects."""
    amqp_server(action)
    inst = _installation()
    task = asyncio.create_task(inst.stream_main())
    done, _ = await asyncio.wait({task}, timeout=5)
    await inst.stream_close()
    assert done, "The stream didn't end"
    with pytest.raises(STREAM_TRANSIENT_ERRORS, match=message) as exc_info:
        await task
    assert INSTALLATION_ID not in str(exc_info.value)
    assert INSTALLATION_ID not in caplog.text


@pytest.mark.asyncio
async def test_stream_close_stops_a_connected_stream(amqp_server: Callable[..., None]) -> None:
    """Closing a connected stream on purpose is not an error."""
    amqp_server(lambda _: None)
    inst = _installation()
    connected = asyncio.Event()
    task = asyncio.create_task(inst.stream_main(on_connect=connected.set))
    await asyncio.wait_for(connected.wait(), 5)
    await inst.stream_close()
    await asyncio.wait_for(task, 10)


@pytest.mark.asyncio
async def test_stream_close_while_getting_connection_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stream doesn't start if it's closed before there is a connection."""
    inst = _installation()
    details = await inst.live_stream_connection_details()

    async def close_first() -> dict[str, str]:
        await inst.stream_close()
        return details

    inst.live_stream_connection_details = close_first  # type: ignore[method-assign]
    run = Mock()
    _fake_container(monkeypatch, run)
    await inst.stream_main()
    run.assert_not_called()


@pytest.mark.asyncio
async def test_stream_main_raises_unexpected_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception from Proton itself reaches the caller."""
    _fake_container(monkeypatch, Mock(side_effect=RuntimeError("proton failed")))
    with pytest.raises(RuntimeError, match="proton failed"):
        await _installation().stream_main()


@pytest.mark.parametrize(
    "error", [pytest.param(None, id="clean"), pytest.param(RuntimeError("stopping"), id="error")]
)
@pytest.mark.asyncio
async def test_stream_main_returns_after_stream_close(
    monkeypatch: pytest.MonkeyPatch, error: Exception | None
) -> None:
    """Closing the stream on purpose is not an error."""
    inst = _installation()
    loop = asyncio.get_running_loop()
    stop = Mock(side_effect=error)

    def run(_: ZaptecStreamHandler) -> None:
        asyncio.run_coroutine_threadsafe(inst.stream_close(), loop).result(5)
        stop()

    _fake_container(monkeypatch, run)
    await inst.stream_main()
    stop.assert_called_once_with()
