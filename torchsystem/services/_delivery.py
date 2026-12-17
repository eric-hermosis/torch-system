"""One-way, concurrent delivery for in-process Pub/Sub."""

import asyncio
import logging
from collections.abc import Callable
from concurrent.futures import Future
from contextvars import ContextVar
from inspect import isawaitable, iscoroutinefunction
from threading import Lock, Thread
from typing import TYPE_CHECKING, Any, Self
from weakref import WeakKeyDictionary, finalize

if TYPE_CHECKING:
    from torchsystem.services.pubsub import Subscriber

logger = logging.getLogger(__name__)
type Handlers = tuple[tuple[Subscriber, Callable[..., Any]], ...]
current_sender: ContextVar["Sender | None"] = ContextVar("current_sender", default=None)


def _run(loop: asyncio.AbstractEventLoop):
    with asyncio.Runner(loop_factory=lambda: loop):
        loop.run_forever()


def _sync_call(handler: Callable, message: Any):
    # StopIteration cannot be transported through an asyncio Future.
    try:
        return handler(message)
    except StopIteration as exc:
        raise RuntimeError("A Pub/Sub handler raised StopIteration") from exc


async def _invoke(handler: Callable, message: Any, topic: str):
    try:
        if iscoroutinefunction(handler) or iscoroutinefunction(getattr(handler, "__call__", None)):
            result = handler(message)
        else:
            result = await asyncio.to_thread(_sync_call, handler, message)
        if isawaitable(result):
            await result
    except asyncio.CancelledError:
        logger.exception("Subscriber cancelled on topic %r", topic)
    except Exception:
        logger.exception("Subscriber %r failed on topic %r", handler, topic)


class Sender:
    """Queue publications on the caller's loop or a private loop for synchronous scripts."""

    def __init__(self, *, max_pending: int = 1024):
        if max_pending < 1:
            raise ValueError("max_pending must be positive")
        self._limit = max_pending
        self._pending = set[Future[None]]()
        self._idle: Future[None] | None = None
        # Accessed only on this sender's delivery loop. Subscribers can be shared
        # by publishers running on different event loops.
        self._slots: WeakKeyDictionary[Subscriber, asyncio.Semaphore] = WeakKeyDictionary()
        self._lock = Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: Thread | None = None
        self._closed = False

    def _start_loop(self) -> asyncio.AbstractEventLoop:
        try:
            return asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            self._thread = Thread(target=_run, args=(loop,), name="torchsystem-pubsub", daemon=True)
            self._thread.start()
            self._stop = finalize(self, loop.call_soon_threadsafe, loop.stop)
            return loop

    def _send(self, message: Any, topic: str, handlers: Handlers) -> None:
        with self._lock:
            if self._closed and not (current_sender.get() is self and self._pending):
                raise RuntimeError("Sender is closed")
            if not handlers:
                return
            if len(self._pending) >= self._limit:
                raise asyncio.QueueFull("Pub/Sub delivery queue is full")
            if self._loop is None:
                self._loop = self._start_loop()
            if self._loop.is_closed():
                raise RuntimeError("The delivery event loop has closed")
            # Each scheduled coroutine inherits the publishing thread's context.
            delivery = self._deliver(message, topic, handlers)
            try:
                future = asyncio.run_coroutine_threadsafe(delivery, self._loop)
            except RuntimeError:
                delivery.close()
                raise
            if not self._pending:
                self._idle = Future()
            self._pending.add(future)
        # A completed future can invoke the callback immediately, so release the lock first.
        future.add_done_callback(self._finished)

    def _finished(self, future: Future[None]) -> None:
        with self._lock:
            self._pending.remove(future)
            if self._pending:
                return
            idle, self._idle = self._idle, None
        if idle is not None:
            idle.set_result(None)

    async def _deliver(self, message: Any, topic: str, handlers: Handlers) -> None:
        current_sender.set(self)

        async def run(subscriber, handler):
            slots = self._slots.get(subscriber)
            if slots is None:
                slots = self._slots[subscriber] = asyncio.Semaphore(subscriber.max_concurrency)
            async with slots:
                await _invoke(handler, message, topic)

        await asyncio.gather(*(run(sub, fn) for sub, fn in handlers))

    def _wait_for(self, close: bool) -> Future[None] | None:
        if current_sender.get() is self:
            raise RuntimeError("A subscriber cannot wait for its own delivery")
        with self._lock:
            if close:
                self._closed = True
            return self._idle

    def _disconnect(self):
        """Release routes once the last accepted delivery has finished."""

    def _shutdown(self):
        if self._thread:
            self._stop()
            self._thread.join()

    def _wait(self, close: bool):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Use await drain() or await aclose() inside an event loop")
        worker = self._wait_for(close)
        if worker:
            worker.result()
        if close:
            self._disconnect()
            self._shutdown()

    def flush(self) -> None:
        """Wait for pending deliveries from synchronous code."""
        self._wait(False)

    def close(self) -> None:
        """Stop accepting messages, drain pending deliveries and release the private loop."""
        self._wait(True)

    async def drain(self) -> None:
        """Wait for pending deliveries without blocking the application event loop."""
        worker = self._wait_for(False)
        if worker:
            await asyncio.shield(asyncio.wrap_future(worker))

    async def aclose(self) -> None:
        """Asynchronously close and drain the sender."""
        worker = self._wait_for(True)
        if worker:
            await asyncio.shield(asyncio.wrap_future(worker))
        self._disconnect()
        if self._thread:
            await asyncio.to_thread(self._shutdown)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc):
        self.close()

    async def __aenter__(self) -> Self:
        # A training thread can publish into an application-owned event loop.
        with self._lock:
            if self._loop is None:
                self._loop = asyncio.get_running_loop()
        return self

    async def __aexit__(self, *exc):
        await self.aclose()
