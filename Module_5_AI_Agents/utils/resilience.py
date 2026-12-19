"""Request-scoped deadline propagation for bounded asynchronous recovery."""

import contextvars
from contextlib import contextmanager
from collections.abc import Iterator
from time import monotonic

_REQUEST_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "request_deadline", default=None
)


@contextmanager
def request_deadline_scope(deadline: float) -> Iterator[None]:
    """Make one monotonic request deadline available to nested MCP operations."""
    token = _REQUEST_DEADLINE.set(deadline)
    try:
        yield
    finally:
        _REQUEST_DEADLINE.reset(token)


def remaining_request_seconds() -> float | None:
    """Return remaining request time, or ``None`` outside a bounded request."""
    deadline = _REQUEST_DEADLINE.get()
    if deadline is None:
        return None
    return max(0.0, deadline - monotonic())


def request_deadline_expired() -> bool:
    """Return whether the active request deadline has elapsed."""
    remaining = remaining_request_seconds()
    return remaining is not None and remaining <= 0
