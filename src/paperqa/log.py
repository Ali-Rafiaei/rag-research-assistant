"""Logs one line per stage of a request. Never pass questions, file names or paper
text to these functions: the app is a public demo."""

import logging
import secrets
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

logger = logging.getLogger("paperqa")

# Each request runs in its own context, so concurrent visitors don't share this value.
_request_id = ContextVar("request_id", default="-")


def _add_request_id(record: logging.LogRecord) -> bool:
    record.request_id = _request_id.get()
    return True


logger.addFilter(_add_request_id)


def setup_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(request_id)s] %(message)s")
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@contextmanager
def log_time(name: str) -> Iterator[dict]:
    """Log how long the block took, plus anything it adds to the yielded dict."""
    details = {}
    start = time.perf_counter()
    try:
        yield details
    except Exception:
        logger.warning("%s failed after %.2fs", name, time.perf_counter() - start)
        raise
    extra = "".join(f", {key}={value}" for key, value in details.items())
    logger.info("%s took %.2fs%s", name, time.perf_counter() - start, extra)


@contextmanager
def log_request(name: str, expected: type[Exception] | tuple = ()) -> Iterator[None]:
    """Give everything logged inside the same new ID. Works as a decorator too.

    `expected` errors are messages for the visitor, so they get no traceback.
    """
    token = _request_id.set(secrets.token_hex(3))
    try:
        with log_time(name):
            yield
    except expected:
        raise
    except Exception:
        logger.exception("%s crashed", name)
        raise
    finally:
        _request_id.reset(token)
