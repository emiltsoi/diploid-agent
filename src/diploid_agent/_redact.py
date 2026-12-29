"""Redact secrets and bot tokens from log records, process-wide.

httpx exceptions embed the full request URL — including the ``bot<token>``
path segment — in their message, so any ``logger.exception`` on a failed send
writes the token to the log. Per-logger filters can't cover the ``telegram_poll``
and ``diploid_agent.*`` trees plus httpx's own records; a LogRecord factory
scrubs every record at creation regardless of logger, handler, or formatter.
"""

from __future__ import annotations

import logging
import re
import traceback
from collections.abc import Mapping

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"bot\d{6,}(?::|%3[Aa])[A-Za-z0-9_-]{20,}"), "bot<redacted>"),
    (re.compile(r"(?i)(authorization['\"]?\s*[:=]\s*['\"]?bearer\s+)[^\s,;\"']+"), r"\1<redacted>"),
    (re.compile(r"(?i)(x-api-key['\"]?\s*[:=]\s*['\"]?)[^\s,;\"']+"), r"\1<redacted>"),
    (
        re.compile(
            r"\b(?:sk-ant-[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9_-]{20,}"
            r"|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|xoxb-[A-Za-z0-9-]{10,})\b"
        ),
        "<redacted>",
    ),
    (
        re.compile(r"(?i)([?&](?:token|api_key|key|access_token|secret)=)[^&#\s\"']+"),
        r"\1<redacted>",
    ),
    (re.compile(r"(://)[^/\s:@?#]+:[^/\s@?#]+@"), r"\1<redacted>@"),
)

_INSTALLED = False


def _scrub(text: str) -> str:
    if not text:
        return text
    for pattern, repl in _PATTERNS:
        text = pattern.sub(repl, text)
    return text


def _scrub_value(value: object) -> object:
    if isinstance(value, str):
        return _scrub(value)
    if isinstance(value, BaseException):
        rendered = str(value)
        scrubbed = _scrub(rendered)
        return scrubbed if scrubbed != rendered else value
    if isinstance(value, tuple):
        return tuple(_scrub_value(v) for v in value)
    if isinstance(value, list):
        return [_scrub_value(v) for v in value]
    if isinstance(value, Mapping):
        return {k: _scrub_value(v) for k, v in value.items()}
    return value


def _scrub_args(args: object) -> object:
    return _scrub_value(args)


def install() -> None:
    """Install the process-wide secret-redacting LogRecord factory (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    base = logging.getLogRecordFactory()

    def factory(*args: object, **kwargs: object) -> logging.LogRecord:
        record = base(*args, **kwargs)
        if isinstance(record.msg, (str, BaseException, Mapping, list, tuple)):
            record.msg = _scrub_value(record.msg)
        if record.args:
            record.args = _scrub_args(record.args)
        try:
            rendered_msg = record.getMessage()
        except Exception:  # noqa: BLE001
            rendered_msg = None
        if rendered_msg is not None:
            scrubbed_msg = _scrub(rendered_msg)
            if scrubbed_msg != rendered_msg:
                record.msg = scrubbed_msg
                record.args = None
        if record.exc_info:
            rendered = "".join(traceback.format_exception(*record.exc_info))
            scrubbed = _scrub(rendered)
            if scrubbed != rendered:
                record.exc_text = scrubbed
                record.exc_info = None
        if isinstance(record.exc_text, str):
            record.exc_text = _scrub(record.exc_text)
        if isinstance(record.stack_info, str):
            record.stack_info = _scrub(record.stack_info)
        return record

    logging.setLogRecordFactory(factory)
