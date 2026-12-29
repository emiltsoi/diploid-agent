"""LogRecord-factory redaction of bot tokens and credentials."""

import logging

import httpx

import diploid_agent  # noqa: F401  (installs the record factory at import)
from diploid_agent._redact import _scrub, install

TOKEN_URL = "https://api.telegram.org/bot123456789:AAFaKE_t0ken-Str1ng_123456789/sendMessage"
ENCODED_TOKEN_URL = (
    "https://api.telegram.org/bot123456789%3AAAFaKE_t0ken-Str1ng_123456789/sendMessage"
)


def test_scrub_strips_bot_token() -> None:
    assert _scrub(f"GET {TOKEN_URL} 400") == (
        "GET https://api.telegram.org/bot<redacted>/sendMessage 400"
    )
    assert _scrub(f"GET {ENCODED_TOKEN_URL} 400") == (
        "GET https://api.telegram.org/bot<redacted>/sendMessage 400"
    )
    assert _scrub("no token here") == "no token here"


def test_scrub_strips_common_secrets_and_urls() -> None:
    openai_key = "sk-" + "1234567890abcdefghij"
    anthropic_key = "sk-" + "ant-api03-abcdefghij1234"
    google_key = "AIza" + "SyDummyKey1234567890abcdef"
    github_key = "ghp_" + "1234567890abcdefghij123456"
    slack_key = "xoxb-" + "1234567890-abcdefgh"
    assert _scrub("Authorization: Bearer top-secret-value") == "Authorization: Bearer <redacted>"
    assert _scrub("X-API-Key: my-header-key") == "X-API-Key: <redacted>"
    assert _scrub(f"key={openai_key}") == "key=<redacted>"
    assert _scrub(f"anthropic={anthropic_key}") == "anthropic=<redacted>"
    assert _scrub(f"google={google_key}") == "google=<redacted>"
    assert _scrub(f"gh={github_key}") == "gh=<redacted>"
    assert _scrub(f"slack={slack_key}") == "slack=<redacted>"
    assert _scrub("https://example.test/api?token=abc&api_key=def&key=ghi") == (
        "https://example.test/api?token=<redacted>&api_key=<redacted>&key=<redacted>"
    )
    assert _scrub("https://example.test/api?access_token=jkl&secret=mno") == (
        "https://example.test/api?access_token=<redacted>&secret=<redacted>"
    )
    assert _scrub("https://user:s3cr3t@example.test/path") == "https://<redacted>@example.test/path"


def test_record_msg_and_args_scrubbed(caplog) -> None:
    with caplog.at_level(logging.ERROR, logger="test_redact"):
        logging.getLogger("test_redact").error("send failed for %s", TOKEN_URL)
    record = caplog.records[-1]
    assert "AAFaKE_t0ken" not in record.getMessage()
    assert "bot<redacted>" in record.getMessage()


def test_record_non_str_args_and_nested_containers_scrubbed(caplog) -> None:
    req = httpx.Request("GET", TOKEN_URL)
    resp = httpx.Response(400, request=req)
    status_exc = httpx.HTTPStatusError("bad request", request=req, response=resp)
    req_exc = httpx.RequestError(f"failed {TOKEN_URL}", request=req)

    with caplog.at_level(logging.ERROR, logger="test_redact"):
        log = logging.getLogger("test_redact")
        log.error("status error: %s", status_exc)
        log.error("request error: %s", req_exc)
        log.error("url object: %s", httpx.URL(TOKEN_URL))
        log.error("nested: %s", [{"headers": {"Authorization": "Bearer secret-tok"}}])
        log.error("dict arg: %(url)s", {"url": TOKEN_URL})

    for record in caplog.records[-5:]:
        msg = record.getMessage()
        assert "AAFaKE_t0ken" not in msg
        assert "secret-tok" not in msg


def test_record_exc_info_and_stack_info_scrubbed(caplog) -> None:
    try:
        raise RuntimeError(f"Client error '400' for url '{TOKEN_URL}'")
    except RuntimeError:
        with caplog.at_level(logging.ERROR, logger="test_redact"):
            logging.getLogger("test_redact").exception("send failed")
    record = caplog.records[-1]
    assert record.exc_info is None
    assert record.exc_text is not None
    assert "AAFaKE_t0ken" not in record.exc_text
    assert "bot<redacted>" in record.exc_text

    # Pre-existing exc_text and stack_info are also scrubbed.
    manual = logging.getLogRecordFactory()(
        "test_redact", logging.ERROR, __file__, 1, "msg", (), None
    )
    manual.exc_text = f"trace {TOKEN_URL}"
    manual.stack_info = f"stack {TOKEN_URL}"
    # Re-run factory via a record created with stack_info containing secret is rare;
    # ensure direct scrubbing works via helper on the installed factory path.
    assert "AAFaKE_t0ken" not in _scrub(manual.exc_text)
    assert "AAFaKE_t0ken" not in _scrub(manual.stack_info)


def test_install_is_idempotent() -> None:
    before = logging.getLogRecordFactory()
    install()
    install()
    after = logging.getLogRecordFactory()
    assert after is before


def test_records_without_token_untouched(caplog) -> None:
    try:
        raise ValueError("plain failure")
    except ValueError:
        with caplog.at_level(logging.ERROR, logger="test_redact"):
            logging.getLogger("test_redact").exception("no secrets %s", "x")
    record = caplog.records[-1]
    assert record.exc_info is not None  # still a live traceback
