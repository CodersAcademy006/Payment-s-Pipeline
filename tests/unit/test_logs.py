import io
import json
import logging

import pytest

from pipeline.core.logs import init_logging, redact

PAN = "4111 1111 1111 1111"
SECRETS = [PAN, "4111111111111111", "Bearer abc.def-123", "hunter2hunter2", "sk_test_supersecret"]


@pytest.fixture
def stream(app):
    buf = io.StringIO()
    init_logging(app, buf)
    return buf


def lines(buf):
    return [json.loads(x) for x in buf.getvalue().splitlines()]


def test_planted_secrets_never_reach_the_log(app, stream):
    log = logging.getLogger("t")
    log.info("card %s header Authorization: Bearer abc.def-123", PAN)
    log.info("body password=hunter2hunter2 pan 4111111111111111")
    log.info("sent", extra={"api_key": "sk_test_supersecret", "payment_id": "pay_1"})
    out = stream.getvalue()
    for secret in SECRETS:
        assert secret not in out
    assert lines(stream)[-1]["payment_id"] == "pay_1"


def test_json_shape_and_error_class(app, stream):
    try:
        raise ValueError("boom")
    except ValueError:
        logging.getLogger("t").exception("failed")
    rec = lines(stream)[-1]
    assert rec["level"] == "ERROR"
    assert rec["error_class"] == "ValueError"
    assert {"ts", "logger", "message"} <= set(rec)


def test_request_id_generated_and_echoed(app, stream):
    client = app.test_client()
    assert len(client.get("/nope").headers["X-Request-ID"]) == 32
    resp = client.get("/nope", headers={"X-Request-ID": "abc"})
    assert resp.headers["X-Request-ID"] == "abc"


def test_hostile_request_id_is_replaced(app, stream):
    client = app.test_client()
    resp = client.get("/nope", headers={"X-Request-ID": "Bearer abc.def-123"})
    assert "Bearer" not in resp.headers["X-Request-ID"]
    assert len(resp.headers["X-Request-ID"]) == 32
    resp = client.get("/nope", headers={"X-Request-ID": "4111111111111111" + "x" * 80})
    assert len(resp.headers["X-Request-ID"]) == 32


def test_redact_leaves_ordinary_text_alone():
    assert redact("order 12345 created in 87 ms") == "order 12345 created in 87 ms"
