"""JSON logs with request IDs and redaction (#44). Redaction runs on every value before output."""

import json
import logging
import re
import uuid

from flask import g, has_request_context, request

SENSITIVE_KEYS = re.compile(r"password|passwd|secret|token|api[_-]?key|authorization|cvv|pan", re.I)
PAN = re.compile(r"\b(?:\d[ -]?){13,19}\b")
BEARER = re.compile(r"(?i)\bbearer\s+[\w.~+/=-]+")
KEY_VALUE = re.compile(
    r"""(?ix)(["']?(?:password|passwd|secret|token|api[_-]?key|authorization|cvv)["']?\s*[:=]\s*)
        ("[^"]*"|'[^']*'|[^\s,;&}]+)"""
)
REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime"}


def redact(text: str) -> str:
    text = BEARER.sub("Bearer [REDACTED]", text)
    text = KEY_VALUE.sub(r"\1[REDACTED]", text)
    return PAN.sub("[REDACTED_PAN]", text)


def _clean(key, value):
    return "[REDACTED]" if SENSITIVE_KEYS.search(key) else redact(str(value))


class JsonFormatter(logging.Formatter):
    def format(self, record):
        out = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": redact(record.getMessage()),
        }
        if has_request_context():
            out["request_id"] = g.get("request_id")
        for key, value in vars(record).items():
            if key not in STANDARD:
                out[key] = _clean(key, value)
        if record.exc_info:
            out["error_class"] = record.exc_info[0].__name__
            out["exception"] = redact(self.formatException(record.exc_info))
        return json.dumps(out)


def init_logging(app, stream=None):
    root = logging.getLogger()
    for h in [h for h in root.handlers if getattr(h, "_pipeline", False)]:
        root.removeHandler(h)
    handler = logging.StreamHandler(stream)
    handler._pipeline = True
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(logging.INFO)

    @app.before_request
    def _request_id():
        incoming = request.headers.get("X-Request-ID", "")
        # Untrusted header: accept only a short safe token, otherwise mint our own.
        g.request_id = incoming if REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex

    @app.after_request
    def _echo_request_id(resp):
        resp.headers["X-Request-ID"] = g.get("request_id", "")
        return resp
