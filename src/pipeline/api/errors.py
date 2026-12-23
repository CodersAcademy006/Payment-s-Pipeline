"""One JSON error body for every failure (#39). Never a stack trace or an HTML page."""

from flask import jsonify, request
from werkzeug.exceptions import BadRequest, HTTPException


def error_response(status, code, message):
    return jsonify({"error": {"code": code, "message": message}}), status


def require_json(*keys):
    """Return the JSON object body, or raise 400 naming the missing keys."""
    data = request.get_json()
    if not isinstance(data, dict):
        raise BadRequest("body must be a JSON object")
    missing = [k for k in keys if k not in data]
    if missing:
        raise BadRequest("missing keys: " + ", ".join(missing))
    return data


def register_error_handlers(app):
    @app.errorhandler(HTTPException)
    def http_error(exc):
        return error_response(exc.code, exc.name.lower().replace(" ", "_"), exc.description)

    @app.errorhandler(Exception)
    def unexpected(exc):
        app.logger.exception("unhandled error", exc_info=exc)
        return error_response(500, "internal_server_error", "internal server error")
