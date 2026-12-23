import pytest

from pipeline.app import create_app

BASE = {"SECRET_KEY": "test", "SQLALCHEMY_DATABASE_URI": "sqlite://"}


@pytest.mark.parametrize(
    "extra",
    [
        {"ALLOW_LIVE": True},
        {"PROVIDER_API_KEY": "rzp_live_abc123"},
        {"PROVIDER_API_KEY": "sk_live_abc123"},
        {"PROVIDER_BASE_URL": "https://api.stripe.com"},
        {"PROVIDER_BASE_URL": "https://localhost.evil.com"},
    ],
)
def test_guard_refuses_live_config(extra):
    with pytest.raises(RuntimeError):
        create_app({**BASE, **extra})


def test_guard_accepts_sandbox_config():
    create_app(
        {
            **BASE,
            "PROVIDER_API_KEY": "rzp_test_abc",
            "PROVIDER_BASE_URL": "https://sandbox.cashfree.com/pg",
        }
    )


def test_database_url_required():
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        create_app({"SECRET_KEY": "test", "SQLALCHEMY_DATABASE_URI": None})


@pytest.mark.parametrize("scheme", ["postgres://", "postgresql://"])
def test_postgres_url_normalised_to_psycopg(scheme):
    app = create_app({**BASE, "SQLALCHEMY_DATABASE_URI": scheme + "u:p@localhost/db"})
    assert app.config["SQLALCHEMY_DATABASE_URI"] == "postgresql+psycopg://u:p@localhost/db"


def assert_json_error(resp, status):
    assert resp.status_code == status
    assert resp.is_json
    assert set(resp.get_json()["error"]) == {"code", "message"}


def test_malformed_json_is_400(client):
    resp = client.post("/auth/register", data="{nope", content_type="application/json")
    assert_json_error(resp, 400)


def test_missing_keys_is_400(client):
    resp = client.post("/auth/register", json={"username": "alice"})
    assert_json_error(resp, 400)
    assert "email" in resp.get_json()["error"]["message"]


def test_non_object_body_is_400(client):
    assert_json_error(client.post("/auth/register", json=[1, 2]), 400)


def test_wrong_content_type_is_415(client):
    assert_json_error(client.post("/auth/register", data="x", content_type="text/plain"), 415)


def test_unknown_route_is_404(client):
    assert_json_error(client.get("/nope"), 404)


def test_wrong_method_is_405(client):
    resp = client.get("/payment/process")
    assert_json_error(resp, 405)
    assert "POST" in resp.headers["Allow"]


def test_oversized_body_is_413(client):
    big = "x" * (64 * 1024 + 1)
    assert_json_error(client.post("/auth/register", json={"username": big}), 413)


def test_unexpected_error_hides_stack_trace(app):
    @app.route("/boom")
    def boom():
        raise ValueError("secret detail")

    app.config["PROPAGATE_EXCEPTIONS"] = False
    resp = app.test_client().get("/boom")
    assert_json_error(resp, 500)
    assert "secret detail" not in resp.get_data(as_text=True)


def test_payment_process_fails_closed(client):
    resp = client.post("/payment/process", json={"amount": 100, "user_id": 1})
    assert_json_error(resp, 501)


def test_login_fails_closed(client):
    assert_json_error(client.post("/auth/login", json={"email": "a@b.co", "password": "x"}), 501)


def test_mail_relay_route_is_gone(client):
    assert_json_error(client.post("/notifications/send_email", json={}), 404)
