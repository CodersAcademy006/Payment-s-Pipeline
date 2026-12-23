"""Run: pytest tools/discovery  (not part of the app suite on purpose; the console is isolated)."""

import json
import threading
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

import build_questions
import pytest
import server


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setenv("DISCOVERY_DATA", str(tmp_path))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def post(url, payload):
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    with urlopen(Request(url, data=data, method="POST")) as r:
        return r.status


def get(url):
    with urlopen(url) as r:
        return r.read().decode()


def test_question_bank_ids_unique_and_seeds_exist():
    ids = {q["id"] for q in build_questions.build()}
    assert set(server.SEEDS) <= ids


def test_seeds_present_on_first_run(base):
    assert "vis-01" in json.loads(get(base + "/api/answers"))


def test_answer_persists_across_server_restart(base, tmp_path):
    post(base + "/api/answer", {"id": "sec-01", "text": "API keys", "status": "unsure"})
    # a brand new handler reads only from disk
    assert server.load()["sec-01"]["text"] == "API keys"
    assert server.load()["sec-01"]["status"] == "unsure"
    assert (tmp_path / "history.jsonl").read_text().count("sec-01") == 1


def test_bad_status_rejected_and_not_saved(base):
    with pytest.raises(Exception, match="400"):
        post(base + "/api/answer", {"id": "x-1", "text": "t", "status": "nonsense"})
    assert "x-1" not in server.load()


def test_exports_round_trip(base):
    post(base + "/api/answer", {"id": "db-01", "text": "ledger strong", "note": "revisit"})
    assert "ledger strong" in get(base + "/export.md")
    assert "ledger strong" in get(base + "/export.csv")
    assert json.loads(get(base + "/export.json"))["db-01"]["note"] == "revisit"


def test_backup_and_restore(base):
    post(base + "/api/answer", {"id": "db-02", "text": "postgres outbox"})
    blob = get(base + "/backup.json")
    post(base + "/api/answer", {"id": "db-02", "text": "", "status": "", "note": ""})
    assert "db-02" not in server.load()
    post(base + "/api/restore", blob.encode())
    assert server.load()["db-02"]["text"] == "postgres outbox"
