"""Payments discovery console. python3 tools/discovery/server.py -> http://127.0.0.1:8771

Isolated from src/pipeline. Stdlib only, no telemetry, binds 127.0.0.1.
data/answers.json = latest state per question id; data/history.jsonl = every save, append-only.
Question ids are stable strings; new questions are only appended.
"""

import csv
import io
import json
import os
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
STATUSES = {"", "park", "unsure", "research", "contradiction"}
# Answers already given in the earlier grilling session (2026-12-19/20).
SEEDS = {
    "vis-01": "Portfolio (A) and learning (B), sandbox only.",
    "dom-01": "Both merchant checkout and wallet/P2P on one ledger kernel.",
    "dom-02": "Kernel first, then merchant checkout, then wallet as a slice inside the plan.",
    "led-02": "Multi-currency with FX, integer minor units.",
    "led-03": "Fixture rates first, live feed later behind the same interface.",
}


def data_dir():
    d = os.environ.get("DISCOVERY_DATA") or os.path.join(HERE, "data")
    os.makedirs(d, exist_ok=True)
    return d


def path(name):
    return os.path.join(data_dir(), name)


def questions():
    with open(os.path.join(HERE, "questions.json")) as f:
        return json.load(f)


def load():
    try:
        with open(path("answers.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        return {k: {"text": v, "status": "", "note": "", "t": now} for k, v in SEEDS.items()}


def write(answers):
    fd, tmp = tempfile.mkstemp(dir=data_dir())
    with os.fdopen(fd, "w") as f:
        json.dump(answers, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path("answers.json"))


def save(qid, text, status, note):
    if status not in STATUSES:
        raise ValueError("bad status")
    a = load()
    if text.strip() or status or note.strip():
        a[qid] = {
            "text": text,
            "status": status,
            "note": note,
            "t": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    else:
        a.pop(qid, None)
    write(a)
    rec = {"id": qid, "text": text, "status": status, "note": note, "t": time.time()}
    with open(path("history.jsonl"), "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def export_md():
    a, cur, out = load(), None, ["# Payments discovery answers\n"]
    for q in questions():
        if q["cat"] != cur:
            cur = q["cat"]
            out.append(f"\n## {cur}\n")
        r = a.get(q["id"], {})
        tag = f" [{r['status'].upper()}]" if r.get("status") else ""
        out.append(f"**{q['id']}** {q['q']}{tag}\n\n> {r.get('text') or '(unanswered)'}\n")
        if r.get("note"):
            out.append(f"Note: {r['note']}\n")
    return "\n".join(out)


def export_csv():
    a, buf = load(), io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "category", "question", "status", "answer", "note", "saved"])
    for q in questions():
        r = a.get(q["id"], {})
        row = [r.get("status", ""), r.get("text", ""), r.get("note", ""), r.get("t", "")]
        w.writerow([q["id"], q["cat"], q["q"], *row])
    return buf.getvalue()


def backup():
    try:
        with open(path("history.jsonl")) as f:
            history = [json.loads(line) for line in f if line.strip()]
    except OSError:
        history = []
    return json.dumps({"answers": load(), "history": history}, ensure_ascii=False, indent=1)


def restore(blob):
    d = json.loads(blob)
    write(d["answers"])
    with open(path("history.jsonl"), "w") as f:
        for rec in d.get("history", []):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json", extra=None):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif self.path == "/api/questions":
            self._send(200, json.dumps(questions()))
        elif self.path == "/api/answers":
            self._send(200, json.dumps(load()))
        elif self.path == "/export.md":
            self._send(200, export_md(), "text/markdown; charset=utf-8")
        elif self.path == "/export.csv":
            self._send(200, export_csv(), "text/csv; charset=utf-8")
        elif self.path == "/export.json":
            self._send(200, json.dumps(load(), indent=1))
        elif self.path == "/backup.json":
            h = {"Content-Disposition": "attachment; filename=discovery-backup.json"}
            self._send(200, backup(), extra=h)
        else:
            self._send(404, "{}")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        try:
            if self.path == "/api/answer":
                d = json.loads(body)
                save(str(d["id"]), str(d.get("text", "")), d.get("status", ""), d.get("note", ""))
            elif self.path == "/api/restore":
                restore(body)
            else:
                return self._send(404, "{}")
        except (KeyError, ValueError):
            return self._send(400, json.dumps({"ok": False}))
        self._send(200, json.dumps({"ok": True}))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("http://127.0.0.1:8771")
    ThreadingHTTPServer(("127.0.0.1", 8771), H).serve_forever()
