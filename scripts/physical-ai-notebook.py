"""Serve the Physical AI field guide and its private, append-only learning notebook."""
import argparse
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / ".local" / "physical-ai" / "notebook.sqlite3"
API = "/api/physical-ai/notes"
SECTIONS = {"general", "body", "state", "world", "policy", "planning", "control", "training", "evaluation"}
DEPTHS = {"Open", "Overview", "Go deeper", "Skip"}
SCHEMA = """CREATE TABLE IF NOT EXISTS notes
    (id TEXT PRIMARY KEY, saved TEXT, section TEXT, depth TEXT, message TEXT, author TEXT)"""


def entries(db, note=None):
    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute(SCHEMA)
        if note:
            connection.execute(
                "INSERT OR IGNORE INTO notes (id, saved, section, depth, message, author) VALUES (?,?,?,?,?,?)",
                (note["id"], datetime.now(timezone.utc).isoformat(), note["section"],
                 note["depth"], note["message"], note["author"]))
        return [dict(row) for row in connection.execute("SELECT * FROM notes ORDER BY rowid")]


class Handler(SimpleHTTPRequestHandler):
    def allowed_host(self):
        return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

    def json_response(self, code, result):
        data = json.dumps(result, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_head(self):
        if not self.allowed_host():
            return self.send_error(403)
        path = Path(self.translate_path(self.path)).resolve()
        if not path.is_relative_to(ROOT):
            return self.send_error(404)
        parts = path.relative_to(ROOT).parts
        if any(part.startswith(".") for part in parts):
            return self.send_error(404)
        if parts and parts[0] not in {"topics", "tools", "skills", "index.html", "guide.css", "feedback.js", "README.md", "preferences.md", "CODEX.md", "AGENTS.md", "install.sh"}:
            return self.send_error(404)
        return super().send_head()

    def list_directory(self, path):
        return self.send_error(404)

    def do_GET(self):
        if urlsplit(self.path).path != API:
            return super().do_GET()
        if not self.allowed_host():
            return self.send_error(403)
        self.json_response(200, {"notebook": "physical-ai", "entries": entries(self.server.db)})

    def do_POST(self):
        if urlsplit(self.path).path != API:
            return self.send_error(404)
        origin = "http://" + self.headers.get("Host", "")
        if not self.allowed_host() or self.headers.get("Origin") != origin:
            return self.send_error(403)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32768:
                raise ValueError()
            data = json.loads(self.rfile.read(length))
            note = {k: data[k] for k in ("id", "section", "depth", "message")}
            if not all(isinstance(value, str) for value in note.values()):
                raise ValueError()
            UUID(note["id"])
            if note["section"] not in SECTIONS or note["depth"] not in DEPTHS or len(note["message"]) > 5000:
                raise ValueError()
            if note["section"] == "general" and not note["message"].strip():
                raise ValueError()
        except (ValueError, KeyError, TypeError):
            return self.json_response(400, {"error": "Check the section, direction and message."})
        note["author"] = "Learner"
        self.json_response(200, {"notebook": "physical-ai", "entries": entries(self.server.db, note)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8764)
    commands.add_parser("read")
    reply = commands.add_parser("reply")
    reply.add_argument("section", choices=sorted(SECTIONS))
    reply.add_argument("message")
    args = parser.parse_args()
    if args.command == "serve":
        handler = partial(Handler, directory=str(ROOT))
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            server.db = args.db
            print(f"http://127.0.0.1:{server.server_port}/topics/physical-ai/", flush=True)
            server.serve_forever()
    elif args.command == "read":
        print(json.dumps(entries(args.db), indent=2, ensure_ascii=False))
    else:
        if not args.message.strip():
            parser.error("A reply needs a message.")
        entries(args.db, {"id": str(uuid4()), "section": args.section, "message": args.message,
                          "depth": "Open", "author": "Course team"})


if __name__ == "__main__":
    main()
