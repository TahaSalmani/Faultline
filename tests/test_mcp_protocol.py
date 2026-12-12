import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_session(requests: list[str], db: Path) -> tuple[list[dict], str]:
    """Send newline-delimited requests, close stdin, collect stdout lines."""
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "faultline.mcp_server",
            "--corpus",
            str(REPO_ROOT / "corpus"),
            "--db",
            str(db),
        ],
        cwd=REPO_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    payload = "".join(line + "\n" for line in requests)
    stdout, stderr = proc.communicate(payload, timeout=60)
    responses = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    return responses, stderr


class McpProtocolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "index.db"

    def tearDown(self):
        self.tmp.cleanup()

    def test_handshake_tools_and_errors(self):
        requests = [
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "0"},
                    },
                }
            ),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "search_docs",
                        "arguments": {"query": "UnicodeDecodeError cp1252", "k": 3},
                    },
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "read_file_snippet",
                        "arguments": {"path": "../README.md", "start_line": 1},
                    },
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "drop_database", "arguments": {}},
                }
            ),
            json.dumps({"jsonrpc": "2.0", "id": 6, "method": "ping"}),
            "{not json",
        ]

        responses, stderr = run_session(requests, self.db)
        by_id = {response.get("id"): response for response in responses}

        # The server must build its own index when the db is missing.
        self.assertTrue(self.db.exists())

        self.assertEqual(by_id[1]["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(by_id[1]["result"]["serverInfo"]["name"], "faultline")
        self.assertIn("tools", by_id[1]["result"]["capabilities"])

        names = [tool["name"] for tool in by_id[2]["result"]["tools"]]
        self.assertEqual(names, ["search_docs", "read_file_snippet", "run_safe_check"])

        search = by_id[3]["result"]
        self.assertFalse(search["isError"])
        hits = search["structuredContent"]["hits"]
        self.assertTrue(hits)
        self.assertIn("#", hits[0]["citation"])
        self.assertIn("docs/", hits[0]["citation"])

        escape = by_id[4]["result"]
        self.assertTrue(escape["isError"])
        self.assertIn("corpus", escape["content"][0]["text"])

        self.assertEqual(by_id[5]["error"]["code"], -32602)
        self.assertIn("unknown tool", by_id[5]["error"]["message"])

        self.assertEqual(by_id[6]["result"], {})

        parse_errors = [r for r in responses if r.get("id") is None]
        self.assertEqual(len(parse_errors), 1)
        self.assertEqual(parse_errors[0]["error"]["code"], -32700)

        # A notification must not produce a response.
        self.assertNotIn(None, {r.get("id") for r in responses if "result" in r})
        self.assertEqual(len(responses), 7)
        self.assertNotIn("Traceback", stderr)


if __name__ == "__main__":
    unittest.main()
