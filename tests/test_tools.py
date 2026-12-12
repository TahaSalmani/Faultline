import tempfile
import unittest
from pathlib import Path

from faultline.index import build_index
from faultline.tools import (
    MAX_SNIPPET_LINES,
    ToolError,
    read_file_snippet,
    resolve_corpus_path,
    run_safe_check,
    search_docs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS = REPO_ROOT / "corpus"


class ToolContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "index.db"
        build_index(CORPUS, cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # -- search_docs ---------------------------------------------------
    def test_search_returns_citable_hits(self):
        data = search_docs(self.db, "database is locked during ingest", 5)
        self.assertTrue(data["hits"])
        for hit in data["hits"]:
            self.assertIn("#", hit["citation"])
            self.assertTrue((CORPUS / hit["path"]).is_file())
            self.assertTrue(hit["anchor"])

    def test_search_rejects_bad_input(self):
        for query, k in (("   ", 5), ("x" * 501, 5), ("lock", 0), ("lock", 21), ("lock", True)):
            with self.subTest(query=query[:10], k=k):
                with self.assertRaises(ToolError):
                    search_docs(self.db, query, k)

    def test_search_requires_an_index(self):
        with self.assertRaises(ToolError) as caught:
            search_docs(Path(self.tmp.name) / "missing.db", "lock", 3)
        self.assertIn("index", str(caught.exception))

    # -- read_file_snippet ---------------------------------------------
    def test_snippet_numbers_lines(self):
        data = read_file_snippet(CORPUS, "docs/README.md", 1, 5)
        self.assertEqual(data["path"], "docs/README.md")
        self.assertEqual(data["start_line"], 1)
        self.assertFalse(data["truncated"])
        self.assertIn("docpipe", data["text"])
        self.assertTrue(data["text"].splitlines()[0].lstrip().startswith("1  "))

    def test_snippet_accepts_windows_separators(self):
        data = read_file_snippet(CORPUS, r"docs\README.md", 1, 3)
        self.assertEqual(data["path"], "docs/README.md")

    def test_snippet_caps_the_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "big.txt").write_text(
                "\n".join(f"line {number}" for number in range(1, 301)),
                encoding="utf-8",
            )
            data = read_file_snippet(root, "big.txt", 1, 300)
        self.assertTrue(data["truncated"])
        self.assertEqual(data["end_line"], MAX_SNIPPET_LINES)

    def test_snippet_rejects_escapes(self):
        for path in (
            "../evals/dev/inc-001-encoding.yaml",
            "docs/../../README.md",
            "/etc/passwd",
            "C:\\Windows\\win.ini",
            "docs/missing.md",
        ):
            with self.subTest(path=path):
                with self.assertRaises(ToolError):
                    read_file_snippet(CORPUS, path, 1, 5)

    def test_resolve_rejects_directories(self):
        with self.assertRaises(ToolError):
            resolve_corpus_path(CORPUS, "docs")

    # -- run_safe_check -------------------------------------------------
    def test_unknown_check_is_rejected(self):
        with self.assertRaises(ToolError) as caught:
            run_safe_check(CORPUS, "rm -rf /")
        self.assertIn("docpipe-tests", str(caught.exception))

    def test_check_reports_real_failure_without_touching_corpus(self):
        db_before = (CORPUS / "repo" / "docpipe.db").exists()
        result = run_safe_check(CORPUS, "docpipe-ingest-minimal")
        self.assertEqual(result["exit_code"], 1)
        self.assertFalse(result["timed_out"])
        self.assertIn("chunk_size", result["stderr"])
        self.assertIn("<workdir>", result["stderr"])
        self.assertNotIn(str(REPO_ROOT), result["stderr"])
        self.assertEqual((CORPUS / "repo" / "docpipe.db").exists(), db_before)

    def test_check_success_path(self):
        result = run_safe_check(CORPUS, "docpipe-ingest-full")
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("ingested", result["stdout"])


if __name__ == "__main__":
    unittest.main()
