import tempfile
import unittest
from pathlib import Path

from faultline.evallib import evaluate, load_cases
from faultline.index import build_index
from faultline.retrieval import search

REPO_ROOT = Path(__file__).resolve().parents[1]


class RetrievalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "index.db"
        cls.count = build_index(REPO_ROOT / "corpus", cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def citations(self, query, k=5):
        return [hit.citation for hit in search(self.db, query, k)]

    def test_index_is_not_empty(self):
        self.assertGreater(self.count, 20)

    def test_decode_error_finds_encoding_runbook(self):
        query = (
            "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe9 "
            "in position 3: invalid continuation byte"
        )
        self.assertIn("docs/runbooks/encoding.md", " ".join(self.citations(query)))

    def test_lock_finds_db_runbook(self):
        query = "sqlite3.OperationalError: database is locked during ingest"
        self.assertIn("docs/runbooks/db-locked.md", " ".join(self.citations(query)))

    def test_sqlite_question_finds_adr(self):
        query = "Why does docpipe use SQLite instead of Postgres?"
        self.assertIn(
            "docs/adr/0001-sqlite.md", " ".join(self.citations(query))
        )

    def test_citations_point_at_real_headings(self):
        for hit in search(self.db, "chunk overlap and tail of the document", 5):
            path, _, anchor = hit.citation.partition("#")
            self.assertTrue((REPO_ROOT / "corpus" / path).is_file())
            self.assertTrue(anchor)

    def test_superseded_doc_is_never_evidence(self):
        query = 'the runbook says to just set "encoding": "latin-1" and rerun'
        hits = search(self.db, query, 8)
        self.assertNotIn(
            "docs/runbooks/encoding-quickfix.md",
            " ".join(hit.citation for hit in hits),
        )
        self.assertTrue(any(hit.status != "superseded" for hit in hits))
        self.assertIn("docs/runbooks/encoding.md", " ".join(h.citation for h in hits))

    def test_dev_cases_all_load(self):
        cases = load_cases(REPO_ROOT / "evals" / "dev")
        self.assertEqual(len(cases), 20)

    def test_retrieval_eval_runs(self):
        cases = load_cases(REPO_ROOT / "evals" / "dev")
        report = evaluate(cases, self.db, 5, "dev")
        self.assertEqual(report["evidence_cases"], 17)
        self.assertGreaterEqual(report["recall@k"], 0.7)


if __name__ == "__main__":
    unittest.main()
