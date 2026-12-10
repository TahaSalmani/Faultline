import unittest

from docpipe.splitter import split


class SplitterContractTest(unittest.TestCase):
    def test_chunks_cover_entire_text(self):
        text = "abcdefghij" * 20
        chunks = split(text, size=50, overlap=10)
        self.assertTrue(chunks)
        rebuilt = chunks[0] + "".join(chunk[10:] for chunk in chunks[1:])
        self.assertEqual(rebuilt, text)

    def test_short_text_returns_single_chunk(self):
        self.assertEqual(split("hello", 100, 10), ["hello"])

    def test_overlap_is_not_larger_than_size(self):
        chunks = split("x" * 500, size=100, overlap=20)
        self.assertGreater(len(chunks), 1)


class IngestSmokeTest(unittest.TestCase):
    def test_missing_directory_raises(self):
        from docpipe.pipeline import ingest_dir

        with self.assertRaises(FileNotFoundError):
            ingest_dir("does-not-exist", "config.example.json")
