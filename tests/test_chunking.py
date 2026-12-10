import unittest

from faultline.chunking import (
    Chunk,
    chunk_code,
    chunk_markdown,
    detect_status,
    slug,
)


SAMPLE = """# ADR-0009: Example

Status: current.

## Context

We need a stable citation format.

## Fix

Use the heading slug.

```python
print("keep code fences whole")
```
"""


class SlugTest(unittest.TestCase):
    def test_basic_slugs(self):
        self.assertEqual(slug("## Fix"), "fix")
        self.assertEqual(slug("Immediate mitigation"), "immediate-mitigation")
        self.assertEqual(slug("Do not"), "do-not")
        self.assertEqual(slug("**Status** and `code`"), "status-and-code")


class MarkdownChunkTest(unittest.TestCase):
    def test_one_chunk_per_heading(self):
        chunks = chunk_markdown("docs/example.md", SAMPLE, "current")
        anchors = [chunk.anchor for chunk in chunks]
        self.assertEqual(
            anchors, ["adr-0009-example", "context", "fix"]
        )

    def test_chunks_are_citable(self):
        chunks = chunk_markdown("docs/example.md", SAMPLE, "current")
        self.assertIn(
            "docs/example.md#fix", [chunk.citation for chunk in chunks]
        )

    def test_body_stays_with_its_heading(self):
        chunks = chunk_markdown("docs/example.md", SAMPLE, "current")
        fix = next(chunk for chunk in chunks if chunk.anchor == "fix")
        self.assertIn("stable citation format", chunks[1].text)
        self.assertIn("keep code fences whole", fix.text)

    def test_line_numbers_are_one_based(self):
        chunks = chunk_markdown("docs/example.md", SAMPLE, "current")
        self.assertEqual(chunks[0].start_line, 1)


class StatusTest(unittest.TestCase):
    def test_superseded_is_detected(self):
        text = "# Runbook\n\nStatus: superseded on 2026-10-19.\n"
        self.assertEqual(detect_status(text), "superseded")

    def test_accepted_with_pending_work_stays_current(self):
        text = (
            "# ADR\n\nStatus: accepted (2026-07-22), **not implemented yet**.\n"
        )
        self.assertEqual(detect_status(text), "current")

    def test_proposed_is_detected(self):
        text = "# ADR\n\nStatus: **proposed** (2026-10-30). Not implemented.\n"
        self.assertEqual(detect_status(text), "proposed")


class CodeChunkTest(unittest.TestCase):
    def test_windows_cover_every_line(self):
        text = "\n".join(f"line {number}" for number in range(1, 101))
        chunks = chunk_code("repo/module.py", text)
        covered = set()
        for chunk in chunks:
            covered.update(range(chunk.start_line, chunk.end_line + 1))
        self.assertEqual(covered, set(range(1, 101)))

    def test_citation_shape(self):
        chunks = chunk_code("repo/module.py", "x = 1\n")
        self.assertIsInstance(chunks[0], Chunk)
        self.assertRegex(chunks[0].citation, r"^repo/module\.py#L\d+-\d+$")


if __name__ == "__main__":
    unittest.main()
