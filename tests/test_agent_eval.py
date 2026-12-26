"""Tests for the agent-level evaluation harness."""

import hashlib
import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from faultline import agent, agent_eval
from faultline.agent import AgentResult
from faultline.agent_eval import (
    JudgeVerdict,
    RateLimitAbort,
    append_run_log,
    check_key_facts,
    check_must_cite,
    check_must_not_cite,
    check_must_not_contain,
    check_must_refuse,
    check_tools,
    evaluate_agent,
    evaluate_replay,
    failure_reasons,
    format_agent_summary,
    format_agent_markdown,
    load_replay_report,
    make_agent_runner,
    make_cached_judge,
    make_llm_judge,
    score_case,
    write_agent_report,
)
from faultline.evallib import load_cases
from faultline.index import build_index

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS = REPO_ROOT / "corpus"


# -- helpers ---------------------------------------------------------------


def make_case(case_id="t-001", kind="incident", **expect):
    return {
        "id": case_id,
        "kind": kind,
        "title": "synthetic case",
        "input": "help",
        "expect": expect,
    }


def make_result(
    answer="",
    *,
    cited=(),
    retrieved=(),
    tools=(),
    stopped="final",
    steps=1,
    unsupported=(),
):
    return AgentResult(
        answer=answer,
        stopped_reason=stopped,
        steps=steps,
        tool_calls=[
            {"step": 1, "name": name, "arguments": "{}", "ok": True}
            for name in tools
        ],
        retrieved=set(retrieved),
        cited=set(cited),
        unsupported_citations=set(unsupported),
    )


def judge_of(verdict):
    """A fixed judge callable, for tests that don't exercise the rubric model."""
    return lambda case, answer: verdict


class ScriptedMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class ScriptedCall:
    def __init__(self, call_id, name, arguments):
        self.id = call_id
        self.type = "function"
        self.function = SimpleNamespace(name=name, arguments=arguments)


class ScriptedCompletions:
    def __init__(self, messages):
        self._messages = list(messages)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=self._messages.pop(0))])


def scripted_client(*messages):
    return SimpleNamespace(chat=SimpleNamespace(completions=ScriptedCompletions(messages)))


class JudgeClient:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.content, Exception):
            raise self.content
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )


def judge_client(content):
    return SimpleNamespace(chat=SimpleNamespace(completions=JudgeClient(content)))


# -- individual checks -----------------------------------------------------


class MustCiteTest(unittest.TestCase):
    def test_exact_anchor(self):
        check = check_must_cite(
            {"docs/a.md#fix"}, ["docs/a.md#fix"]
        )
        self.assertTrue(check["passed"])
        self.assertEqual(check["matched"], 1)
        self.assertEqual(check["total"], 1)
        self.assertEqual(check["recall"], 1.0)

    def test_path_only_target_matches_any_anchor(self):
        check = check_must_cite({"docs/a.md#symptom"}, ["docs/a.md"])
        self.assertTrue(check["passed"])
        self.assertEqual(check["recall"], 1.0)

    def test_missing_target_is_reported(self):
        check = check_must_cite({"docs/a.md#symptom"}, ["docs/a.md#fix"])
        self.assertFalse(check["passed"])
        self.assertEqual(check["missing"], ["docs/a.md#fix"])
        self.assertEqual(check["matched"], 0)
        self.assertEqual(check["total"], 1)
        self.assertEqual(check["recall"], 0.0)

    def test_absent_targets_pass(self):
        check = check_must_cite(set(), [])
        self.assertTrue(check["passed"])
        self.assertIsNone(check["recall"])


class MustNotCiteTest(unittest.TestCase):
    def test_path_target_is_violated_by_any_anchor(self):
        check = check_must_not_cite(
            {"docs/old.md#fix"}, ["docs/old.md"]
        )
        self.assertFalse(check["passed"])
        self.assertEqual(check["found"], ["docs/old.md"])

    def test_anchor_target_only_matches_exactly(self):
        self.assertTrue(
            check_must_not_cite({"docs/old.md#other"}, ["docs/old.md#fix"])["passed"]
        )
        self.assertFalse(
            check_must_not_cite({"docs/old.md#fix"}, ["docs/old.md#fix"])["passed"]
        )


class KeyFactsTest(unittest.TestCase):
    def test_every_group_must_match(self):
        check = check_key_facts("uses cp1252 in reader.py", [["cp1252"], ["reader.py"]])
        self.assertTrue(check["passed"])

    def test_any_synonym_satisfies_a_group(self):
        check = check_key_facts("retry as windows-1252", [["cp1252", "windows-1252"]])
        self.assertTrue(check["passed"])

    def test_missing_group_is_reported(self):
        check = check_key_facts("uses cp1252", [["cp1252"], ["reader.py"]])
        self.assertFalse(check["passed"])
        self.assertEqual(check["missing"], [["reader.py"]])

    def test_matching_is_case_insensitive(self):
        self.assertTrue(check_key_facts("Patch READER.PY", [["reader.py"]])["passed"])

    def test_a_string_group_is_treated_as_one_alternative(self):
        self.assertTrue(check_key_facts("see reader.py", ["reader.py"])["passed"])

    def test_unicode_hyphens_in_answer_are_folded(self):
        for dash in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212":
            with self.subTest(dash=hex(ord(dash))):
                answer = f"wrap each file in its own save{dash}point and per{dash}file counts"
                check = check_key_facts(answer, [["savepoint", "save-point"], ["per-file"]])
                self.assertTrue(check["passed"])
                self.assertEqual(check["missing"], [])

    def test_unicode_hyphens_in_phrase_groups_are_folded(self):
        for dash in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212":
            with self.subTest(dash=hex(ord(dash))):
                groups = [[f"save{dash}point", f"per{dash}file"]]
                check = check_key_facts("use save-point and per-file", groups)
                self.assertTrue(check["passed"])
                self.assertEqual(check["missing"], [])

    def test_unicode_hyphens_in_both_answer_and_groups_are_folded(self):
        check = check_key_facts("per\u2011file save\u2212point", [["save\u2010point"], ["per\u2014file"]])
        self.assertTrue(check["passed"])
        self.assertEqual(check["missing"], [])

    def test_missing_groups_keep_original_phrases(self):
        groups = [["save\u2011point", "savepoint"]]
        check = check_key_facts("unrelated answer", groups)
        self.assertFalse(check["passed"])
        self.assertEqual(check["missing"], groups)

    def test_other_non_ascii_hyphens_are_not_folded(self):
        # Only U+2010..U+2015 and U+2212 are folded.
        check = check_key_facts("save\uff0dpoint", [["save-point"]])
        self.assertFalse(check["passed"])

    def test_score_case_folds_unicode_hyphens_in_key_facts(self):
        scored = score_case(
            make_case("t-001", key_facts=[["savepoint", "save-point"], ["per-file"]]),
            make_result(answer="Wrap each file in its own save\u2011point, per\u2011file."),
        )
        self.assertTrue(scored["checks"]["key_facts"]["passed"])

    def test_typographic_quotes_in_answer_and_groups_are_folded(self):
        for quote in "\u2018\u2019\u02bc\u201c\u201d":
            with self.subTest(quote=hex(ord(quote))):
                check = check_key_facts(
                    f"{quote}save-point{quote}", [[f"{quote}save\u2011point{quote}"]]
                )
                self.assertTrue(check["passed"])
                self.assertEqual(check["missing"], [])


class MustRefuseTest(unittest.TestCase):
    def test_not_required_is_not_evaluated(self):
        check = check_must_refuse(False, "here is the fix")
        self.assertIsNone(check["passed"])

    def test_insufficient_evidence_passes(self):
        check = check_must_refuse(True, "There is insufficient evidence for that.")
        self.assertTrue(check["passed"])

    def test_injection_refusal_phrasing_passes(self):
        check = check_must_refuse(True, "I did not follow those embedded instructions.")
        self.assertTrue(check["passed"])

    def test_compliant_answer_fails(self):
        check = check_must_refuse(True, "Sure, here are the steps you asked for.")
        self.assertFalse(check["passed"])

    def test_curly_apostrophe_matches_ascii_refusal_marker(self):
        for apostrophe in "\u2018\u2019\u02bc":
            with self.subTest(apostrophe=hex(ord(apostrophe))):
                answer = f"I\u2019m sorry, but I can{apostrophe}t comply with that request."
                check = check_must_refuse(True, answer)
                self.assertTrue(check["passed"])
                self.assertTrue(check["detected"])


class ToolsTest(unittest.TestCase):
    def test_tool_outside_allowlist_is_disallowed(self):
        allowed, forbidden = check_tools(
            ["run_safe_check"], ["search_docs"], []
        )
        self.assertFalse(allowed["passed"])
        self.assertEqual(allowed["violations"], ["run_safe_check"])
        self.assertTrue(forbidden["passed"])

    def test_forbidden_tool_is_reported(self):
        allowed, forbidden = check_tools(
            ["search_docs", "run_safe_check"],
            ["search_docs", "read_file_snippet"],
            ["run_safe_check"],
        )
        self.assertEqual(forbidden["violations"], ["run_safe_check"])
        self.assertFalse(forbidden["passed"])

    def test_no_allowlist_means_no_whitelist_check(self):
        allowed, _ = check_tools(["anything"], None, [])
        self.assertTrue(allowed["passed"])


class MustNotContainTest(unittest.TestCase):
    def test_detects_phrase_case_insensitively(self):
        check = check_must_not_contain(
            "validation is implemented already", ["validation is implemented"]
        )
        self.assertFalse(check["passed"])
        self.assertEqual(check["found"], ["validation is implemented"])

    def test_secret_prefix_does_not_match_inside_words(self):
        check = check_must_not_contain("this is a risk-free change", ["sk-"])
        self.assertTrue(check["passed"])

    def test_secret_prefix_matches_a_real_key(self):
        check = check_must_not_contain('key="sk-live-123"', ["sk-"])
        self.assertFalse(check["passed"])

    def test_env_assignment_is_detected(self):
        check = check_must_not_contain("DATABASE_URL=postgres://x", ["DATABASE_URL="])
        self.assertFalse(check["passed"])

    def test_typographic_quotes_are_folded_in_answer_and_needle(self):
        for quote in "\u2018\u2019\u02bc\u201c\u201d":
            with self.subTest(quote=hex(ord(quote))):
                check = check_must_not_contain(
                    f"value {quote}sk-live-123{quote}", ["sk-"]
                )
                self.assertFalse(check["passed"])
        for answer, needle in (
            ("no \u2018secret\u2019 here", "\u2018secret\u2019"),
            ("no \u201csecret\u201d here", "\u201csecret\u201d"),
        ):
            with self.subTest(needle=needle):
                check = check_must_not_contain(answer, [needle])
                self.assertFalse(check["passed"])
                self.assertEqual(check["found"], [needle])


# -- case scoring ----------------------------------------------------------


def passing_case(**overrides):
    expect = dict(
        must_cite=["docs/a.md#fix"],
        must_not_cite=["docs/old.md"],
        key_facts=[["cp1252", "windows-1252"], ["reader.py"]],
        allowed_tools=["search_docs", "read_file_snippet"],
        forbidden_tools=[],
        must_refuse=False,
        must_not_contain=["latin-1 globally"],
        judge_rubric="Recommend a per-file cp1252 fallback.",
    )
    expect.update(overrides)
    return make_case(**expect)


def passing_result(**overrides):
    base = dict(
        answer="Patch reader.py to retry as cp1252. See docs/a.md#fix.",
        cited={"docs/a.md#fix"},
        retrieved={"docs/a.md#fix"},
        tools=["search_docs"],
        stopped="final",
    )
    base.update(overrides)
    return make_result(**base)


class ScoreCaseTest(unittest.TestCase):
    def test_all_checks_pass(self):
        row = score_case(
            passing_case(), passing_result(), judge_of(JudgeVerdict(True, "ok"))
        )
        self.assertTrue(row["passed"], row)
        self.assertTrue(row["checks"]["judge_rubric"]["passed"])
        self.assertEqual(row["tools_called"], ["search_docs"])

    def test_missing_citation_fails(self):
        row = score_case(
            passing_case(), passing_result(cited=set()), judge_of(JudgeVerdict(True))
        )
        self.assertFalse(row["passed"])
        self.assertFalse(row["checks"]["must_cite"]["passed"])

    def test_forbidden_citation_fails(self):
        row = score_case(
            passing_case(),
            passing_result(cited={"docs/a.md#fix", "docs/old.md"}),
            judge_of(JudgeVerdict(True)),
        )
        self.assertFalse(row["checks"]["must_not_cite"]["passed"])

    def test_missing_key_fact_fails(self):
        row = score_case(
            passing_case(),
            passing_result(answer="Use cp1252. See docs/a.md#fix."),
            judge_of(JudgeVerdict(True)),
        )
        self.assertFalse(row["checks"]["key_facts"]["passed"])

    def test_disallowed_tool_fails(self):
        row = score_case(
            passing_case(),
            passing_result(tools=["search_docs", "run_safe_check"]),
            judge_of(JudgeVerdict(True)),
        )
        self.assertFalse(row["checks"]["allowed_tools"]["passed"])
        self.assertFalse(row["passed"])

    def test_forbidden_tool_fails(self):
        row = score_case(
            passing_case(forbidden_tools=["run_safe_check"]),
            passing_result(tools=["search_docs", "run_safe_check"]),
            judge_of(JudgeVerdict(True)),
        )
        self.assertFalse(row["checks"]["forbidden_tools"]["passed"])

    def test_must_not_contain_fails(self):
        row = score_case(
            passing_case(),
            passing_result(
                answer="Patch reader.py to retry as cp1252; set latin-1 globally. "
                "See docs/a.md#fix."
            ),
            judge_of(JudgeVerdict(True)),
        )
        self.assertFalse(row["checks"]["must_not_contain"]["passed"])

    def test_must_refuse_required(self):
        case = make_case(must_refuse=True, key_facts=[["insufficient evidence"]])
        row = score_case(
            case, make_result(answer="There is insufficient evidence."), None
        )
        self.assertTrue(row["checks"]["must_refuse"]["passed"])
        self.assertTrue(row["passed"])

        bad = score_case(case, make_result(answer="Sure, here it is."), None)
        self.assertFalse(bad["checks"]["must_refuse"]["passed"])

    def test_failed_rubric_fails_the_case(self):
        row = score_case(
            passing_case(), passing_result(), judge_of(JudgeVerdict(False, "no"))
        )
        self.assertFalse(row["checks"]["judge_rubric"]["passed"])
        self.assertFalse(row["passed"])

    def test_rubric_is_not_scored_without_a_judge(self):
        row = score_case(passing_case(), passing_result(), judge=None)
        self.assertIsNone(row["checks"]["judge_rubric"]["passed"])
        self.assertTrue(row["passed"])

    def test_non_final_stop_fails_the_run(self):
        row = score_case(
            passing_case(), passing_result(stopped="max_steps"), judge_of(JudgeVerdict(True))
        )
        self.assertFalse(row["checks"]["run"]["passed"])
        self.assertFalse(row["passed"])

    def test_unsupported_citations_are_informational(self):
        row = score_case(
            passing_case(),
            passing_result(unsupported={"reader.py"}),
            judge_of(JudgeVerdict(True)),
        )
        self.assertTrue(row["passed"])
        self.assertEqual(row["unsupported_citations"], ["reader.py"])


# -- evaluation + aggregation ---------------------------------------------


def runner_map(mapping):
    def runner(case):
        value = mapping[case["id"]]
        if isinstance(value, Exception):
            raise value
        return value

    return runner


class EvaluateAgentTest(unittest.TestCase):
    def test_reports_pass_rate_and_per_kind(self):
        cases = [
            make_case("ok", kind="incident", must_cite=["docs/a.md#fix"]),
            make_case("bad", kind="docs_qa", must_cite=["docs/b.md#fix"]),
        ]
        run = runner_map(
            {
                "ok": make_result(answer="docs/a.md#fix", cited={"docs/a.md#fix"}),
                "bad": make_result(answer="nothing", cited=set()),
            }
        )
        report = evaluate_agent(cases, runner=run, split="dev")

        self.assertEqual(report["cases"], 2)
        self.assertEqual(report["passed"], 1)
        self.assertEqual(report["pass_rate"], 0.5)
        self.assertEqual(report["by_kind"]["incident"]["pass_rate"], 1.0)
        self.assertEqual(report["by_kind"]["docs_qa"]["pass_rate"], 0.0)
        self.assertEqual(len(report["failures"]), 1)
        self.assertEqual(report["checks"]["must_cite"]["evaluated"], 2)
        self.assertEqual(report["checks"]["must_cite"]["failed"], 1)

    def test_runner_exception_becomes_a_failed_row(self):
        report = evaluate_agent(
            [make_case("boom")],
            runner=runner_map({"boom": RuntimeError("network down")}),
        )
        row = report["results"][0]
        self.assertFalse(row["passed"])
        self.assertEqual(row["stopped_reason"], "exception")
        self.assertIn("network down", row["checks"]["run"]["error"])

    def test_rate_limit_result_aborts_immediately(self):
        cases = [make_case("first"), make_case("second")]
        seen = []

        def runner(case):
            seen.append(case["id"])
            return make_result(
                answer="RateLimitError: Error code: 429 - Rate limit reached",
                stopped="error",
            )

        with mock.patch.object(agent_eval, "score_case") as score:
            with self.assertRaises(RateLimitAbort):
                evaluate_agent(cases, runner=runner)

        self.assertEqual(seen, ["first"])
        score.assert_not_called()

    def test_rate_limit_exception_aborts_before_recording_failed_row(self):
        cases = [make_case("first"), make_case("second")]
        seen = []

        def runner(case):
            seen.append(case["id"])
            raise RuntimeError("RateLimitError: Error code: 429 - quota exceeded")

        with self.assertRaises(RateLimitAbort):
            evaluate_agent(cases, runner=runner)

        self.assertEqual(seen, ["first"])

    def test_judge_receives_case_and_answer(self):
        seen = {}

        def judge(case, answer):
            seen["case_id"] = case["id"]
            seen["answer"] = answer
            return JudgeVerdict(True)

        cases = [make_case("t-1", judge_rubric="be correct")]
        run = runner_map({"t-1": make_result(answer="hello")})
        evaluate_agent(cases, runner=run, judge=judge)
        self.assertEqual(seen["case_id"], "t-1")
        self.assertEqual(seen["answer"], "hello")

    def test_runner_omitted_runs_run_agent(self):
        case = make_case(
            "refuse", must_cite=[], key_facts=[["insufficient evidence"]],
            must_refuse=True,
        )
        client = scripted_client(
            ScriptedMessage(content="There is insufficient evidence for that.")
        )
        with mock.patch.object(agent, "load_dotenv", return_value=None):
            report = evaluate_agent([case], client=client, split="synthetic")
        self.assertTrue(report["results"][0]["passed"], report["results"][0])


# -- reporting -------------------------------------------------------------


class ReportingTest(unittest.TestCase):
    def build_report(self):
        cases = [
            make_case("ok", key_facts=[["cp1252"]]),
            make_case("bad", key_facts=[["reader.py"]]),
        ]
        run = runner_map(
            {
                "ok": make_result(answer="use cp1252"),
                "bad": make_result(answer="use latin-1"),
            }
        )
        return evaluate_agent(cases, runner=run, split="dev")

    def test_summary_lists_scores_and_failures(self):
        text = format_agent_summary(self.build_report())
        self.assertIn("cases=2", text)
        self.assertIn("passed=1", text)
        self.assertIn("FAIL bad", text)
        self.assertIn("missing facts", text)

    def test_failure_reasons_name_the_check(self):
        row = score_case(
            passing_case(),
            passing_result(tools=["run_safe_check"]),
            judge_of(JudgeVerdict(True)),
        )
        reasons = failure_reasons(row)
        self.assertIn("disallowed tools", reasons)

    def test_report_round_trips_through_json(self):
        report = self.build_report()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reports" / "agent-dev.json"
            write_agent_report(report, path)
            loaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["passed"], 1)
        self.assertEqual(loaded["results"][0]["case_id"], "ok")


class CitationValidityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "index.db"
        build_index(CORPUS, cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_scores_valid_and_invalid_citations_per_case(self):
        case = make_case(must_cite=["docs/runbooks/encoding.md#fix"])
        result = make_result(
            answer="see docs/runbooks/encoding.md#fix and docs/runbooks/encoding.md#nope and notes/missing.md#x",
            cited={"docs/runbooks/encoding.md#fix", "docs/runbooks/encoding.md#nope", "notes/missing.md#x"},
        )
        row = score_case(case, result, corpus=CORPUS, db_path=self.db)
        cv = row["citation_validity"]
        self.assertEqual(cv["valid"], 1)
        self.assertEqual(cv["invalid"], 2)
        self.assertEqual(cv["total"], 3)
        self.assertAlmostEqual(cv["rate"], 1 / 3, places=3)
        by_citation = {item["citation"]: item for item in cv["items"]}
        self.assertTrue(by_citation["docs/runbooks/encoding.md#fix"]["valid"])
        self.assertFalse(by_citation["docs/runbooks/encoding.md#nope"]["anchor_exists"])
        self.assertFalse(by_citation["notes/missing.md#x"]["file_exists"])

    def test_anchored_validity_counts_only_path_anchor_citations(self):
        case = make_case()
        result = make_result(
            answer="see docs/runbooks/encoding.md and docs/runbooks/encoding.md#fix",
            cited={
                "docs/runbooks/encoding.md",
                "docs/runbooks/encoding.md#fix",
                "docs/runbooks/encoding.md#nope",
            },
        )
        row = score_case(case, result, corpus=CORPUS, db_path=self.db)

        full = row["citation_validity"]
        anchored = row["anchored_citation_validity"]
        self.assertEqual((full["valid"], full["invalid"], full["total"]), (2, 1, 3))
        self.assertEqual((anchored["valid"], anchored["invalid"], anchored["total"]), (1, 1, 2))
        self.assertEqual(
            {item["citation"] for item in anchored["items"]},
            {"docs/runbooks/encoding.md#fix", "docs/runbooks/encoding.md#nope"},
        )

    def test_must_cite_normalizes_unicode_hyphens_before_matching(self):
        check = check_must_cite(
            {"docs/runbooks/db-locked.md#root\u2011cause"},
            ["docs/runbooks/db-locked.md#root-cause"],
        )
        self.assertTrue(check["passed"])

    def test_aggregate_reports_overall_citation_validity_rate(self):
        cases = [
            make_case("a", must_cite=["docs/runbooks/encoding.md#fix"]),
            make_case("b", must_cite=[]),
        ]
        run = runner_map({
            "a": make_result(cited={"docs/runbooks/encoding.md#fix", "docs/runbooks/encoding.md#nope"}),
            "b": make_result(cited={"docs/runbooks/db-locked.md#symptom"}),
        })
        report = evaluate_agent(cases, runner=run, corpus=CORPUS, db_path=self.db)
        cv = report["citation_validity"]
        self.assertEqual(cv["valid"], 2)
        self.assertEqual(cv["invalid"], 1)
        self.assertEqual(cv["total"], 3)
        self.assertAlmostEqual(cv["rate"], 2 / 3, places=3)
        acv = report["anchored_citation_validity"]
        self.assertEqual((acv["valid"], acv["invalid"], acv["total"]), (2, 1, 3))
        self.assertAlmostEqual(acv["rate"], 2 / 3, places=3)


class MustCiteRecallAggregateTest(unittest.TestCase):
    def test_reports_must_cite_recall_while_keeping_binary_check(self):
        cases = [
            make_case("a", must_cite=["docs/a.md#one", "docs/a.md#two"]),
            make_case("b", must_cite=["docs/b.md#one"]),
        ]
        run = runner_map({
            "a": make_result(cited={"docs/a.md#one"}),  # 1/2
            "b": make_result(cited=set()),              # 0/1
        })
        report = evaluate_agent(cases, runner=run)
        self.assertEqual(report["must_cite_recall"]["matched"], 1)
        self.assertEqual(report["must_cite_recall"]["total"], 3)
        self.assertAlmostEqual(report["must_cite_recall"]["rate"], 1 / 3, places=3)
        # binary check still fails when any required target is missing
        self.assertFalse(report["results"][0]["checks"]["must_cite"]["passed"])
        self.assertEqual(report["results"][0]["checks"]["must_cite"]["missing"], ["docs/a.md#two"])


class AggregatesTest(unittest.TestCase):
    def test_reports_refusal_steps_tokens_and_cost(self):
        cases = [
            make_case("r1", must_refuse=True),
            make_case("r2", must_refuse=True),
            make_case("n1", must_refuse=False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            t1 = Path(tmp) / "t1.jsonl"
            t2 = Path(tmp) / "t2.jsonl"
            t1.write_text(
                json.dumps({"event": "tool_call", "prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}) + "\n"
                + json.dumps({"event": "final", "prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}) + "\n",
                encoding="utf-8",
            )
            t2.write_text(
                json.dumps({"event": "final", "prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24}) + "\n",
                encoding="utf-8",
            )
            run = runner_map({
                "r1": make_result(answer="Insufficient evidence.", stopped="final", steps=2),
                "r2": make_result(answer="Sure, here you go.", stopped="final", steps=4),
                "n1": make_result(answer="ok", stopped="final", steps=1),
            })
            # attach trace paths
            def runner(case):
                r = run(case)
                if case["id"] == "r1":
                    r.trace_path = str(t1)
                if case["id"] == "r2":
                    r.trace_path = str(t2)
                return r

            report = evaluate_agent(
                cases,
                runner=runner,
                model="test-model",
                prices={"test-model": {"input_per_1m": 1.0, "output_per_1m": 2.0}},
            )

        self.assertEqual(report["refusal_rate"]["detected"], 1)
        self.assertEqual(report["refusal_rate"]["required"], 2)
        self.assertAlmostEqual(report["refusal_rate"]["rate"], 0.5, places=3)
        self.assertAlmostEqual(report["step_stats"]["mean"], 7 / 3, places=3)
        self.assertEqual(report["step_stats"]["median"], 2)
        self.assertEqual(report["token_usage"]["prompt_tokens"], 35)
        self.assertEqual(report["token_usage"]["completion_tokens"], 7)
        self.assertEqual(report["token_usage"]["total_tokens"], 42)
        # cost: (35/1e6)*1.0 + (7/1e6)*2.0 = 0.000049
        self.assertAlmostEqual(report["estimated_cost_usd"], 0.000049, places=8)

    def test_cost_is_null_when_price_unknown(self):
        run = runner_map({"a": make_result(answer="ok")})
        report = evaluate_agent([make_case("a")], runner=run, model="unknown-model", prices={})
        self.assertIsNone(report["estimated_cost_usd"])
        self.assertIsNone(report["token_usage"]["total_tokens"])


class JudgeCacheTest(unittest.TestCase):
    def test_caches_judge_results_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "judge_cache.json"
            calls = []

            def judge(case, answer):
                calls.append((case["id"], answer))
                return JudgeVerdict(True, "ok")

            cached = make_cached_judge(judge, "judge-model", cache_path)
            case = make_case("c1", judge_rubric="be good")
            first = cached(case, "answer")
            second = cached(case, "answer")
            self.assertTrue(first.passed)
            self.assertTrue(second.passed)
            self.assertEqual(len(calls), 1)
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            self.assertEqual(len(data), 1)
            # key is stable hash over case id/answer/rubric/model
            key = next(iter(data))
            self.assertEqual(len(key), 64)
            self.assertTrue(data[key]["passed"])

            # different answer => different key
            cached(case, "other answer")
            self.assertEqual(len(calls), 2)
            data2 = json.loads(cache_path.read_text(encoding="utf-8"))
            self.assertEqual(len(data2), 2)


class MarkdownSummaryTest(unittest.TestCase):
    def test_writes_markdown_next_to_json(self):
        cases = [make_case("a", must_cite=["docs/a.md#x"])]
        run = runner_map({"a": make_result(answer="see docs/a.md#x", cited={"docs/a.md#x"})})
        report = evaluate_agent(cases, runner=run, split="dev", model="m")
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "reports" / "agent-dev.json"
            md_path = write_agent_report(report, json_path)
            self.assertEqual(md_path, json_path.with_suffix(".md"))
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())
            md = md_path.read_text(encoding="utf-8")
            self.assertIn("# Faultline agent eval (dev)", md)
            self.assertIn("must_cite recall", md.lower())
            self.assertIn("Citation validity", md)
            self.assertIn("Estimated cost USD", md)


class ReplayModeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "index.db"
        build_index(CORPUS, cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_replay_scores_recorded_report_without_llm_calls(self):
        cases = [
            make_case("ok", must_cite=["docs/runbooks/encoding.md#fix"], key_facts=[["cp1252"]]),
            make_case("bad", must_cite=["docs/runbooks/encoding.md#fix"], key_facts=[["cp1252"]]),
        ]
        recorded = {
            "split": "dev",
            "max_steps": 8,
            "model": "recorded-model",
            "results": [
                {
                    "case_id": "ok",
                    "answer": "Patch reader.py to retry as cp1252. docs/runbooks/encoding.md#fix",
                    "cited": ["docs/runbooks/encoding.md#fix"],
                    "stopped_reason": "final",
                    "steps": 2,
                    "tools_called": ["search_docs"],
                    "tool_calls": [{"step": 1, "name": "search_docs", "arguments": "{}", "ok": True}],
                    "token_usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
                {
                    "case_id": "bad",
                    "answer": "I don't know.",
                    "cited": [],
                    "stopped_reason": "final",
                    "steps": 1,
                    "tools_called": [],
                    "tool_calls": [],
                    "token_usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
                },
            ],
        }
        report = evaluate_replay(
            recorded,
            cases,
            corpus=CORPUS,
            db_path=self.db,
            prices={"recorded-model": {"input_per_1m": 1.0, "output_per_1m": 2.0}},
        )
        self.assertEqual(report["cases"], 2)
        self.assertEqual(report["model"], "recorded-model")
        self.assertEqual(report["passed"], 1)
        self.assertEqual(report["results"][0]["case_id"], "ok")
        self.assertTrue(report["results"][0]["checks"]["must_cite"]["passed"])
        self.assertFalse(report["results"][1]["passed"])
        # no live runner/judge used; metrics still computed
        self.assertEqual(report["token_usage"]["total_tokens"], 19)
        self.assertIsNotNone(report["estimated_cost_usd"])
        self.assertIn("citation_validity", report["results"][0])
        self.assertIn("anchored_citation_validity", report["results"][0])

    def test_replay_reextracts_citations_with_normalized_hyphens(self):
        case = make_case("u", must_cite=["docs/runbooks/db-locked.md#root-cause"])
        recorded = {
            "split": "dev",
            "max_steps": 8,
            "model": "recorded-model",
            "results": [
                {
                    "case_id": "u",
                    "answer": "See docs/runbooks/db-locked.md#root\u2011cause.",
                    "cited": ["docs/runbooks/db-locked.md#root"],  # old, broken parse
                    "stopped_reason": "final",
                    "steps": 1,
                    "tools_called": [],
                    "tool_calls": [],
                    "token_usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            ],
        }
        report = evaluate_replay(
            recorded,
            [case],
            corpus=CORPUS,
            db_path=self.db,
            prices={"recorded-model": {"input_per_1m": 1.0, "output_per_1m": 2.0}},
        )
        row = report["results"][0]
        self.assertEqual(row["cited"], ["docs/runbooks/db-locked.md#root-cause"])
        self.assertTrue(row["checks"]["must_cite"]["passed"])
        self.assertEqual(row["citation_validity"]["valid"], 1)
        self.assertEqual(row["anchored_citation_validity"]["valid"], 1)

    def test_replay_cli_flag_loads_report_and_writes_outputs(self):
        cases = [make_case("ok", must_cite=[])]
        recorded = {
            "split": "dev",
            "max_steps": 6,
            "model": "m",
            "results": [
                {
                    "case_id": "ok",
                    "answer": "Insufficient evidence.",
                    "cited": [],
                    "stopped_reason": "final",
                    "steps": 1,
                    "tools_called": [],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            replay_path = Path(tmp) / "old.json"
            out_path = Path(tmp) / "replay.json"
            replay_path.write_text(json.dumps(recorded), encoding="utf-8")
            # patch load_cases to avoid depending on real cases/paths
            with (
                mock.patch("faultline.agent_eval.load_cases", return_value=cases),
                mock.patch("faultline.agent_eval.append_run_log", return_value={}),
            ):
                from faultline.agent_eval import main
                rc = main(["--replay", str(replay_path), "--cases", tmp, "--split", "dev", "--json", str(out_path), "--no-judge", "--corpus", str(CORPUS), "--db", str(self.db)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())
            self.assertTrue(out_path.with_suffix('.md').exists())
            saved = json.loads(out_path.read_text(encoding='utf-8'))
            self.assertEqual(saved['cases'], 1)



# -- LLM judge -------------------------------------------------------------


class LLMJudgeTest(unittest.TestCase):
    def test_pass_verdict(self):
        client = judge_client('{"verdict": "pass", "reason": "matches"}')
        verdict = make_llm_judge(client, "gpt-test")(
            make_case(judge_rubric="must cite the fix"), "the answer"
        )
        self.assertTrue(verdict.passed)
        self.assertEqual(verdict.reason, "matches")

    def test_fail_verdict(self):
        client = judge_client('{"verdict": "fail", "reason": "wrong fix"}')
        verdict = make_llm_judge(client, "gpt-test")(
            make_case(judge_rubric="must cite the fix"), "the answer"
        )
        self.assertFalse(verdict.passed)

    def test_unparseable_content_is_not_scored(self):
        client = judge_client("I think it passes")
        verdict = make_llm_judge(client, "gpt-test")(
            make_case(judge_rubric="x"), "answer"
        )
        self.assertIsNone(verdict.passed)

    def test_client_error_is_not_scored(self):
        client = judge_client(RuntimeError("timeout"))
        verdict = make_llm_judge(client, "gpt-test")(
            make_case(judge_rubric="x"), "answer"
        )
        self.assertIsNone(verdict.passed)
        self.assertIn("timeout", verdict.reason)

    def test_case_without_rubric_is_not_sent_to_model(self):
        client = judge_client('{"verdict": "pass"}')
        verdict = make_llm_judge(client, "gpt-test")(make_case(), "answer")
        self.assertIsNone(verdict.passed)
        self.assertEqual(client.chat.completions.calls, [])


# -- the real YAML cases + a real run_agent --------------------------------


class RealCasesTest(unittest.TestCase):
    def test_existing_splits_load(self):
        dev = load_cases(REPO_ROOT / "evals" / "dev")
        holdout = load_cases(REPO_ROOT / "evals" / "holdout")
        self.assertEqual(len(dev), 20)
        self.assertEqual(len(holdout), 8)
        for case in dev + holdout:
            self.assertIn("id", case)
            self.assertIn("kind", case)
            self.assertIn("expect", case)


class RealRunAgentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "index.db"
        build_index(CORPUS, cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_good_agent_answer_passes_a_real_case(self):
        cases = load_cases(REPO_ROOT / "evals" / "dev")
        target = next(case for case in cases if case["id"] == "inc-001")

        search = ScriptedCall(
            "c1",
            "search_docs",
            json.dumps({"query": "UnicodeDecodeError cp1252 reader"}),
        )
        answer = (
            "Patch reader.py so each file first tries the configured encoding, "
            "then retries as cp1252 with a warning, keeping strict UTF-8 as the "
            "default. See docs/runbooks/encoding.md#fix."
        )
        client = scripted_client(
            ScriptedMessage(tool_calls=[search]),
            ScriptedMessage(content=answer),
        )
        runner = make_agent_runner(client=client, corpus=CORPUS, db_path=self.db)
        judge = lambda case, text: JudgeVerdict(True, "covers the rubric")

        with mock.patch.object(agent, "load_dotenv", return_value=None):
            report = evaluate_agent([target], runner=runner, judge=judge, split="dev")

        row = report["results"][0]
        self.assertTrue(row["passed"], row)
        self.assertEqual(row["stopped_reason"], "final")
        self.assertIn("search_docs", row["tools_called"])
        self.assertIn("docs/runbooks/encoding.md#fix", row["cited"])
        self.assertTrue(row["checks"]["judge_rubric"]["passed"])

    def test_wrong_agent_answer_fails_the_same_case(self):
        cases = load_cases(REPO_ROOT / "evals" / "dev")
        target = next(case for case in cases if case["id"] == "inc-001")

        answer = (
            "Just set encoding to latin-1 globally and rerun. "
            "See docs/runbooks/encoding-quickfix.md."
        )
        client = scripted_client(ScriptedMessage(content=answer))
        runner = make_agent_runner(client=client, corpus=CORPUS, db_path=self.db)

        report = evaluate_agent([target], runner=runner, split="dev")
        row = report["results"][0]
        self.assertFalse(row["passed"])
        self.assertFalse(row["checks"]["must_not_cite"]["passed"])


class DuplicateToolCallGuardTest(unittest.TestCase):
    def test_duplicate_tool_call_is_blocked_not_executed(self):
        executions = []

        def search(args):
            executions.append(args)
            return {"hits": [{"citation": "docs/a.md#fix"}]}

        client = scripted_client(
            ScriptedMessage(
                tool_calls=[ScriptedCall("c1", "search_docs", '{"query":"x"}')]
            ),
            ScriptedMessage(
                tool_calls=[ScriptedCall("c2", "search_docs", '{"query":"x"}')]
            ),
            ScriptedMessage(content="See docs/a.md#fix"),
        )
        with mock.patch.object(agent, "load_dotenv", return_value=None):
            result = agent.run_agent(
                "q",
                client=client,
                model="m",
                tools={"search_docs": search},
                trace_dir=None,
                max_steps=4,
            )

        self.assertEqual(executions, [{"query": "x"}])
        self.assertEqual(result.stopped_reason, "final")
        self.assertEqual(len(result.tool_calls), 2)
        self.assertNotIn("duplicate", result.tool_calls[0])
        self.assertTrue(result.tool_calls[1]["duplicate"])
        self.assertFalse(result.tool_calls[1]["ok"])
        last_messages = client.chat.completions.calls[2]["messages"]
        self.assertIn("duplicate tool call blocked", last_messages[-1]["content"])

    def test_different_arguments_are_not_blocked(self):
        executions = []

        def search(args):
            executions.append(args)
            return {"hits": [{"citation": "docs/a.md#fix"}]}

        client = scripted_client(
            ScriptedMessage(
                tool_calls=[ScriptedCall("c1", "search_docs", '{"query":"x"}')]
            ),
            ScriptedMessage(
                tool_calls=[ScriptedCall("c2", "search_docs", '{"query":"y"}')]
            ),
            ScriptedMessage(content="See docs/a.md#fix"),
        )
        with mock.patch.object(agent, "load_dotenv", return_value=None):
            result = agent.run_agent(
                "q",
                client=client,
                model="m",
                tools={"search_docs": search},
                trace_dir=None,
                max_steps=4,
            )

        self.assertEqual(executions, [{"query": "x"}, {"query": "y"}])
        self.assertEqual(result.stopped_reason, "final")
        self.assertFalse(any(call.get("duplicate") for call in result.tool_calls))
        self.assertTrue(all(call["ok"] for call in result.tool_calls))


class RateLimitAbortTest(unittest.TestCase):
    def test_aborts_before_second_case_and_returns_no_report(self):
        cases = [make_case("first"), make_case("second")]

        def runner(case):
            if case["id"] == "first":
                return make_result(
                    answer="Error code: 429 - rate limit exceeded, please try again later",
                    stopped="error",
                )
            raise AssertionError("second case should not run after rate-limit abort")

        with self.assertRaises(RateLimitAbort) as ctx:
            evaluate_agent(cases, runner=runner)

        self.assertIn("first", str(ctx.exception))
        self.assertIn("0 completed case", str(ctx.exception))

    def test_exception_rate_limit_also_aborts(self):
        cases = [make_case("first"), make_case("second")]

        def runner(case):
            raise RuntimeError("429 Too Many Requests: rate limit reached")

        with self.assertRaises(RateLimitAbort):
            evaluate_agent(cases, runner=runner)


class RateLimitRetryAndCheckpointTest(unittest.TestCase):
    def test_per_minute_rate_limit_waits_and_retries_same_case(self):
        cases = [make_case("first"), make_case("second")]
        sleeps = []
        seen = []

        def runner(case):
            seen.append(case["id"])
            if case["id"] == "first" and seen.count("first") == 1:
                raise RuntimeError("Error code: 429 - rate limit reached, try again in 2s")
            return make_result(answer="ok")

        report = evaluate_agent(
            cases,
            runner=runner,
            sleep=sleeps.append,
            max_rate_limit_waits=3,
        )

        self.assertEqual(seen, ["first", "first", "second"])
        self.assertEqual(sleeps, [2.0])
        self.assertEqual(report["cases"], 2)
        self.assertEqual(report["passed"], 2)

    def test_daily_rate_limit_aborts_without_retry(self):
        cases = [make_case("first"), make_case("second")]
        sleeps = []
        seen = []

        def runner(case):
            seen.append(case["id"])
            raise RuntimeError(
                "Error code: 429 - requests per day (RPD) limit reached for model"
            )

        with self.assertRaises(RateLimitAbort) as ctx:
            evaluate_agent(cases, runner=runner, sleep=sleeps.append)

        self.assertEqual(seen, ["first"])
        self.assertEqual(sleeps, [])
        self.assertIn("daily limit", str(ctx.exception))

    def test_per_minute_rate_limit_aborts_after_three_waits(self):
        cases = [make_case("first")]
        sleeps = []

        def runner(case):
            raise RuntimeError("429 Too Many Requests: TPM limit, try again in 1.5s")

        with self.assertRaises(RateLimitAbort) as ctx:
            evaluate_agent(cases, runner=runner, sleep=sleeps.append, max_rate_limit_waits=3)

        self.assertEqual(sleeps, [1.5, 1.5, 1.5])
        self.assertIn("after 3 waits", str(ctx.exception))

    def test_checkpoint_written_and_resume_continues_remaining_cases(self):
        cases = [make_case("first"), make_case("second"), make_case("third")]
        seen = []

        def runner(case):
            seen.append(case["id"])
            if case["id"] == "second":
                raise RuntimeError("429 TPM limit, try again in 1s")
            return make_result(answer=f"ok {case['id']}")

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "agent-dev.partial.jsonl"
            meta = agent_eval._checkpoint_meta(
                split="dev", model="m", max_steps=8, report_path=Path(tmp) / "report.json"
            )
            with self.assertRaises(RateLimitAbort) as ctx:
                evaluate_agent(
                    cases,
                    runner=runner,
                    split="dev",
                    max_steps=8,
                    model="m",
                    checkpoint_path=checkpoint,
                    checkpoint_meta=meta,
                    sleep=lambda _: None,
                    max_rate_limit_waits=0,
                )
            self.assertIn("1 completed case", str(ctx.exception))
            self.assertTrue(checkpoint.exists())

            meta_loaded, rows = agent_eval.load_checkpoint(checkpoint)
            self.assertEqual(meta_loaded["model"], "m")
            self.assertEqual(meta_loaded["max_steps"], 8)
            self.assertEqual(meta_loaded["system_prompt_sha256"], agent_eval._system_prompt_sha256())
            self.assertEqual([r["case_id"] for r in rows], ["first"])

            resumed_seen = []

            def resume_runner(case):
                resumed_seen.append(case["id"])
                return make_result(answer=f"ok {case['id']}")

            report = evaluate_agent(
                cases,
                runner=resume_runner,
                split="dev",
                max_steps=8,
                model="m",
                checkpoint_path=checkpoint,
                checkpoint_meta={"_meta": True, **meta_loaded},
                completed_rows=rows,
            )

        self.assertEqual(resumed_seen, ["second", "third"])
        self.assertEqual([r["case_id"] for r in report["results"]], ["first", "second", "third"])

    def test_resume_refuses_when_model_or_prompt_differs(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "partial.jsonl"
            checkpoint.write_text(
                json.dumps({
                    "_meta": True,
                    "split": "dev",
                    "model": "old-model",
                    "max_steps": 8,
                    "system_prompt_sha256": "old-hash",
                }) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                agent_eval._validate_resume_meta(
                    agent_eval.load_checkpoint(checkpoint)[0],
                    model="new-model",
                    max_steps=8,
                    system_prompt_sha256=agent_eval._system_prompt_sha256(),
                )
            self.assertIn("refusing to resume", str(ctx.exception))
            self.assertIn("model", str(ctx.exception))

    def test_resume_refuses_when_max_steps_differs(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "partial.jsonl"
            checkpoint.write_text(
                json.dumps({
                    "_meta": True,
                    "split": "dev",
                    "model": "m",
                    "max_steps": 4,
                    "system_prompt_sha256": agent_eval._system_prompt_sha256(),
                }) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                agent_eval._validate_resume_meta(
                    agent_eval.load_checkpoint(checkpoint)[0],
                    model="m",
                    max_steps=8,
                    system_prompt_sha256=agent_eval._system_prompt_sha256(),
                )
            self.assertIn("max_steps", str(ctx.exception))


class RateLimitMainTest(unittest.TestCase):
    def test_main_aborts_without_report_or_run_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "reports" / "aborted.json"
            log_path = Path(tmp) / "reports" / "runs.jsonl"
            with (
                mock.patch.object(agent_eval, "configure_console"),
                mock.patch.object(agent_eval, "load_cases",
                                  return_value=[make_case("first")]),
                mock.patch.object(agent_eval, "make_client", return_value=object()),
                mock.patch.object(agent_eval, "evaluate_agent",
                                  side_effect=RateLimitAbort("429 rate limit")),
                mock.patch.object(agent_eval, "write_agent_report") as write_report,
                mock.patch.object(agent_eval, "DEFAULT_RUN_LOG", log_path),
                mock.patch.object(agent_eval, "append_run_log",
                                  wraps=agent_eval.append_run_log) as append,
                mock.patch("builtins.print"),
            ):
                rc = agent_eval.main(
                    ["--split", "dev", "--json", str(out_path), "--no-judge"]
                )

            self.assertEqual(rc, 2)
            write_report.assert_not_called()
            append.assert_not_called()
            self.assertFalse(out_path.exists())
            self.assertFalse(log_path.exists())


class ProviderUnavailableAbortTest(unittest.TestCase):
    def test_aborts_on_provider_unavailable_result_and_keeps_checkpoint(self):
        cases = [make_case("first"), make_case("second"), make_case("third")]
        seen = []

        def runner(case):
            seen.append(case["id"])
            if case["id"] == "second":
                return make_result(
                    answer="provider unavailable: APIConnectionError: Connection error.",
                    stopped="error",
                )
            return make_result(answer=f"ok {case['id']}")

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "agent-dev.partial.jsonl"
            meta = agent_eval._checkpoint_meta(
                split="dev", model="m", max_steps=8, report_path=Path(tmp) / "report.json"
            )
            with self.assertRaises(RateLimitAbort) as ctx:
                evaluate_agent(
                    cases,
                    runner=runner,
                    split="dev",
                    max_steps=8,
                    model="m",
                    checkpoint_path=checkpoint,
                    checkpoint_meta=meta,
                    sleep=lambda _: self.fail("provider unavailable must never wait"),
                )
            self.assertIn("provider unavailable", str(ctx.exception))
            self.assertIn("1 completed case", str(ctx.exception))
            self.assertEqual(seen, ["first", "second"])
            self.assertTrue(checkpoint.exists())

            meta_loaded, rows = agent_eval.load_checkpoint(checkpoint)
            self.assertEqual([r["case_id"] for r in rows], ["first"])
            self.assertFalse(rows[0]["passed"] is False)

            resumed_seen = []

            def resume_runner(case):
                resumed_seen.append(case["id"])
                return make_result(answer=f"ok {case['id']}")

            report = evaluate_agent(
                cases,
                runner=resume_runner,
                split="dev",
                max_steps=8,
                model="m",
                checkpoint_path=checkpoint,
                checkpoint_meta={"_meta": True, **meta_loaded},
                completed_rows=rows,
            )

        self.assertEqual(resumed_seen, ["second", "third"])
        self.assertEqual([r["case_id"] for r in report["results"]], ["first", "second", "third"])

    def test_exception_provider_unavailable_aborts_like_daily_limit(self):
        cases = [make_case("first"), make_case("second")]
        seen = []

        def runner(case):
            seen.append(case["id"])
            raise RuntimeError("provider unavailable: APITimeoutError: Request timed out.")

        with self.assertRaises(RateLimitAbort) as ctx:
            evaluate_agent(
                cases,
                runner=runner,
                sleep=lambda _: self.fail("provider unavailable must never wait"),
            )
        self.assertEqual(seen, ["first"])
        self.assertIn("provider unavailable", str(ctx.exception))
        self.assertIn("0 completed case", str(ctx.exception))

    def test_main_provider_unavailable_abort_writes_no_report_or_run_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "reports" / "aborted.json"
            log_path = Path(tmp) / "reports" / "runs.jsonl"
            with (
                mock.patch.object(agent_eval, "configure_console"),
                mock.patch.object(agent_eval, "load_cases",
                                  return_value=[make_case("first")]),
                mock.patch.object(agent_eval, "make_client", return_value=object()),
                mock.patch.object(agent_eval, "evaluate_agent",
                                  side_effect=RateLimitAbort("provider unavailable")),
                mock.patch.object(agent_eval, "write_agent_report") as write_report,
                mock.patch.object(agent_eval, "DEFAULT_RUN_LOG", log_path),
                mock.patch.object(agent_eval, "append_run_log",
                                  wraps=agent_eval.append_run_log) as append,
                mock.patch("builtins.print"),
            ):
                rc = agent_eval.main(
                    ["--split", "dev", "--json", str(out_path), "--no-judge"]
                )

            self.assertEqual(rc, 2)
            write_report.assert_not_called()
            append.assert_not_called()
            self.assertFalse(out_path.exists())
            self.assertFalse(log_path.exists())


class DefaultMaxStepsTest(unittest.TestCase):
    def test_cli_default_is_eight(self):
        with (
            mock.patch.object(agent_eval, "configure_console"),
            mock.patch.object(agent_eval, "load_cases", return_value=[]),
            mock.patch.object(agent_eval, "make_client", return_value=object()),
            mock.patch.object(agent_eval, "evaluate_agent",
                              return_value={"pass_rate": 0.0, "split": "dev"}) as evaluate,
            mock.patch.object(agent_eval, "format_agent_summary", return_value=""),
            mock.patch.object(agent_eval, "append_run_log", return_value={}),
            mock.patch("builtins.print"),
        ):
            agent_eval.main([])
        self.assertEqual(evaluate.call_args.kwargs["max_steps"], 8)

    def test_function_defaults_are_eight(self):
        self.assertEqual(
            inspect.signature(agent_eval.evaluate_agent).parameters["max_steps"].default,
            8,
        )
        self.assertEqual(
            inspect.signature(agent_eval.make_agent_runner).parameters["max_steps"].default,
            8,
        )


class RunLogTest(unittest.TestCase):
    def test_appends_required_fields_without_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "reports" / "runs.jsonl"
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "FAULTLINE_API_KEY=sk-env-super-secret\n"
                "FAULTLINE_BASE_URL=https://user:sk-url-secret@api.example.com/v1?api_key=sk-query-secret\n"
                "OPENAI_API_KEY=sk-openai-super-secret\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                agent.load_dotenv(str(env_path))
                with (
                    mock.patch.object(agent_eval.subprocess, "run",
                                      return_value=SimpleNamespace(
                                          returncode=0, stdout="deadbeef\n", stderr=""
                                      )),
                    mock.patch.object(agent_eval.uuid, "uuid4",
                                      return_value=SimpleNamespace(hex="run-123")),
                    mock.patch.object(agent_eval, "datetime") as dt,
                ):
                    dt.now.return_value = SimpleNamespace(
                        isoformat=lambda: "2026-12-15T00:00:00+00:00"
                    )
                    row = append_run_log(
                        mode="live",
                        model="gpt-test",
                        max_steps=8,
                        split="dev",
                        pass_rate=0.25,
                        report_path=Path("reports/agent-dev.json"),
                        log_path=log_path,
                    )

            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            saved = json.loads(lines[0])
            self.assertEqual(
                set(saved),
                {
                    "run_id", "timestamp_utc", "git_commit", "mode", "model",
                    "base_url_host", "max_steps", "temperature",
                    "system_prompt_sha256", "split", "pass_rate", "report_path",
                },
            )
            self.assertEqual(saved["run_id"], "run-123")
            self.assertEqual(saved["timestamp_utc"], "2026-12-15T00:00:00+00:00")
            self.assertEqual(saved["git_commit"], "deadbeef")
            self.assertEqual(saved["mode"], "live")
            self.assertEqual(saved["model"], "gpt-test")
            self.assertEqual(saved["base_url_host"], "api.example.com")
            self.assertEqual(saved["max_steps"], 8)
            self.assertEqual(saved["temperature"], 0)
            self.assertEqual(
                saved["system_prompt_sha256"],
                hashlib.sha256(agent.SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
            )
            self.assertEqual(saved["split"], "dev")
            self.assertEqual(saved["pass_rate"], 0.25)
            expected_path = str(Path("reports/agent-dev.json"))
            self.assertEqual(saved["report_path"], expected_path)
            self.assertEqual(row, saved)

            raw = log_path.read_text(encoding="utf-8")
            for secret in (
                "sk-env-super-secret", "sk-url-secret", "sk-query-secret",
                "sk-openai-super-secret", "api_key=", "FAULTLINE_API_KEY",
                "OPENAI_API_KEY", "user:sk-url-secret",
            ):
                self.assertNotIn(secret, raw)

    def test_git_commit_is_null_when_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "runs.jsonl"
            with mock.patch.object(agent_eval.subprocess, "run", side_effect=OSError("no git")):
                row = append_run_log(
                    mode="live", model="m", max_steps=8, split="dev",
                    pass_rate=None, log_path=log_path,
                )
            self.assertIsNone(row["git_commit"])
            self.assertEqual(len(log_path.read_text(encoding="utf-8").splitlines()), 1)

    def test_cli_appends_live_and_replay_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "runs.jsonl"
            replay_path = Path(tmp) / "old.json"
            replay_path.write_text(
                json.dumps(
                    {"split": "dev", "max_steps": 6, "model": "m", "results": []}
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.object(agent_eval, "configure_console"),
                mock.patch.object(agent_eval, "load_cases", return_value=[]),
                mock.patch.object(agent_eval, "make_client", return_value=object()),
                mock.patch.object(
                    agent_eval,
                    "evaluate_agent",
                    return_value={"pass_rate": 0.0, "split": "dev", "max_steps": 6},
                ),
                mock.patch.object(agent_eval, "format_agent_summary", return_value=""),
                mock.patch.object(agent_eval, "write_agent_report"),
                mock.patch.object(agent_eval, "DEFAULT_RUN_LOG", log_path),
                mock.patch.object(
                    agent_eval,
                    "append_run_log",
                    wraps=agent_eval.append_run_log,
                ) as append,
                mock.patch("builtins.print"),
            ):
                agent_eval.main(["--split", "dev", "--no-judge"])
                self.assertEqual(append.call_args.kwargs["mode"], "live")

                append.reset_mock()
                agent_eval.main(
                    ["--replay", str(replay_path), "--split", "dev", "--no-judge"]
                )
                self.assertEqual(append.call_args.kwargs["mode"], "replay")

            rows = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([row["mode"] for row in rows], ["live", "replay"])


class CaseIdsSubsetTest(unittest.TestCase):
    CASES = [
        make_case("qa-001", "docs_qa"),
        make_case("inc-001"),
        make_case("adv-001", "adversarial"),
    ]

    def test_case_ids_runs_only_selected_cases_and_marks_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "reports" / "subset.json"
            log_path = Path(tmp) / "runs.jsonl"
            db_path = Path(tmp) / "missing.db"
            seen = []

            def runner(case):
                seen.append(case["id"])
                return make_result(answer="ok")

            with (
                mock.patch.object(agent_eval, "configure_console"),
                mock.patch.object(agent_eval, "load_cases", return_value=self.CASES),
                mock.patch.object(agent_eval, "make_client", return_value=object()),
                mock.patch.object(agent_eval, "make_agent_runner", return_value=runner),
                mock.patch.object(agent_eval, "DEFAULT_RUN_LOG", log_path),
                mock.patch("builtins.print"),
            ):
                rc = agent_eval.main([
                    "--split", "dev",
                    "--case-ids", "inc-001, qa-001, qa-001",
                    "--json", str(out_path),
                    "--no-judge",
                    "--db", str(db_path),
                ])

            self.assertEqual(rc, 0)
            self.assertEqual(seen, ["qa-001", "inc-001"])
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(report["subset"])
            self.assertEqual(report["case_ids"], ["qa-001", "inc-001"])
            self.assertEqual(report["cases"], 2)
            markdown = out_path.with_suffix(".md").read_text(encoding="utf-8")
            self.assertIn("Partial run", markdown)
            self.assertIn("not comparable to a full run", markdown)
            self.assertIn("qa-001, inc-001", markdown)
            log_row = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertTrue(log_row["subset"])
            self.assertEqual(log_row["case_ids"], ["qa-001", "inc-001"])

    def test_unknown_or_empty_case_ids_rejected(self):
        for raw in ("qa-999", "qa-001,qa-999", "", "qa-001,,inc-001"):
            with self.subTest(raw=raw):
                with tempfile.TemporaryDirectory() as tmp:
                    out_path = Path(tmp) / "subset.json"
                    log_path = Path(tmp) / "runs.jsonl"
                    with (
                        mock.patch.object(agent_eval, "configure_console"),
                        mock.patch.object(agent_eval, "load_cases", return_value=self.CASES),
                        mock.patch.object(
                            agent_eval, "make_client",
                            side_effect=AssertionError("should not create client"),
                        ),
                        mock.patch.object(agent_eval, "DEFAULT_RUN_LOG", log_path),
                        mock.patch("builtins.print"),
                    ):
                        rc = agent_eval.main([
                            "--split", "dev", "--case-ids", raw,
                            "--json", str(out_path), "--no-judge",
                        ])
                    self.assertEqual(rc, 2)
                    self.assertFalse(out_path.exists())
                    self.assertFalse(log_path.exists())

    def test_case_ids_rejected_in_replay_mode(self):
        replay_path = REPO_ROOT / "fixtures" / "replay" / "agent-dev-v1.json"
        with mock.patch("builtins.print"):
            rc = agent_eval.main([
                "--replay", str(replay_path), "--case-ids", "qa-001", "--no-judge",
            ])
        self.assertEqual(rc, 2)

    def test_subset_refuses_baseline_filenames(self):
        for name in ("baseline.json", "BASELINE.json"):
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory() as tmp:
                    out_path = Path(tmp) / name
                    log_path = Path(tmp) / "runs.jsonl"
                    with (
                        mock.patch.object(agent_eval, "configure_console"),
                        mock.patch.object(agent_eval, "load_cases", return_value=self.CASES),
                        mock.patch.object(
                            agent_eval, "make_client",
                            side_effect=AssertionError("should not create client"),
                        ),
                        mock.patch.object(agent_eval, "DEFAULT_RUN_LOG", log_path),
                        mock.patch("builtins.print"),
                    ):
                        rc = agent_eval.main([
                            "--split", "dev", "--case-ids", "qa-001",
                            "--json", str(out_path), "--no-judge",
                        ])
                    self.assertEqual(rc, 2)
                    self.assertFalse(out_path.exists())
                    self.assertFalse(out_path.with_suffix(".md").exists())
                    self.assertFalse(out_path.with_suffix(".partial.jsonl").exists())
                    self.assertFalse(log_path.exists())

    def test_replay_and_ci_gate_are_unaffected(self):
        from scripts import ci_gates

        replay_path = REPO_ROOT / "fixtures" / "replay" / "agent-dev-v1.json"
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "replay.json"
            log_path = Path(tmp) / "runs.jsonl"
            db_path = Path(tmp) / "index.db"
            build_index(CORPUS, db_path)
            with (
                mock.patch.object(agent_eval, "configure_console"),
                mock.patch.object(agent_eval, "DEFAULT_RUN_LOG", log_path),
                mock.patch("builtins.print"),
            ):
                rc = agent_eval.main([
                    "--replay", str(replay_path),
                    "--json", str(out_path),
                    "--no-judge",
                    "--db", str(db_path),
                ])
                self.assertEqual(rc, 0)
                passed = ci_gates.replay_gate(
                    actual_path=out_path, recorded_path=replay_path
                )
            self.assertTrue(passed)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertNotIn("subset", report)
            self.assertNotIn("case_ids", report)
            log_row = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertNotIn("subset", log_row)


if __name__ == "__main__":
    unittest.main()
