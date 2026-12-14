"""Tests for the agent-level evaluation harness."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from faultline import agent
from faultline.agent import AgentResult
from faultline.agent_eval import (
    JudgeVerdict,
    check_key_facts,
    check_must_cite,
    check_must_not_cite,
    check_must_not_contain,
    check_must_refuse,
    check_tools,
    evaluate_agent,
    failure_reasons,
    format_agent_summary,
    make_agent_runner,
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

    def test_path_only_target_matches_any_anchor(self):
        check = check_must_cite({"docs/a.md#symptom"}, ["docs/a.md"])
        self.assertTrue(check["passed"])

    def test_missing_target_is_reported(self):
        check = check_must_cite({"docs/a.md#symptom"}, ["docs/a.md#fix"])
        self.assertFalse(check["passed"])
        self.assertEqual(check["missing"], ["docs/a.md#fix"])

    def test_absent_targets_pass(self):
        self.assertTrue(check_must_cite(set(), [])["passed"])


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


if __name__ == "__main__":
    unittest.main()
