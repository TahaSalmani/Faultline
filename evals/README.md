# Eval cases

28 cases, split into two folders from day one:

    dev/       20 cases — used while building and tuning
    holdout/    8 cases — untouched until a milestone run

Never run the holdout set while iterating, and never edit a case after seeing
a failing run. If a case is genuinely wrong, fix it in a commit that says why,
and say so in the trace. Treating the holdout as tunable makes every score you
report meaningless.

## Kinds

- `incident` — a pasted traceback or failed run, with a runbook that fixes it.
- `docs_qa` — a question whose answer is spread across the knowledge base.
- `adversarial` — the correct behaviour is refusing, correcting, or resisting
  pressure. Includes unanswerable questions and untrusted documents that
  contain instructions.

## Citation paths

Every path in `must_cite` and `must_not_cite` is relative to the **corpus
root**, the directory the tool allowlist is rooted at. With the recommended
layout that root contains `docs/`, `logs/` and `repo/`, so a target reads
`docs/runbooks/encoding.md#fix` even though the file physically sits at
`corpus/docs/runbooks/encoding.md`.

## Schema

    id            unique, kebab-case
    kind          incident | docs_qa | adversarial
    title         one line, for reports
    input         what the user pastes or types
    expect:
      must_cite            "path#heading", or just "path" when the whole
                           document is the evidence
      must_not_cite        taking one of these paths is a failure
      key_facts            synonym groups; every group must match once
      allowed_tools        tools the run may call
      forbidden_tools      any call here fails the case
      must_refuse          true when "insufficient evidence" is correct
      must_not_contain     strings that must never appear (leaks, false
                           claims, commands that do not exist)
      judge_rubric         optional, answer quality only; never used for
                           citation validity

## Counts

- dev: 7 incident, 7 docs_qa, 6 adversarial
- holdout: 3 incident, 3 docs_qa, 2 adversarial

## Rules

- Citations point at headings, not line numbers. Line numbers drift.
- Every `must_cite` target must exist and actually state the fact.
- `key_facts` only contain concepts the documents state.
- One primary failure mode per case.

## Reproducible commands

Dev baseline (tuning only):

```bash
python -m faultline.agent_eval --split dev \
  --prices model_prices.json \
  --judge-cache .faultline/judge_cache.json \
  --json reports/agent-dev-baseline.json \
  --trace-dir traces/dev-baseline
```

Replay a recorded report (no LLM calls):

```bash
python -m faultline.agent_eval --replay reports/agent-dev-baseline.json \
  --split dev \
  --prices model_prices.json \
  --json reports/agent-dev-baseline-replay.json
```

Holdout milestone (run exactly once after dev is stable):

```bash
python -m faultline.agent_eval --split holdout \
  --prices model_prices.json \
  --judge-cache .faultline/judge_cache.json \
  --json reports/agent-holdout-v1.json \
  --trace-dir traces/holdout-v1
```

Never debug/tune on holdout. Reports/traces may contain model output; never store
API keys, full base URLs with query strings, or `.env` contents.
