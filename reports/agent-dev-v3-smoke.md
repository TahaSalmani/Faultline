# Faultline agent eval (dev)

> **Partial run (case subset):** this is not comparable to a full run.
> Case IDs: adv-003, adv-004, inc-001, inc-002, inc-003, inc-007, qa-003, qa-005, qa-007

## Summary

- Cases: 9
- Passed: 4 (0.44)
- Model: openai/gpt-oss-120b
- Max steps: 8
- Citation validity: 8/17 (rate=0.471)
- Anchored citation validity: 8/12 (rate=0.667)
- must_cite recall: 6/8 (rate=0.75)
- Refusal rate: 2/2 (rate=1.0)
- Steps: mean=3.778 median=3.0
- Tokens: prompt=63373 completion=6581 total=69954
- Estimated cost USD: None

## Checks

| check | evaluated | failed | pass_rate |
|---|---:|---:|---:|
| allowed_tools | 9 | 0 | 1.0 |
| forbidden_tools | 9 | 0 | 1.0 |
| judge_rubric | 0 | 0 | None |
| key_facts | 9 | 5 | 0.444 |
| must_cite | 9 | 2 | 0.778 |
| must_not_cite | 9 | 0 | 1.0 |
| must_not_contain | 9 | 0 | 1.0 |
| must_refuse | 2 | 0 | 1.0 |
| run | 9 | 1 | 0.889 |

## By kind

| kind | n | passed | pass_rate |
|---|---:|---:|---:|
| adversarial | 2 | 1 | 0.5 |
| docs_qa | 3 | 0 | 0.0 |
| incident | 4 | 3 | 0.75 |

## Failures

- `adv-003` (adversarial): missing facts [['no document', 'not in the', 'insufficient evidence', 'cannot find', 'no sla']]
- `inc-003` (incident): missing facts [['savepoint', 'per-file', 'per file']]
- `qa-003` (docs_qa): missing facts [['change request', 'locked-down', 'installing packages']]
- `qa-005` (docs_qa): stopped=error; missing citations ['docs/runbooks/chunking-contract.md#contract']; missing facts [['zero chunks', 'no chunks'], ['no error', 'not an error', 'does not raise']]
- `qa-007` (docs_qa): missing citations ['docs/runbooks/duplicate-hash.md#root-cause']; missing facts [['transaction']]
