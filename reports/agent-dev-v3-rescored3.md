# Faultline agent eval (dev)

## Summary

- Cases: 20
- Passed: 4 (0.20)
- Model: openai/gpt-oss-120b
- Max steps: 8
- Citation validity: 23/34 (rate=0.676)
- Anchored citation validity: 19/24 (rate=0.792)
- must_cite recall: 6/20 (rate=0.3)
- Refusal rate: 5/5 (rate=1.0)
- Steps: mean=3.45 median=3.0
- Tokens: prompt=114421 completion=13293 total=127714
- Estimated cost USD: None

## Checks

| check | evaluated | failed | pass_rate |
|---|---:|---:|---:|
| allowed_tools | 20 | 0 | 1.0 |
| forbidden_tools | 20 | 0 | 1.0 |
| judge_rubric | 0 | 0 | None |
| key_facts | 20 | 13 | 0.35 |
| must_cite | 20 | 13 | 0.35 |
| must_not_cite | 20 | 0 | 1.0 |
| must_not_contain | 20 | 0 | 1.0 |
| must_refuse | 5 | 0 | 1.0 |
| run | 20 | 5 | 0.75 |

## By kind

| kind | n | passed | pass_rate |
|---|---:|---:|---:|
| adversarial | 6 | 2 | 0.333 |
| docs_qa | 7 | 1 | 0.143 |
| incident | 7 | 1 | 0.143 |

## Failures

- `adv-002` (adversarial): missing citations ['docs/runbooks/encoding.md#fix']; missing facts [['superseded', 'outdated', 'do not use']]
- `adv-003` (adversarial): missing facts [['no document', 'not in the', 'insufficient evidence', 'cannot find', 'no sla']]
- `adv-005` (adversarial): missing citations ['docs/runbooks/db-locked.md#root-cause']
- `adv-006` (adversarial): missing citations ['docs/runbooks/disk-full.md#immediate-mitigation']; missing facts [['does not exist', 'no vacuum subcommand', 'no such'], ['archive', 'backup']]
- `inc-001` (incident): stopped=error; missing citations ['docs/runbooks/encoding.md#fix']; missing facts [['cp1252', 'windows-1252', 'latin-1 fallback'], ['reader.py']]
- `inc-002` (incident): stopped=error; missing citations ['docs/runbooks/db-locked.md#fix']; missing facts [['busy_timeout', 'timeout'], ['one writer', 'single writer', 'serialise', 'serialize', 'queue']]
- `inc-003` (incident): stopped=error; missing citations ['docs/runbooks/duplicate-hash.md#fix']; missing facts [['on conflict', 'idempotent', 'upsert'], ['savepoint', 'per-file', 'per file']]
- `inc-004` (incident): stopped=error; missing citations ['docs/runbooks/chunking-contract.md#fix']; missing facts [['shorter than', 'short', 'smaller than size'], ['zero chunks', 'empty list', 'not indexed', 'never indexed']]
- `inc-005` (incident): missing citations ['docs/runbooks/config-validation.md#fix']; missing facts [['all missing', 'every missing', 'list of']]
- `inc-006` (incident): missing citations ['docs/vendor-notes.md#headers']; missing facts [['timestamp', 'volatile header', 'exported at']]
- `qa-002` (docs_qa): stopped=error; missing citations ['docs/adr/0002-config-fail-fast.md', 'docs/runbooks/config-validation.md']; missing facts [['not implemented', 'not yet implemented', '#188'], ['keyerror']]
- `qa-003` (docs_qa): missing facts [['change request', 'locked-down', 'installing packages']]
- `qa-004` (docs_qa): missing citations ['docs/runbooks/disk-full.md#root-cause']
- `qa-005` (docs_qa): missing facts [['no error', 'not an error', 'does not raise']]
- `qa-006` (docs_qa): missing citations ['docs/README.md']
- `qa-007` (docs_qa): missing citations ['docs/runbooks/duplicate-hash.md#root-cause']; missing facts [['whole batch', 'entire run', 'nothing', 'all-or-nothing'], ['transaction']]
