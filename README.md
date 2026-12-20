# Faultline
evidence-grounded incident agent with an eval harness.

## Configuration

The agent talks to any **OpenAI-compatible** API. Copy `.env.example` to `.env`
and pick one provider.

### Groq (hosted, free tier, no local disk)

1. Create a key at https://console.groq.com/keys
2. In `.env`:

   ```dotenv
   FAULTLINE_BASE_URL="https://api.groq.com/openai/v1"
   FAULTLINE_MODEL="openai/gpt-oss-20b"
   FAULTLINE_API_KEY="gsk_..."
   ```

### Local Ollama (no network, no API billing)

1. Install Ollama and start it: `ollama serve`
2. Pull a model that supports tool calling, e.g. `ollama pull llama3.1`
3. In `.env`:

   ```dotenv
   FAULTLINE_BASE_URL="http://localhost:11434/v1"
   FAULTLINE_MODEL="llama3.1"
   FAULTLINE_API_KEY="ollama"
   ```

### OpenAI cloud

```dotenv
FAULTLINE_BASE_URL="https://api.openai.com/v1"
FAULTLINE_MODEL="gpt-4o-mini"
FAULTLINE_API_KEY="sk-..."
```

`OPENAI_BASE_URL` / `OPENAI_API_KEY` are also accepted as fallbacks.

## Usage

```bash
python -m faultline.agent "nightly ingest failed with a UnicodeDecodeError"
```

## Evaluation

Run evaluation from the repo root. Reports/traces may contain model output; do not
store API keys, full base URLs with query strings, or `.env` contents in reports.

### Dev baseline (tuning only)

```bash
python -m faultline.agent_eval --split dev \
  --prices model_prices.json \
  --judge-cache .faultline/judge_cache.json \
  --json reports/agent-dev-baseline.json \
  --trace-dir traces/dev-baseline
```

This writes:
- `reports/agent-dev-baseline.json` (machine-readable report)
- `reports/agent-dev-baseline.md` (summary)
- `traces/dev-baseline/*.jsonl` (per-case traces)
- `reports/runs.jsonl` (append-only run metadata; host-only base URL, no secrets)

### Replay (no LLM calls)

Score a previously recorded agent report without calling a model:

```bash
python -m faultline.agent_eval --replay reports/agent-dev-baseline.json \
  --split dev \
  --prices model_prices.json \
  --json reports/agent-dev-baseline-replay.json
```

### Holdout milestone (run once)

Only after dev performance is stable:

```bash
python -m faultline.agent_eval --split holdout \
  --prices model_prices.json \
  --judge-cache .faultline/judge_cache.json \
  --json reports/agent-holdout-v1.json \
  --trace-dir traces/holdout-v1
```

Do not tune or iterate on holdout results.

### Tests

```bash
python -m unittest discover -s tests -t .
```

## CI

`.github/workflows/ci.yml` runs on every push and pull request with Python 3.12
on Ubuntu. It installs only the dependencies in `pyproject.toml`, runs the unit
tests, builds the retrieval index, then applies two offline gates:

- dev retrieval `recall@5` must be at least `0.82`
- replay of `fixtures/replay/agent-dev-v1.json` must keep pass rate `>= 0.35`
  and citation validity `>= 0.737`

Replay and gates make no LLM/API calls and use no secrets.

