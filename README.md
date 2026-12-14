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
python -m faultline.agent_eval --split dev --no-judge
```
