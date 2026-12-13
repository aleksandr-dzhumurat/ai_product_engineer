# LLM integration: Groq digest generation

The pipeline calls an LLM only to write the weekly reading digest. It sends the
last 7 days of `blog post` events to Groq and gets back a Markdown digest
organized by topic, which `tg_pusher.py` then posts to Telegram. Scraping,
deduplication and parsing make no LLM calls.

All LLM code lives in [`llm_client.py`](../llm_client.py).

## Where it is called

| Caller | When | Code |
| --- | --- | --- |
| `digest_watchdog_loop` (background thread in `feed.py`) | Hourly check; it runs once per `run_id`, within 1 h after the `scraping run complete` event | [`feed.py`](../feed.py) |
| `feed.py --generate` | Manual: generates the digest, prints it, sends it to Telegram and exits | [`feed.py`](../feed.py) |

Both paths do the same three steps:

1. `llm_client.validate_credentials()` makes one small `ping` request. A
   rejected key (`groq.AuthenticationError`) raises `RuntimeError` at once.
   Other errors only log a warning, because they may be transient.
2. `load_recent_blog_posts(events_path, days=7)` reads `events_log.jsonl`. Each
   post becomes one JSONL line: `{"link", "title", "publish_date"}`.
3. `llm_client.generate_digest(jsonl_text)` returns the Markdown digest.

```mermaid
sequenceDiagram
    participant Feed as feed.py
    participant LLM as llm_client
    participant Groq as Groq API
    participant TG as tg_pusher
    Feed->>LLM: validate_credentials()
    LLM->>Groq: "ping" (system: "Reply with just: pong")
    Feed->>LLM: generate_digest(JSONL of last 7 days)
    LLM->>Groq: chat.completions (stream) with DIGEST_SYSTEM_PROMPT, model=GROQ_MODEL
    Groq-->>LLM: streamed chunks + usage
    alt quota exhausted and GROQ_FALLBACK_MODEL set
        LLM->>Groq: same request, model=GROQ_FALLBACK_MODEL
    end
    LLM-->>Feed: Markdown (code fence stripped)
    Feed->>TG: send_digest(markdown)
```

If the watchdog fails to generate or send a digest, it does not try again: by
the next hourly check the run is older than the 1 h window. To recover, run
`feed.py --generate` by hand.

## Configuration

Settings are read from `src/scraping/.env`, which is loaded through
`python-dotenv` relative to `llm_client.py`. Variables already exported in the
shell take priority.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GROQ_API_KEY` | none | Required for the digest. Without it, importing the module logs `GROQ_API_KEY is not set` and generation fails. Scraping still works. |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Primary model. |
| `GROQ_FALLBACK_MODEL` | unset | Tried only when the primary model's quota is used up (see below). Ignored if it equals `GROQ_MODEL`. |
| `GROQ_MAX_COMPLETION_TOKENS` | `8192` | `max_completion_tokens` for each request. |
| `GROQ_REASONING_EFFORT` | `medium` | Sent only to models that support it (`openai/gpt-oss*`, `qwen/qwen3*`). Set it to an empty value to turn it off. |

Fixed request parameters: `temperature=1`, `top_p=1`, `stream=True`, plus one
system message and one user message.

## Prompt

`DIGEST_SYSTEM_PROMPT` in `llm_client.py` defines the output:

- a `# Reading digest by topic — <N> articles` heading;
- **Featured — Editor's Choice**: up to 10 picks from at least 6 topics, at most
  2 per topic;
- **eleven fixed topics**, in a fixed order; empty topics are left out;
- each input article appears exactly once among the topics (Featured picks
  appear twice);
- entry format `- [title](url) — annotation — *date*`, with titles copied
  verbatim; dates and annotations are never made up;
- no meta-commentary about the input or the pipeline.

[`digest_by_topic_prompt.md`](digest_by_topic_prompt.md) holds a copy of the
same prompt for running by hand in a chat session. It is a separate copy, not
read by the code: when you change the prompt in `llm_client.py`, update that
file too.

`_strip_code_fence()` removes a ```` ```markdown ```` wrapper if the model adds
one anyway.

## Retries, fallback and errors

`generate()` is wrapped in `backoff.on_exception` (exponential, `max_tries=5`,
`max_time=60` s):

| Error | What happens |
| --- | --- |
| `groq.RateLimitError`, `groq.APIConnectionError`, `groq.InternalServerError` | Retried |
| Empty response with no `content_filter` → `RetryableAPIError` | Retried |
| Any other `groq.APIError` (e.g. `AuthenticationError`, 402) | Not retried; the error is logged and re-raised |
| Empty response with `finish_reason=content_filter` → `BlockedContentError` | Not retried, no fallback; raised to the caller |

`generate_digest()` then tries the models in order, `[GROQ_MODEL,
GROQ_FALLBACK_MODEL]`. It switches to the fallback only on a quota error
(`RateLimitError` or HTTP 402) and only after `generate()`'s own retries have
run out. Any other error is raised right away. If all attempts fail, the
function raises an exception; it never returns the input unchanged.

## Observability

Every request attempt, including each retry and the `ping` check:

- calls `metrics.record_llm_request()`, which increments the `llm.requests`
  counter. It works as a dead-man's switch: if the counter stops growing,
  digest generation has stopped running;
- when Groq reports usage, adds prompt and completion tokens to `llm.tokens`
  (labels `token_type=input|output`, `model`);
- logs one JSON line through `logging`, which ends up in `run.log` and, if
  `GRAFANA_LOGS_TOKEN` is set, in Loki:

  ```json
  {"event": "llm_usage", "provider": "groq", "request_id": "…", "provider_request_id": "…",
   "model": "openai/gpt-oss-20b", "finish_reason": "stop", "duration_ms": 1234.5,
   "usage_available": true, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
  ```

  If Groq returns no usage, the event is `llm_usage_missing` (logged as a
  warning) and contains no token counts; it is never recorded as zero usage.
  Prompts, outputs and credentials are never logged in this event. Error paths
  do log the first 300 characters of the input.

These events go to the application log only, **not** to `events_log.jsonl`.
Metrics require `GRAFANA_CLOUD_TOKEN`; see [`../grafana/README.md`](../grafana/README.md).

## Running it by hand

From `src/scraping`, with `.env` and `DATA_DIR` set:

```bash
.venv/bin/python feed.py --generate
```

This sends the digest to the Telegram channel. To only look at the output,
call the client directly:

```bash
.venv/bin/python - <<'PY'
import json
from feed import load_recent_blog_posts, DEFAULT_EVENTS_LOG_PATH
import llm_client

posts = load_recent_blog_posts(DEFAULT_EVENTS_LOG_PATH, days=7)
jsonl = "\n".join(json.dumps({"link": p["link"], "title": p.get("title", ""),
                              "publish_date": p.get("date", "")}, ensure_ascii=False) for p in posts)
print(llm_client.generate_digest(jsonl))
PY
```

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `GROQ_API_KEY is not set` | Add the key to `src/scraping/.env` (on the server, to the server's `.env`). |
| `GROQ_API_KEY rejected by Groq` | The key is invalid or revoked; create a new one in the Groq console. |
| `Quota exhausted for model=…, falling back to …` | Expected when the primary model hits its rate limit; set `GROQ_FALLBACK_MODEL` to a model with a separate limit. |
| `CONTENT BLOCKED by Groq API` | Look at the input that was logged; blocked content is never retried. |
| Digest cut off | Raise `GROQ_MAX_COMPLETION_TOKENS`; check `finish_reason` in the `llm_usage` log line (`length` means it hit the limit). |
| Digest never arrived after a scheduled run | Look for `digest watchdog:` lines in `run.log`; then run `feed.py --generate` by hand. |
