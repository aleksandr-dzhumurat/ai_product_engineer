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
3. `llm_client.generate_digest(jsonl_text)` splits large inputs into bounded
   batches and combines the returned topic sections locally. Featured entries
   are merged with a two-per-topic cap, so the complete article list is not
   sent to Groq a second time. If a batch is rejected or truncated, only that
   batch is retried as smaller parts. Digest and credential-check calls use
   `reasoning_effort=low` on supported reasoning models so completion tokens
   remain available for the Markdown result.
   Requests are paced against the configured TPM budget; a batch is split
   again if Groq reports a token-limit response or truncates its output.

### Batch generation and recovery

The request is intentionally split into disjoint article batches. Each batch
is sent once and the topic sections are combined locally; there is no second
full-list synthesis request.

```mermaid
flowchart TD
    Input["JSONL: blog posts from last 7 days"] --> Validate["Validate each record<br/>as JSON with a link"]
    Validate --> Size["Estimate request tokens<br/>including prompt and completion cap"]
    Size --> Split["Create disjoint batches<br/>within TPM budget and article-count cap"]
    Split --> Next{"Another batch?"}
    Next -->|yes| Wait["Reserve estimated tokens<br/>in rolling 60-second window"]
    Wait --> Call["Groq request<br/>reasoning_effort=low"]
    Call --> Result{"Response status"}

    Result -->|quota error, fallback configured| Fallback["Retry same batch<br/>with fallback model"]
    Result -->|413 TPM, no fallback| TooLarge{"More than one article?"}
    Result -->|429 or 402, no fallback| Fail
    Result -->|finish_reason=length| TooLarge
    Result -->|missing or duplicate article links| TooLarge
    Fallback --> FallbackResult{"Fallback response"}
    FallbackResult -->|complete and valid| Keep
    FallbackResult -->|413 TPM, truncated or missing links| TooLarge
    FallbackResult -->|other error| Fail
    TooLarge -->|yes| Halve["Split only this batch<br/>into smaller sub-batches"]
    Halve --> Wait
    TooLarge -->|no| Fail["Raise an explicit error;<br/>do not return an incomplete digest"]
    Result -->|all article links occur once<br/>in numbered topics| Keep["Keep partial topic sections"]
    Keep --> Next

    Next -->|no| Merge["Merge topics and Featured locally"]
    Merge --> Return["Return complete Markdown digest"]

    style Fail fill:#ffebee,stroke:#c62828
    style Return fill:#e8f5e9,stroke:#2e7d32
```

The token limiter reserves a conservative estimate before each request. If
the estimate would exceed 90% of `GROQ_TPM_LIMIT` during the rolling window,
it waits for older reservations to expire. This can make a large digest take
several minutes; a Telegram send does not begin until all batches have been
validated and merged.

### End-to-end call sequence

```mermaid
sequenceDiagram
    participant Scheduler as feed.py scheduler
    participant Watchdog as digest_watchdog_loop
    participant Manual as feed.py --generate
    participant Log as events_log.jsonl
    participant LLM as llm_client
    participant Groq as Groq API
    participant TG as tg_pusher
    participant Channel as Telegram channel
    participant Group as linked discussion group

    Scheduler->>Log: run_scrape_cycle() writes blog post events
    Scheduler->>Log: push scraping run complete
    loop once per hour
        Watchdog->>Log: find recent run completion
        alt completion is < 1 hour old and not sent
            Watchdog->>LLM: validate credentials, load last 7 days
        else no eligible run
            Watchdog->>Watchdog: wait for next hourly check
        end
    end
    Manual->>LLM: validate credentials, load last 7 days
    LLM->>Groq: ping (low reasoning)
    LLM->>LLM: split JSONL into bounded batches
    loop each batch and any smaller retries
        LLM->>LLM: wait for rolling TPM budget
        LLM->>Groq: stream digest batch (low reasoning)
        Groq-->>LLM: text, finish reason, token usage
        opt quota fallback, TPM rejection, truncation or missing links
            LLM->>LLM: try fallback or split this batch
        end
    end
    LLM->>LLM: merge topic sections and Featured locally
    LLM-->>Watchdog: complete Markdown digest
    LLM-->>Manual: complete Markdown digest
    Watchdog->>TG: send_digest(markdown)
    Manual->>TG: send_digest(markdown)
    TG->>Channel: sendMessage(Featured root post)
    Channel-->>Group: linked discussion auto-forwards root post
    TG->>Group: send topic comments replying to forwarded root
    TG->>Log: one tg_message_sent event per message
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
| `GROQ_MAX_COMPLETION_TOKENS` | `8192` | `max_completion_tokens` for direct `generate()` calls. |
| `GROQ_TPM_LIMIT` | `8000` | Estimated per-minute token allowance; each digest batch uses at most 90% of it, with a rolling 60-second limiter. Set this to the model/account's actual limit. |
| `GROQ_BATCH_MAX_COMPLETION_TOKENS` | `3500` | Completion limit for each digest batch. Lower it if batches are still rejected; raise it if output is truncated. |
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
| HTTP 413 with `rate_limit_exceeded` | The digest batch is divided and retried as smaller requests. |
| Empty response with no `content_filter` → `RetryableAPIError` | Retried |
| Any other `groq.APIError` (e.g. `AuthenticationError`, 402) | Not retried; the error is logged and re-raised |
| Empty response with `finish_reason=content_filter` → `BlockedContentError` | Not retried, no fallback; raised to the caller |

`generate_digest()` then tries the models in order, `[GROQ_MODEL,
GROQ_FALLBACK_MODEL]`. It switches to the fallback on a quota error
(`RateLimitError`, HTTP 402, or a token-TPM HTTP 413) and only after
`generate()`'s own retries have run out. If a batch still exceeds the TPM cap,
or its completion is truncated, it is divided into smaller batches. Any
unrecoverable error is raised; the function never returns the input unchanged.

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
| `Estimated request size ... exceeds ... budget` | Check `GROQ_TPM_LIMIT` against the actual model/account limit; lower `GROQ_BATCH_MAX_COMPLETION_TOKENS` if appropriate. |
| `CONTENT BLOCKED by Groq API` | Look at the input that was logged; blocked content is never retried. |
| Digest cut off | Raise `GROQ_MAX_COMPLETION_TOKENS`; check `finish_reason` in the `llm_usage` log line (`length` means it hit the limit). |
| Digest never arrived after a scheduled run | Look for `digest watchdog:` lines in `run.log`; then run `feed.py --generate` by hand. |
