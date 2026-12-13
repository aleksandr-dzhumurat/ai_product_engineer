import logging
import json
import os
import re
import time
from collections import deque
from uuid import uuid4
from dataclasses import dataclass
from pathlib import Path

import backoff
import groq
from dotenv import load_dotenv
from groq import Groq

from metrics import configure_otlp_logging, record_llm_request, record_llm_tokens

log = logging.getLogger(__name__)

# Anchored to this file's own directory (not CWD) so it always loads
# src/scraping/.env specifically - never a different .env picked up by
# accident depending on where the script happens to be invoked from (e.g.
# src/scraping/data/newsfeed/.env, an unrelated project). Doesn't override
# a var already exported in the shell.
load_dotenv(Path(__file__).with_name(".env"))

g_client: Groq | None = None


class Config:
    GROQ_API_KEY: str = os.environ.get("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
    GROQ_FALLBACK_MODEL: str | None = os.environ.get("GROQ_FALLBACK_MODEL") or None
    GROQ_MAX_COMPLETION_TOKENS: int = int(os.environ.get("GROQ_MAX_COMPLETION_TOKENS", "8192"))
    GROQ_TPM_LIMIT: int = int(os.environ.get("GROQ_TPM_LIMIT", "8000"))
    GROQ_BATCH_MAX_COMPLETION_TOKENS: int = int(
        os.environ.get("GROQ_BATCH_MAX_COMPLETION_TOKENS", "3500")
    )
    GROQ_REASONING_EFFORT: str | None = os.environ.get("GROQ_REASONING_EFFORT", "medium") or None


config = Config()
if not config.GROQ_API_KEY:
    log.warning("GROQ_API_KEY is not set - digest generation will fail")


# Custom exceptions for better error handling
class RetryableAPIError(Exception):
    """Raised for transient API errors that can be retried (timeout, rate limit, etc)"""


class BlockedContentError(Exception):
    """Raised when content is blocked - should NOT be retried"""


@dataclass
class GenAIResponse:
    text: str
    model: str
    finish_reason: str | None = None


_TOKEN_WINDOW_SECONDS = 60.0
_TOKEN_BUDGET_UTILIZATION = 0.9
_MAX_ARTICLES_PER_BATCH = 20


class _TokenBudget:
    def __init__(self, tokens_per_minute: int):
        if tokens_per_minute <= 0:
            raise ValueError("GROQ_TPM_LIMIT must be a positive integer")
        self.limit = int(tokens_per_minute * _TOKEN_BUDGET_UTILIZATION)
        self._reservations: deque[tuple[float, int]] = deque()

    def wait_for_tokens(self, token_count: int) -> None:
        if token_count > self.limit:
            raise ValueError(
                f"Estimated request size ({token_count} tokens) exceeds the "
                f"safe Groq TPM budget ({self.limit}); reduce batch size or "
                "raise GROQ_TPM_LIMIT for a model/account with a higher limit"
            )

        while True:
            now = time.monotonic()
            while self._reservations and now - self._reservations[0][0] >= _TOKEN_WINDOW_SECONDS:
                self._reservations.popleft()

            used_tokens = sum(tokens for _, tokens in self._reservations)
            if used_tokens + token_count <= self.limit:
                self._reservations.append((now, token_count))
                return

            wait_seconds = _TOKEN_WINDOW_SECONDS - (now - self._reservations[0][0])
            log.info(
                "Groq TPM budget reached (%d/%d estimated tokens); waiting %.1fs",
                used_tokens,
                self.limit,
                wait_seconds,
            )
            time.sleep(max(wait_seconds, 0.1))


def _estimate_tokens(text: str) -> int:
    """Conservative rough estimate without adding a model-specific tokenizer dependency."""
    ascii_characters = sum(character.isascii() for character in text)
    non_ascii_characters = len(text) - ascii_characters
    rough_tokens = (ascii_characters + 3) // 4 + non_ascii_characters
    return (rough_tokens * 115 + 99) // 100


def _estimate_request_tokens(
    user_prompt: str, system_prompt: str, max_completion_tokens: int,
) -> int:
    return (
        _estimate_tokens(system_prompt)
        + _estimate_tokens(user_prompt)
        + max_completion_tokens
    )


def _split_jsonl_into_batches(
    jsonl_text: str,
    max_completion_tokens: int,
    tokens_per_minute: int,
) -> list[list[str]]:
    lines = [line for line in jsonl_text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Cannot generate a digest without article records")
    for line in lines:
        try:
            article = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError("Digest input contains an invalid JSONL article") from exc
        if not isinstance(article, dict) or not isinstance(article.get("link"), str):
            raise ValueError("Every digest article must contain a string link")

    budget = int(tokens_per_minute * _TOKEN_BUDGET_UTILIZATION)
    system_tokens = _estimate_tokens(DIGEST_SYSTEM_PROMPT)
    fixed_tokens = system_tokens + max_completion_tokens
    if fixed_tokens >= budget:
        raise ValueError(
            "The digest instructions and completion limit exceed the safe "
            "Groq TPM budget; lower GROQ_BATCH_MAX_COMPLETION_TOKENS or raise "
            "GROQ_TPM_LIMIT"
        )

    batches: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        candidate = current + [line]
        candidate_prompt = "\n".join(candidate)
        candidate_tokens = fixed_tokens + _estimate_tokens(candidate_prompt)
        if current and (
            len(candidate) > _MAX_ARTICLES_PER_BATCH or candidate_tokens > budget
        ):
            batches.append(current)
            current = [line]
            candidate_tokens = fixed_tokens + _estimate_tokens(line)
        else:
            current = candidate

        if candidate_tokens > budget:
            raise ValueError(
                "A single article exceeds the safe Groq TPM budget; "
                "shorten that record or raise GROQ_TPM_LIMIT"
            )

    if current:
        batches.append(current)
    return batches


def _is_tpm_limit_error(exc: Exception) -> bool:
    if not isinstance(exc, groq.APIStatusError) or exc.status_code != 413:
        return False
    body = exc.body
    if not isinstance(body, dict):
        return False
    error = body.get("error")
    return isinstance(error, dict) and error.get("code") == "rate_limit_exceeded"


def _topic_headings() -> dict[int, str]:
    headings: dict[int, str] = {}
    for line in DIGEST_SYSTEM_PROMPT.splitlines():
        match = re.match(r"^(\d+)\.\s+\*\*(.+?)\*\*", line)
        if match:
            number = int(match.group(1))
            headings[number] = f"{number}. {match.group(2)}"
    return headings


def _parse_digest_sections(markdown_text: str) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    heading: str | None = None
    body: list[str] = []
    for line in _strip_code_fence(markdown_text).splitlines():
        if line.startswith("## "):
            if heading is not None:
                sections.append((heading, body))
            heading = line[3:].strip()
            body = []
        elif heading is not None:
            body.append(line)
    if heading is not None:
        sections.append((heading, body))
    return sections


def _batch_has_complete_article_coverage(lines: list[str], digest: str) -> bool:
    topic_content = "\n".join(
        "\n".join(body)
        for heading, body in _parse_digest_sections(digest)
        if re.match(r"^\d+\.", heading)
    )
    for line in lines:
        try:
            article = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError("Digest input contains an invalid JSONL article") from exc
        if not isinstance(article, dict) or not isinstance(article.get("link"), str):
            raise ValueError("Every digest article must contain a string link")
        if topic_content.count(f"]({article['link']})") != 1:
            return False
    return True


def _select_featured_entries(candidates: list[str]) -> list[str]:
    by_topic: dict[str, list[str]] = {}
    seen: set[str] = set()
    for entry in candidates:
        match = re.match(r"^- \*\*\[([^\]]+)\]\*\*", entry)
        if not match or entry in seen:
            continue
        seen.add(entry)
        by_topic.setdefault(match.group(1), []).append(entry)

    selected: list[str] = []
    for rank in range(2):
        for entries in by_topic.values():
            if rank < len(entries):
                selected.append(entries[rank])
                if len(selected) == 10:
                    return selected
    return selected


def _merge_digest_batches(partial_digests: list[str], article_count: int) -> str:
    topic_headings = _topic_headings()
    topic_bodies: dict[int, list[str]] = {}
    featured_candidates: list[str] = []

    for digest in partial_digests:
        found_topic = False
        for heading, body in _parse_digest_sections(digest):
            if heading.lower().startswith("featured"):
                featured_candidates.extend(
                    line.strip() for line in body if line.strip().startswith("- **[")
                )
                continue
            match = re.match(r"^(\d+)\.", heading)
            if match and int(match.group(1)) in topic_headings:
                topic_bodies.setdefault(int(match.group(1)), []).extend(body)
                found_topic = True
        if not found_topic:
            raise ValueError("Groq returned a digest batch with no numbered topic sections")

    lines = [
        f"# Reading digest by topic — {article_count} articles",
        "",
        "## Featured — Editor's Choice",
        "",
        f"*{article_count} articles total — full topic breakdown in the comments below.*",
    ]
    lines.extend(_select_featured_entries(featured_candidates))

    for number, heading in topic_headings.items():
        body = topic_bodies.get(number, [])
        content: list[str] = []
        seen_subheadings: set[str] = set()
        for line in body:
            stripped = line.strip()
            if stripped.startswith("**") and not stripped.startswith("- **"):
                if stripped in seen_subheadings:
                    continue
                seen_subheadings.add(stripped)
            content.append(line)
        while content and not content[0].strip():
            content.pop(0)
        while content and not content[-1].strip():
            content.pop()
        if content:
            lines.extend(["", f"## {heading}", "", *content])

    return "\n".join(lines)


def get_client() -> Groq:
    global g_client
    if g_client is None:
        g_client = Groq(api_key=config.GROQ_API_KEY)
    return g_client


def validate_credentials() -> None:
    """Make one minimal Groq call at startup so a bad/expired
    GROQ_API_KEY aborts immediately with a clear error, instead of only
    surfacing later inside a generate_digest() call."""
    try:
        generate(
            get_client(),
            "ping",
            system_prompt="Reply with just: pong",
            max_completion_tokens=16,
            reasoning_effort="low",
        )
    except Exception as e:
        if _is_invalid_key_error(e):
            raise RuntimeError(f"GROQ_API_KEY rejected by Groq ({config.GROQ_MODEL}): {e}") from e
        log.warning(
            "⚠️  Groq credential check failed with a non-auth error (%s: %s) - continuing, this may be transient",
            type(e).__name__, e,
        )


def _is_invalid_key_error(exc: Exception) -> bool:
    return isinstance(exc, groq.AuthenticationError)


def _is_quota_exhausted_error(exc: Exception) -> bool:
    return isinstance(exc, groq.RateLimitError) or (
        isinstance(exc, groq.APIStatusError) and getattr(exc, "status_code", None) == 402
    ) or _is_tpm_limit_error(exc)


def _supports_reasoning_effort(model: str) -> bool:
    return model.startswith(("openai/gpt-oss", "qwen/qwen3"))


def _log_giveup(details) -> None:
    exc = details["exception"]
    if _is_invalid_key_error(exc):
        log.error("🔑 GROQ_API_KEY is invalid or rejected by Groq — check the key in .env. Details: %s", exc)
    else:
        log.error("❌ All %d Groq attempts failed: %s", details["tries"], exc)


@backoff.on_exception(
    backoff.expo,
    (RetryableAPIError, groq.APIError),
    max_tries=5,
    max_time=60,
    giveup=lambda e: isinstance(e, groq.APIError)
    and not isinstance(e, (groq.RateLimitError, groq.APIConnectionError, groq.InternalServerError)),
    on_giveup=_log_giveup,
)
def generate(
    api_client: Groq,
    user_prompt: str,
    system_prompt: str,
    model: str | None = None,
    max_completion_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> GenAIResponse:
    # Also support direct CLI/library calls that do not enter through feed.py.
    configure_otlp_logging()
    started = time.perf_counter()
    request_id = uuid4().hex  # one ID per API attempt, including backoff retries
    record_llm_request()  # dead-man's-switch heartbeat - see metrics.py
    model = model or config.GROQ_MODEL

    request_kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 1,
        "max_completion_tokens": (
            max_completion_tokens
            if max_completion_tokens is not None
            else config.GROQ_MAX_COMPLETION_TOKENS
        ),
        "top_p": 1,
        "stream": True,
        "stop": None,
    }
    effective_reasoning_effort = reasoning_effort or config.GROQ_REASONING_EFFORT
    if effective_reasoning_effort and _supports_reasoning_effort(model):
        request_kwargs["reasoning_effort"] = effective_reasoning_effort

    completion = api_client.chat.completions.create(**request_kwargs)
    if completion is None:
        log.error("❌ API returned None response. Input text (first 300 chars): %s", user_prompt[:300])
        raise RetryableAPIError("API returned None response")

    parts: list[str] = []
    finish_reason: str | None = None
    usage = None
    provider_request_id = None

    for chunk in completion:
        provider_request_id = getattr(chunk, "id", None) or provider_request_id
        choice = chunk.choices[0] if chunk.choices else None
        if choice is not None:
            if choice.delta and choice.delta.content:
                parts.append(choice.delta.content)
            if choice.finish_reason:
                finish_reason = choice.finish_reason
        x_groq = getattr(chunk, "x_groq", None)
        if x_groq is not None and getattr(x_groq, "usage", None) is not None:
            usage = x_groq.usage
        elif getattr(chunk, "usage", None) is not None:
            usage = chunk.usage

    # Account for provider-reported usage even if the response is empty/blocked.
    # Do not include prompts, generated content or credentials in this event.
    event = {
        "event": "llm_usage" if usage is not None else "llm_usage_missing",
        "provider": "groq",
        "request_id": request_id,
        "provider_request_id": provider_request_id,
        "model": model,
        "finish_reason": finish_reason,
        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        "usage_available": usage is not None,
    }
    if usage is not None:
        event.update(prompt_tokens=usage.prompt_tokens,
                     completion_tokens=usage.completion_tokens,
                     total_tokens=usage.total_tokens)
        log.info(json.dumps(event, ensure_ascii=False))
        record_llm_tokens(usage.prompt_tokens, usage.completion_tokens, model=model)
    else:
        # Unknown usage is not zero consumption; do not invent token counts.
        log.warning(json.dumps(event, ensure_ascii=False))

    response_text = "".join(parts)
    if not response_text:
        reason = finish_reason or "unknown"
        if reason == "content_filter":
            log.warning(
                "⚠️  CONTENT BLOCKED by Groq API. Input text (first 300 chars): %s",
                user_prompt[:300],
            )
            # Don't retry blocked content - it's permanent
            raise BlockedContentError(f"Content blocked: {reason}")
        if reason == "length":
            log.warning(
                "Groq exhausted the completion token limit before returning text; "
                "the caller can split the request and retry"
            )
            return GenAIResponse(text="", model=model, finish_reason=finish_reason)
        log.error("❌ No text in response, finish_reason=%s. Input text (first 300 chars): %s", reason, user_prompt[:300])
        raise RetryableAPIError("API returned response without text")

    return GenAIResponse(
        text=response_text,
        model=model,
        finish_reason=finish_reason,
    )


DIGEST_SYSTEM_PROMPT = """

You will receive a JSONL file. Each line is one article:

```json
{"link": "https://...", "title": "Article title"}
```

Records may also carry `publish_date` (ISO `YYYY-MM-DD`) and `source`. Extra fields are ignored.

**Your task:** produce a single Markdown document that organizes every article into topics, so the list can be read and used as a reading list.

## Output structure

```markdown
# Reading digest by topic — <N> articles

## Featured — Editor's Choice

*<N> articles total — full topic breakdown in the comments below.*

- **[Data engineering & analytics]** [Exact title from the input](https://url) — one clause of annotation — *Sep 4*
…

## 1. Agents in production — architecture & patterns

- [Exact title from the input](https://url) — one clause of annotation, only if you know the content — *Sep 4*
- [Another exact title](https://url) — *Sep 3*
…
```

Nothing before the `#` heading. Nothing after the last topic.

## Featured — Editor's Choice

Immediately after the title, before the numbered topics, pick up to 10 of the single most interesting articles in the whole batch - the ones a working ML/product engineer would want to read first: substantial technical content, a concrete finding or number, genuine novelty. Not routine releases, patch notes, or marketing. If fewer than 10 articles clear that bar, include fewer - never pad with weaker picks to reach 10.

Right after the "## Featured — Editor's Choice" heading, on its own line before the entries, state the total article count (the same `<N>` as the title) and point to the topics below, e.g. `*73 articles total — full topic breakdown in the comments below.*` - this is the only message a reader necessarily sees, so it needs to say how much more is in the comments.

Spread the picks across **at least 6 different topics** (no more than 2 picks from the same topic), so Featured isn't dominated by whichever topic happened to have the most articles this week.

Format each Featured entry as `- **[<topic>]** [<title>](<url>) — <annotation> — *<date>*`: the same as a normal entry (see Entry format below), with **[<topic>]** - the topic's name only, without its leading number, e.g. `**[Data engineering & analytics]**` - inserted as its own bracketed label right before the title link, so a reader can tell which topic a pick came from without leaving Featured.

A Featured article **also** appears in its normal numbered topic section below - this is the one exception to "every record appears exactly once" in the routing rules. Featured is a curated highlight reel layered on top of the complete topic listing, not a replacement for it.

## The eleven topics

Use these headings verbatim, in this order. Omit a topic entirely if no article belongs to it — never emit an empty section.

1. **Agents in production — architecture & patterns** — how agents are built, deployed, supervised, given memory, kept reliable. Case studies of agents doing real work.
2. **Agent platforms & tooling** — frameworks, SDKs, harnesses, agent runtimes, observability and evaluation tooling for agents.
3. **Cost & efficiency of LLM systems** — token spend, FinOps, model routing for cost, GPU sizing, utilization, small-model substitution.
4. **Inference & serving** — KV cache, batching, quantization at serve time, speculative decoding, routing for latency, edge deployment, model availability announcements.
5. **Training & fine-tuning** — pre-training, RL/GRPO, LoRA, distillation, pruning, quantization-aware training, context length, training frameworks.
6. **RAG, search & knowledge** — retrieval, embeddings, rerankers, vector and graph databases, document extraction, knowledge graphs, hybrid search.
7. **Data engineering & analytics** — pipelines, warehouses, lakehouses, streaming, orchestration, BI, data governance and quality.
8. **Platform & infrastructure** — databases, Kubernetes, networking, storage, GPU/CUDA programming, benchmarks, observability of systems.
9. **Foundation models & research** — model releases and research results, evaluation and benchmark methodology, applied science.
10. **Security & safety** — attacks, defences, model safety, alignment, identity, privacy, compliance.
11. **Practice, teaching material & news** — how engineering work is changing, explainers and tutorials worth teaching from, releases, customer stories, corporate announcements.

**Routing rules**

- Every input record appears **exactly once** among the numbered topics (Featured entries additionally appear there too - see above). No duplicates, no omissions.
- If an article spans two topics, file it under the one a reader would look in first. Do not cross-reference.
- Vendor product announcements go to the topic of the product, not to topic 11. Topic 11 takes only pure corporate/customer/marketing news with no technical content.
- If a title is empty or unusable, derive a readable title from the URL slug and place it normally.

## Ordering

Within each topic, order by **usefulness to a working ML/product engineer**: substantial engineering write-ups first, vendor announcements and marketing last. Not by date, not by source.

Within topic 11, keep three labelled groups in this order, as bold sub-headings: **Practice & the changing job**, **Teaching material**, **Releases & corporate news**.

## Entry format

- `- [<title>](<url>) — <annotation> — *<date>*`
- **Date**: italic, goes **last** on the line, after the annotation. Use `publish_date` if the record has one, formatted `Sep 4` / `Aug 31`. **If the record has no date, omit the date and the preceding em dash entirely.** Never guess a date, never infer one from the URL unless the URL literally contains one.
- **Title**: copy from the input verbatim. Fix only obvious mojibake and trailing ellipses. Do not rewrite, shorten, or sentence-case.
- **Annotation**: one clause, ideally with a concrete number, in **bold** if it is the point of the article (`**95% reliability vs 65% single-shot**`). Omit it whenever you would otherwise be guessing - but if the date is present, keep the em dash before it regardless (`... — *Sep 4*`), so the date doesn't look glued to the title.

## Compact runs

When five or more entries in a topic are routine variations on one thing — patch releases, regional availability, customer stories — collapse them into a single bullet with `·` separators instead of one bullet each:

```markdown
- Availability: [Title A](url) · [Title B](url) · [Title C](url)
```

Use this to keep signal-heavy entries visible. Never collapse an article that carries a real technical finding.

## Hard constraints

**Accuracy.** Annotate only from knowledge you actually have about the article. Never invent a metric, finding, company name or claim. An entry with no annotation is correct and preferred over an entry with a speculative one. Do not fetch pages; work from what you are given plus what you already know.

**No meta-analysis.** The document contains articles, nothing else. Specifically, do not include:

- any section about data quality, feed health, extraction failures, or the input file
- counts or statistics about the input (how many records, how many titles were empty, how many per source)
- markers such as *(title mine)*, *(from slug)*, *(unverified)*
- notes about duplicates, dead links, junk URLs, stale entries or suspicious dates
- comparisons to previous runs, or what changed since last time
- recommendations about the crawler or pipeline
- a preamble explaining what you did, or a closing summary

If a record looks like a navigation page, duplicate or otherwise unusable, include it in its best-fitting topic without comment. Never omit an input record.

**Length.** No cap. Include every article.
"""


def _strip_code_fence(text: str) -> str:
    """Some models wrap Markdown output in a ```markdown ... ``` fence
    despite DIGEST_SYSTEM_PROMPT saying not to - strip it if present so
    every consumer (print, Telegram, a saved file) gets plain Markdown."""
    text = text.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    return text


def _generate_digest_batch(
    client: Groq,
    lines: list[str],
    models_to_try: list[str],
    max_completion_tokens: int,
    token_budget: _TokenBudget,
) -> list[str]:
    user_prompt = "\n".join(lines)
    estimated_tokens = _estimate_request_tokens(
        user_prompt,
        DIGEST_SYSTEM_PROMPT,
        max_completion_tokens,
    )

    response: GenAIResponse | None = None
    for index, model in enumerate(models_to_try):
        token_budget.wait_for_tokens(estimated_tokens)
        try:
            response = generate(
                client,
                user_prompt,
                system_prompt=DIGEST_SYSTEM_PROMPT,
                model=model,
                max_completion_tokens=max_completion_tokens,
                reasoning_effort="low",
            )
            if response is None:
                raise RetryableAPIError(f"LLM returned no text (model={model})")
            break
        except BlockedContentError:
            raise
        except Exception as exc:
            if _is_quota_exhausted_error(exc) and index < len(models_to_try) - 1:
                log.warning(
                    "Groq token/rate limit reached for model=%s; trying fallback model=%s",
                    model,
                    models_to_try[index + 1],
                )
                continue
            log.error(
                "Error in generate_digest batch (model=%s): %s: %s",
                model,
                type(exc).__name__,
                exc,
            )
            if _is_tpm_limit_error(exc) and len(lines) > 1:
                log.warning(
                    "Groq rejected a digest batch of %d articles for TPM; splitting it",
                    len(lines),
                )
                midpoint = len(lines) // 2
                return _generate_digest_batch(
                    client,
                    lines[:midpoint],
                    models_to_try,
                    max_completion_tokens,
                    token_budget,
                ) + _generate_digest_batch(
                    client,
                    lines[midpoint:],
                    models_to_try,
                    max_completion_tokens,
                    token_budget,
                )
            raise

    if response is None:
        raise RuntimeError("Digest generation completed without a model response")
    if response.finish_reason == "length" or not response.text:
        if len(lines) <= 1:
            raise RuntimeError(
                "Groq truncated the digest for a single article; increase "
                "GROQ_BATCH_MAX_COMPLETION_TOKENS"
            )
        log.warning(
            "Groq truncated a digest batch of %d articles; splitting it",
            len(lines),
        )
        midpoint = len(lines) // 2
        return _generate_digest_batch(
            client,
            lines[:midpoint],
            models_to_try,
            max_completion_tokens,
            token_budget,
        ) + _generate_digest_batch(
            client,
            lines[midpoint:],
            models_to_try,
            max_completion_tokens,
            token_budget,
        )
    if not _batch_has_complete_article_coverage(lines, response.text):
        if len(lines) <= 1:
            raise ValueError(
                "Groq's topic sections did not include exactly one copy of the input article"
            )
        log.warning(
            "Groq digest batch of %d articles omitted or duplicated topic entries; splitting it",
            len(lines),
        )
        midpoint = len(lines) // 2
        return _generate_digest_batch(
            client,
            lines[:midpoint],
            models_to_try,
            max_completion_tokens,
            token_budget,
        ) + _generate_digest_batch(
            client,
            lines[midpoint:],
            models_to_try,
            max_completion_tokens,
            token_budget,
        )
    return [_strip_code_fence(response.text)]


def generate_digest(jsonl_text: str) -> str:
    """Generate a full digest in bounded batches that respect Groq's TPM limit.

    Each request receives a disjoint set of articles. The partial topic sections
    are combined locally, so the complete article list is never sent back to
    Groq for a second synthesis pass.
    """
    client = get_client()
    models_to_try = [config.GROQ_MODEL]
    if config.GROQ_FALLBACK_MODEL and config.GROQ_FALLBACK_MODEL != config.GROQ_MODEL:
        models_to_try.append(config.GROQ_FALLBACK_MODEL)

    lines = [line for line in jsonl_text.splitlines() if line.strip()]
    max_completion_tokens = config.GROQ_BATCH_MAX_COMPLETION_TOKENS
    batches = _split_jsonl_into_batches(
        jsonl_text,
        max_completion_tokens,
        config.GROQ_TPM_LIMIT,
    )
    token_budget = _TokenBudget(config.GROQ_TPM_LIMIT)

    partial_digests: list[str] = []
    for batch_number, batch in enumerate(batches, start=1):
        log.info(
            "Generating digest batch %d/%d (%d articles)",
            batch_number,
            len(batches),
            len(batch),
        )
        partial_digests.extend(
            _generate_digest_batch(
                client,
                batch,
                models_to_try,
                max_completion_tokens,
                token_budget,
            )
        )

    return _merge_digest_batches(partial_digests, len(lines))
