"""Extract the 13 weekly course entries from README.md into course_syllabis.jsonl.

Usage:
    python3 src/extract_course_syllabus.py
    python3 src/extract_course_syllabus.py --readme README.md --output course_syllabis.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from urllib.parse import quote

DEFAULT_BASE_URL = "https://aleksandr-dzhumurat.github.io/ai_product_engineer/#/?id="
SYLLABUS_SECTION_HEADER = "# Структура курса"
WEEK_HEADING_RE = re.compile(r"^##\s+Неделя\s+(\d+)(?:\s*\([^)]*\))?:\s*(.+?)\s*$")
IMAGE_LINK_RE = re.compile(r"\[!\[([^\]]*)\]\([^)]+\)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
DOCSIFY_PUNCT_RE = re.compile(r"[\u2000-\u206F\u2E00-\u2E7F\\'\"!#$%&()*+,./:;<=>?@\[\]^`{|}~]")


def docsify_slugify(heading: str) -> str:
    """Replicate Docsify's heading slugifier (lowercase ASCII, strip punctuation, spaces -> '-')."""
    slug = heading.strip()
    slug = re.sub(r"[A-Z]", lambda m: m.group(0).lower(), slug)
    slug = DOCSIFY_PUNCT_RE.sub("", slug)
    slug = re.sub(r"\s", "-", slug)
    return slug


def build_week_url(heading: str, base_url: str = DEFAULT_BASE_URL) -> str:
    """Build the Docsify anchor URL for a weekly heading."""
    return f"{base_url}{quote(docsify_slugify(heading), safe='-')}"


def _extract_links(text: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return (standard_links, video_links) extracted from a markdown fragment."""
    videos: list[dict[str, str]] = []
    seen_videos: set[str] = set()

    def _collect_video(match: re.Match[str]) -> str:
        title, url = match.group(1).strip(), match.group(2).strip()
        if url not in seen_videos:
            seen_videos.add(url)
            videos.append({"title": title, "url": url})
        return ""

    cleaned = IMAGE_LINK_RE.sub(_collect_video, text)

    links: list[dict[str, str]] = []
    seen_links: set[str] = set()
    for match in MARKDOWN_LINK_RE.finditer(cleaned):
        title, url = match.group(1).strip(), match.group(2).strip()
        if url not in seen_links:
            seen_links.add(url)
            links.append({"title": title, "url": url})

    return links, videos


def _extract_section_body(readme_text: str) -> str:
    """Slice out lines between '# Структура курса' and the next level-1 heading."""
    lines = readme_text.splitlines()
    start_idx = None
    for idx, line in enumerate(lines):
        if line.strip() == SYLLABUS_SECTION_HEADER:
            start_idx = idx + 1
            break
    if start_idx is None:
        raise ValueError(f"Section '{SYLLABUS_SECTION_HEADER}' not found in README")

    end_idx = len(lines)
    for idx in range(start_idx, len(lines)):
        if re.match(r"^#\s+", lines[idx]):
            end_idx = idx
            break
    return "\n".join(lines[start_idx:end_idx])


def _merge_unique(existing: list[dict[str, str]], new_items: list[dict[str, str]]) -> None:
    seen = {item["url"] for item in existing}
    for item in new_items:
        if item["url"] not in seen:
            seen.add(item["url"])
            existing.append(item)


def parse_syllabus(readme_text: str, base_url: str = DEFAULT_BASE_URL) -> list[dict]:
    """Parse '# Структура курса' into one entry per week (grouped by week number)."""
    section_body = _extract_section_body(readme_text)
    blocks: list[tuple[int, str, str, list[str]]] = []

    current: tuple[int, str, str, list[str]] | None = None
    for line in section_body.splitlines():
        match = WEEK_HEADING_RE.match(line)
        if match:
            if current is not None:
                blocks.append(current)
            week_num = int(match.group(1))
            title = match.group(2).strip()
            heading = line.lstrip("#").strip()
            current = (week_num, title, heading, [])
        elif current is not None:
            current[3].append(line)

    if current is not None:
        blocks.append(current)

    weeks: dict[int, dict] = {}
    for week_num, title, heading, body_lines in blocks:
        raw_body = "\n".join(body_lines).strip()

        # Split out '#### Домашка' subsection if present
        hw_split = re.split(r"^####\s+Домашка\s*$", raw_body, maxsplit=1, flags=re.MULTILINE)
        main_part = hw_split[0].strip()
        hw_part = hw_split[1].strip() if len(hw_split) > 1 else ""

        # Extract introductory description lines (non-empty lines before table/list/bold header)
        desc_lines: list[str] = []
        for line in main_part.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("|") or stripped.startswith("-") or stripped.startswith("*") or stripped.startswith("**"):
                break
            desc_lines.append(stripped)

        materials, videos = _extract_links(main_part)
        homework, hw_videos = _extract_links(hw_part)
        _merge_unique(videos, hw_videos)

        if week_num not in weeks:
            weeks[week_num] = {
                "week": week_num,
                "title": title,
                "url": build_week_url(heading, base_url),
                "headings": [heading],
                "description": " ".join(desc_lines),
                "materials": materials,
                "videos": videos,
                "homework": homework,
                "content": raw_body,
            }
        else:
            entry = weeks[week_num]
            if title not in entry["title"]:
                entry["title"] = f"{entry['title']}; {title}"
            entry["headings"].append(heading)
            if desc_lines:
                extra_desc = " ".join(desc_lines)
                entry["description"] = (
                    f"{entry['description']} {extra_desc}".strip()
                    if entry["description"]
                    else extra_desc
                )
            _merge_unique(entry["materials"], materials)
            _merge_unique(entry["videos"], videos)
            _merge_unique(entry["homework"], homework)
            entry["content"] = f"{entry['content']}\n\n## {heading}\n\n{raw_body}"

    return [weeks[num] for num in sorted(weeks)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--output", type=Path, default=Path("course_syllabis.jsonl"))
    parser.add_argument("--expected-weeks", type=int, default=13)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()

    readme_text = args.readme.read_text(encoding="utf-8")
    entries = parse_syllabus(readme_text, base_url=args.base_url)

    if args.expected_weeks and len(entries) != args.expected_weeks:
        raise ValueError(
            f"Expected {args.expected_weeks} weekly entries, found {len(entries)}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"Wrote {len(entries)} weekly entries to {args.output}")


if __name__ == "__main__":
    main()
