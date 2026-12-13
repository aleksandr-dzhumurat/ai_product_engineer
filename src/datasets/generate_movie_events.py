"""Generate synthetic movie analytics events for the statistics homework.

One row is an event, not an aggregated conversion. No production data is used.
Run: uv run python src/datasets/generate_movie_events.py
"""

import argparse
import csv
import gzip
import io
import math
import random
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_paths import course_datasets_dir


def generate_events(users=2000, seed=42):
    """Yield dated impression/click pairs with stable synthetic user attributes.

    Each user has a random activity propensity, signup date and churn date.
    Platform and country influence activity and click probability; these are
    deliberately planted teaching effects, not empirical business estimates.
    """
    rng = random.Random(seed)
    start = date(2019, 6, 1)
    days = (date(2019, 8, 1) - start).days + 1
    event_id = impression_id = 0
    for user_id in range(1, users + 1):
        country = rng.choice(['Россия', 'Украина'])
        platform = rng.choice(['Windows 10', 'xboxOne'])
        activity = rng.betavariate(2, 5)
        signup = rng.randrange(0, 35)
        churn = min(days, signup + rng.randrange(8, 80))
        for day in range(signup, churn):
            current_date = start + timedelta(days=day)
            weekend = current_date.weekday() >= 5
            visit_probability = min(0.9, activity * (1.3 if platform == 'Windows 10' else 0.65)
                                    * (1.15 if weekend else 1.0))
            if rng.random() >= visit_probability:
                continue
            session_time = int(datetime.combine(current_date, time(8), tzinfo=timezone.utc).timestamp())
            session_time += rng.randrange(0, 12 * 3600)
            for position in range(rng.randint(2, 7)):
                impression_id += 1
                timestamp = session_time + position * 120
                content_id = rng.randint(1, 500)
                common = (user_id, country, platform, impression_id, content_id)
                event_id += 1
                yield (event_id, timestamp, *common, 'page_impression')
                probability = (0.29 if platform == 'Windows 10' else 0.19)
                probability += 0.035 if country == 'Украина' else 0.0
                probability += 0.025 * math.sin(2 * math.pi * day / 14)
                probability -= 0.035 if weekend else 0.0
                if rng.random() < probability:
                    event_id += 1
                    yield (event_id, timestamp + rng.randint(1, 90), *common, 'click')


def write_dataset(output, users=2000, seed=42):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.part')
    count = 0
    # Fixed gzip metadata makes repeated generation byte-for-byte reproducible.
    with temporary.open('wb') as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['event_id', 'rocket_datetime', 'user_id_for_mai', 'country',
                                 'subsite_title', 'impression_id', 'content_id', 'event_type'])
                for row in generate_events(users, seed):
                    writer.writerow(row)
                    count += 1
    temporary.replace(output)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=course_datasets_dir() / 'movie_events_synthetic.csv.gz')
    parser.add_argument('--users', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.users < 1:
        parser.error('--users must be positive')
    count = write_dataset(args.output, args.users, args.seed)
    print(f'{count:,} synthetic events saved to {args.output}')


if __name__ == '__main__':
    main()
