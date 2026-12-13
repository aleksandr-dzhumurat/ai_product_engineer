"""Build temporal HF-compatible Parquet data for next-item recommendation.

python src/recsys/prepare_two_tower_dataset.py --input course_datasets/Health_and_Personal_Care.jsonl.gz
python src/recsys/prepare_two_tower_dataset.py --dataset-dir course_datasets/recsys_hf_dataset \
    --cloud-bundle data/cloud/recsys-two-tower-run

Creates an optional portable directory and sibling .tar.gz without uploading or training.
"""
import argparse
import os
from collections import Counter, defaultdict
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import tempfile
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq


def read_jsonl(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(input_path, metadata_path, output, min_rating=4.0, max_history=20,
            min_history=1, train_ratio=0.8, validation_ratio=0.1):
    if output.exists():
        raise FileExistsError(f'Output exists: {output}; choose a new version directory')
    if not 1 <= min_history <= max_history:
        raise ValueError('Require 1 <= min-history <= max-history')
    if not 1 <= min_rating <= 5:
        raise ValueError('min-rating must be between 1 and 5')
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1 or train_ratio + validation_ratio >= 1:
        raise ValueError('Invalid split ratios')
    counts = Counter()
    events = []
    needed = set()
    for row in read_jsonl(input_path):
        counts['raw_rows'] += 1
        try:
            user, item = row['user_id'], row['parent_asin']
            timestamp, rating = int(row['timestamp']), float(row['rating'])
            if not isinstance(user, str) or not user or not isinstance(item, str) or not item or timestamp <= 0:
                raise ValueError('invalid identifier or timestamp')
            if not 1 <= rating <= 5:
                raise ValueError('invalid rating')
        except (KeyError, ValueError, TypeError, OverflowError):
            counts['invalid_rows'] += 1
            continue
        if rating < min_rating:
            counts['below_min_rating'] += 1
            continue
        # Pseudonymized ID, not reversible user metadata; source IDs are not exported.
        user = hashlib.sha256(user.encode()).hexdigest()
        events.append((timestamp, user, item))
        needed.add(item)
    titles = {}
    for row in read_jsonl(metadata_path):
        item = row.get('parent_asin')
        title = row.get('title')
        if item in needed and isinstance(title, str) and title.strip():
            titles[item] = title.strip()
    events.sort()
    unique = []
    seen = set()
    for timestamp, user, item in events:
        if item not in titles:
            counts['missing_title_events'] += 1
            continue
        if (user, item) in seen:
            counts['repeat_positive_events'] += 1
            continue
        seen.add((user, item))
        unique.append((timestamp, user, item))
    if len(unique) < 10:
        raise ValueError('Not enough valid unique positive events')
    train_end = unique[int(len(unique) * train_ratio)][0]
    validation_end = unique[int(len(unique) * (train_ratio + validation_ratio))][0]
    if train_end >= validation_end:
        raise ValueError('Not enough distinct timestamps for temporal splits')
    first_seen = {}
    for timestamp, _, item in unique:
        first_seen.setdefault(item, timestamp)
    rows = {s: [] for s in ['train', 'validation', 'test']}
    histories = defaultdict(list)
    for timestamp, group in itertools.groupby(unique, key=lambda event: event[0]):
        group = list(group)
        split = 'train' if timestamp < train_end else 'validation' if timestamp < validation_end else 'test'
        # Append only after the entire timestamp group: equal-time events cannot see each other.
        for _, user, item in group:
            history = histories[user]
            if len(history) >= min_history:
                rows[split].append({'user_id': user, 'item_id': item,
                                    'timestamp': timestamp, 'history_item_ids': history[-max_history:].copy(),
                                    'seen_item_ids': history.copy()})
            else:
                counts[f'{split}_insufficient_history'] += 1
        for _, user, item in group:
            histories[user].append(item)
    if any(not data for data in rows.values()):
        raise ValueError('A split has no examples with history; inspect data or adjust ratios')
    catalog = [{'item_id': item, 'title': titles[item], 'first_seen_timestamp': first_seen[item]}
               for item in sorted(first_seen)]
    schema = pa.schema([('user_id', pa.string()), ('item_id', pa.string()),
                        ('timestamp', pa.int64()), ('history_item_ids', pa.list_(pa.string())),
                        ('seen_item_ids', pa.list_(pa.string()))])
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.recsys-hf-', dir=output.parent))
    try:
        (staging / 'interactions').mkdir()
        (staging / 'catalog').mkdir()
        for split, data in rows.items():
            pq.write_table(pa.Table.from_pylist(data, schema=schema),
                           staging / 'interactions' / f'{split}.parquet', compression='zstd')
        pq.write_table(pa.Table.from_pylist(catalog), staging / 'catalog' / 'items.parquet', compression='zstd')
        popularity_counts = Counter(item for timestamp, _, item in unique if timestamp < train_end)
        pq.write_table(pa.Table.from_pylist([
            {'item_id': item, 'positive_count': popularity_counts.get(item, 0)}
            for item in sorted(first_seen)
        ]), staging / 'catalog/train_popularity.parquet', compression='zstd')
        manifest = {'format_version': 1, 'train_popularity_events': sum(popularity_counts.values()), 'counts': dict(counts),
                    'splits': {split: len(data) for split, data in rows.items()},
                    'catalog_items': len(catalog), 'min_rating': min_rating,
                    'max_history': max_history, 'min_history': min_history,
                    'train_end_exclusive': train_end, 'validation_end_exclusive': validation_end,
                    'train_ratio': train_ratio, 'validation_ratio': validation_ratio,
                    'source_sha256': sha256(input_path), 'metadata_sha256': sha256(metadata_path)}
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        card = '''---
language:
- en
task_categories:
- other
tags:
- recommendation
- two-tower
configs:
- config_name: interactions
  default: true
  data_files:
  - split: train
    path: interactions/train.parquet
  - split: validation
    path: interactions/validation.parquet
  - split: test
    path: interactions/test.parquet
- config_name: catalog
  data_files:
  - split: train
    path: catalog/items.parquet
---

# Health and Personal Care: temporal next-item recommendation

Prepared from Amazon Reviews 2023 Health and Personal Care reviews and product
metadata. See https://amazon-reviews-2023.github.io/ for source documentation.
Source licensing is not inferred by this exporter. No review text is exported.
Hashed user IDs remain pseudonymous identifiers, not a guarantee of anonymization.

## Tables and loading

`interactions`: user_id, item_id (positive target), timestamp (Unix milliseconds),
history_item_ids (truncated chronological positive history), seen_item_ids
(full positive history for exclusion). Both are strictly before the target.
`catalog/train_popularity.parquet` stores train-period positive counts, including
users omitted from supervised queries for lack of history.
`catalog/items.parquet`: item_id, title, first_seen_timestamp. The catalog `train` name is only
a storage convention; it includes items from every temporal period.

```python
from datasets import load_dataset

data = load_dataset("parquet", data_files={
    split: f"course_datasets/recsys_hf_dataset/interactions/{split}.parquet"
    for split in ("train", "validation", "test")
})
items = load_dataset("parquet", data_files="course_datasets/recsys_hf_dataset/catalog/items.parquet")["train"]
# After uploading the folder: load_dataset("OWNER/REPO", "interactions")
# And: load_dataset("OWNER/REPO", "catalog")
```

## Evaluation protocol

Global time cutoffs (80/10/10 event quantiles by default), with no equal timestamp
crossing a split. Retain the first positive occurrence of each user-item pair.
Targets and histories use reviews meeting min_rating (default 4). Users without
sufficient history are omitted from supervised examples; this is a warm-history
benchmark, not coverage of all users. Full valid history is processed with no row
limit; filtering and eligibility counts are recorded in manifest.json.

Sequential evaluation: validation/test histories can include earlier observed
held-out interactions, but never same-time or future interactions. Model weights
stay frozen during evaluation. The target is absent from its own history.

Item availability is approximated by first positive review, not actual publication
time. Catalog titles are a downloaded snapshot and have no historical validity
tracking. This limits strict point-in-time claims. No average_rating, rating_number,
review text, or other future aggregate is supplied to the model.

Negative sampling is performed by the trainer, not baked into these positive
examples. Unobserved items are not proven dislikes. Training negatives exclude all
known past positives, not just the truncated model history. Test is for final
reporting only. The cold-item case can occur naturally across temporal boundaries.
'''
        card += '\n## Build summary\n\n```json\n' + json.dumps(manifest, indent=2) + '\n```\n'
        (staging / 'README.md').write_text(card)
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest



BUNDLE_RUNNER = r'''"""Portable v2 launcher; --smoke checks forward only without downloads or training."""
from pathlib import Path
import json
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    command = [sys.executable, str(root / 'src/recsys/train_two_twowers.py'),
               '--config', str(root / 'training_config.json'),
               '--data-dir', str(root / 'course_datasets/recsys_hf_dataset'),
               '--output-dir', str(root / json.loads((root / 'training_config.json').read_text())['output_dir'])]
    subprocess.run(command + sys.argv[1:], cwd=root, check=True)


if __name__ == '__main__':
    main()
'''


def build_cloud_bundle(dataset_dir, output, training_config=None, embedding_archive=None):
    """Whitelist a ready dataset + standalone trainer; publish folder and tar atomically."""
    dataset_dir, output = Path(dataset_dir).resolve(), Path(output).resolve()
    archive = output.with_name(output.name + '.tar.gz')
    if output.exists() or archive.exists():
        raise FileExistsError(f'Bundle directory and archive must be new: {output}, {archive}')
    if output == dataset_dir or dataset_dir in output.parents or output in dataset_dir.parents:
        raise ValueError('Bundle and source dataset directories must not contain each other')
    dataset_files = ['README.md', 'manifest.json', 'catalog/items.parquet',
                     'interactions/train.parquet', 'interactions/validation.parquet',
                     'interactions/test.parquet', 'catalog/train_popularity.parquet']
    source_dir = Path(__file__).resolve().parent
    code_files = ['train_two_twowers.py', 'two_tower_pretrained.py', 'prepare_two_tower_dataset.py',
                  'requirements.two_tower.txt', 'README_two_tower.md']
    sources = [(dataset_dir / name, Path('course_datasets/recsys_hf_dataset') / name)
               for name in dataset_files]
    sources += [(source_dir / name, Path('src/recsys') / name) for name in code_files]
    training_config = Path(training_config) if training_config else source_dir / 'two_tower_config.json'
    settings = json.loads(training_config.read_text())
    if not isinstance(settings, dict) or settings.get('backend') != 'pretrained':
        raise ValueError('Cloud bundle requires a pretrained v2 JSON config')
    sources.append((training_config, Path('training_config.json')))
    for source, _ in sources:
        if not source.is_file() or source.is_symlink():
            raise ValueError(f'Expected regular file, not a symlink: {source}')
    manifest = json.loads((dataset_dir / 'manifest.json').read_text())
    if manifest.get('format_version') != 1:
        raise ValueError('Unsupported dataset format')
    catalog = pq.read_table(dataset_dir / 'catalog/items.parquet').to_pylist()
    items = {row['item_id'] for row in catalog}
    if len(items) != len(catalog) or len(items) != manifest['catalog_items']:
        raise ValueError('Catalog IDs or manifest count do not match')
    popularity = pq.read_table(dataset_dir / 'catalog/train_popularity.parquet').to_pylist()
    popularity_map = {row['item_id']: row['positive_count'] for row in popularity}
    if (len(popularity) != len(items) or set(popularity_map) != items
            or any(value < 0 for value in popularity_map.values())
            or sum(popularity_map.values()) != manifest.get('train_popularity_events')):
        raise ValueError('Invalid full train popularity table')
    if any(popularity_map[row['item_id']] > 0 and row['first_seen_timestamp'] >= manifest['train_end_exclusive']
           for row in catalog):
        raise ValueError('Future item in train popularity')
    boundaries = manifest['train_end_exclusive'], manifest['validation_end_exclusive']
    if boundaries[0] >= boundaries[1]:
        raise ValueError('Invalid temporal boundaries')
    for split in ('train', 'validation', 'test'):
        rows = pq.read_table(dataset_dir / f'interactions/{split}.parquet').to_pylist()
        if not rows or len(rows) != manifest['splits'][split]:
            raise ValueError(f'Empty or mismatched split: {split}')
        for row in rows:
            timestamp = row['timestamp']
            expected = 'train' if timestamp < boundaries[0] else 'validation' if timestamp < boundaries[1] else 'test'
            if expected != split:
                raise ValueError(f'Temporal boundary violation in {split}')
            if (not row['history_item_ids'] or row['item_id'] in row['seen_item_ids']
                    or row['history_item_ids'] != row['seen_item_ids'][-manifest['max_history']:]):
                raise ValueError(f'Invalid history in {split}')
            if not set([row['item_id']] + row['seen_item_ids']).issubset(items):
                raise ValueError(f'Unknown catalog item in {split}')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.two-tower-bundle-', dir=output.parent))
    folder = temporary / output.name
    folder.mkdir()
    installed_folder = False
    try:
        for source, relative in sources:
            target = folder / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        if embedding_archive:
            import io
            import numpy as np
            with tarfile.open(embedding_archive) as source_archive:
                members = {Path(member.name).name: member for member in source_archive.getmembers() if member.isfile()}
                old_config = json.loads(source_archive.extractfile(members['config.json']).read())
                ordered_catalog = sorted(catalog, key=lambda row: (row['first_seen_timestamp'], row['item_id']))
                feature_spec = {'encoder': settings['text_encoder'], 'revision': settings['encoder_revision'],
                                'max_tokens': settings['encoder_max_tokens'],
                                'items': [(row['item_id'], row['title']) for row in ordered_catalog]}
                feature_key = hashlib.sha256(json.dumps(feature_spec, sort_keys=True).encode()).hexdigest()
                if feature_key != old_config['feature_cache_key']:
                    raise ValueError('Embedding archive does not match encoder revision, settings and titles')
                ids = json.loads(source_archive.extractfile(members['item_ids.json']).read())
                if ids != [row['item_id'] for row in ordered_catalog]:
                    raise ValueError('Embedding archive item order mismatch')
                payload = source_archive.extractfile(members['text_embeddings.npy']).read()
                vectors = np.load(io.BytesIO(payload), allow_pickle=False)
                if (vectors.ndim != 2 or len(vectors) != len(catalog) or not np.isfinite(vectors).all()
                        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)):
                    raise ValueError('Invalid pretrained vectors')
                cache_path = Path(settings['embedding_cache'])
                if cache_path.is_absolute() or '..' in cache_path.parts:
                    raise ValueError('Embedding cache must be relative to package root')
                destination = folder / cache_path / (feature_key + '.npy')
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
        (folder / 'run.py').write_text(BUNDLE_RUNNER)
        shutil.copy2(source_dir / 'requirements.two_tower.txt', folder / 'requirements.txt')
        (folder / 'README.md').write_text('''# Portable two-tower training bundle

This package reuses the prepared train/validation/test splits without re-splitting.
It contains the dataset, its manifest, standalone code and dependency specifications.
No .env, credentials, raw reviews or unrelated files are copied. User IDs in the
Parquet tables remain pseudonymous, not guaranteed anonymous.

## On the GPU machine

Extract the archive and enter its top-level directory. Use Python 3.11 or newer.
Create an environment and install PyTorch for your CUDA driver using the official
instructions at https://pytorch.org/get-started/locally/, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py --smoke
```

Smoke mode uses synthetic text vectors to validate loading, mixed negative sampling
and a projection forward pass on CPU. It does not download MiniLM, run backward,
update weights or train. It does not verify the external model download.
Then start training (MiniLM is downloaded only when no matching frozen cache is included):

```bash
python run.py --device cuda
```

All defaults are in training_config.json, explicit CLI flags override them.
The config specifies frozen MiniLM features, projection architecture, loss and
negative sampling settings. Full validation is configured unless overridden. Model revision
is resolved to a commit and recorded in output config.json. No test by default.
Validation includes train-only popularity and frozen semantic baselines on the
same queries/catalog; metrics include warm/cold item and history-length groups.
Results go to the output_dir in training_config.json. For another run choose --output-dir explicitly.
For final reporting only, add --evaluate-test after fixing the experiment setup.
Default runs do not evaluate test. Full validation: --eval-max-queries 0.
See src/recsys/README_two_tower.md and course_datasets/recsys_hf_dataset/README.md for the
architecture, history protocol, filtering and limitations of catalog availability.

bundle_manifest.json lists SHA-256 hashes of all payload files. This is a snapshot
of the local source, not a claim of reproducibility across unpinned library versions.
Building this package neither uploads data nor starts training.
''')
        with (folder / 'README.md').open('a') as guide:
            guide.write('\n## Architecture in this package\n\n```json\n' + json.dumps(settings, indent=2) + '\n```\n')
            if settings.get('projection_architecture') == 'residual':
                guide.write('\nResidual v3 keeps the original 384-dimensional MiniLM space. Both correction heads '
                            'start at zero; epoch 0 is the frozen semantic baseline. It is retained unless a later '
                            'epoch strictly improves validation NDCG. Cosine anchoring penalizes semantic drift. '
                            'This protects validation selection, not test performance.\n')
            if embedding_archive:
                guide.write('\nFrozen text embeddings from the previous run are included and verified against '
                            'encoder commit, title order and feature-cache key. No trained v2 projection weights '
                            'are included. The pinned model revision and cache permit training the new heads '
                            'without downloading MiniLM.\n')
        inventory = {str(path.relative_to(folder)): sha256(path)
                     for path in sorted(folder.rglob('*')) if path.is_file()}
        package_manifest = {'format_version': 1, 'dataset_manifest_sha256': sha256(dataset_dir / 'manifest.json'),
                            'splits': manifest['splits'], 'training_config_sha256': sha256(training_config),
                            'files_sha256': inventory}
        (folder / 'bundle_manifest.json').write_text(json.dumps(package_manifest, indent=2) + '\n')
        staged_archive = temporary / archive.name
        with tarfile.open(staged_archive, 'w:gz') as tar:
            tar.add(folder, arcname=output.name)
        folder.rename(output)
        installed_folder = True
        staged_archive.rename(archive)
    except BaseException:
        if installed_folder:
            shutil.rmtree(output)
        raise
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return {'directory': str(output), 'archive': str(archive), 'splits': manifest['splits']}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path(os.getenv('COURSE_DATASETS_DIR', 'course_datasets')) / 'Health_and_Personal_Care.jsonl.gz')
    p.add_argument('--metadata', type=Path, default=Path(os.getenv('COURSE_DATASETS_DIR', 'course_datasets')) / 'meta_Health_and_Personal_Care.jsonl.gz')
    p.add_argument('--output', type=Path, default=Path(os.getenv('COURSE_DATASETS_DIR', 'course_datasets')) / 'recsys_hf_dataset')
    p.add_argument('--min-rating', type=float, default=4.0)
    p.add_argument('--max-history', type=int, default=20)
    p.add_argument('--min-history', type=int, default=1)
    p.add_argument('--train-ratio', type=float, default=0.8)
    p.add_argument('--validation-ratio', type=float, default=0.1)
    p.add_argument('--cloud-bundle', type=Path,
                   help='New cloud package directory; also creates <directory>.tar.gz')
    p.add_argument('--dataset-dir', type=Path,
                   help='Reuse an existing prepared dataset (requires --cloud-bundle); no rebuilding')
    p.add_argument('--training-config', type=Path, help='v2 JSON config to include in the cloud bundle')
    p.add_argument('--embeddings-archive', type=Path, help='Reuse verified frozen text embeddings from a previous result archive')
    a = p.parse_args()
    if a.embeddings_archive and not a.cloud_bundle:
        p.error('--embeddings-archive requires --cloud-bundle')
    if a.training_config and not a.cloud_bundle:
        p.error('--training-config requires --cloud-bundle')
    if a.dataset_dir and not a.cloud_bundle:
        p.error('--dataset-dir requires --cloud-bundle')
    if a.cloud_bundle:
        archive = a.cloud_bundle.with_name(a.cloud_bundle.name + '.tar.gz')
        if a.cloud_bundle.exists() or archive.exists():
            p.error('Cloud bundle directory and archive must be new')
    if a.dataset_dir:
        print(json.dumps(build_cloud_bundle(a.dataset_dir, a.cloud_bundle, a.training_config, a.embeddings_archive), indent=2))
        return
    result = prepare(a.input, a.metadata, a.output, a.min_rating, a.max_history,
                     a.min_history, a.train_ratio, a.validation_ratio)
    print(json.dumps(result, indent=2))
    if a.cloud_bundle:
        print(json.dumps(build_cloud_bundle(a.output, a.cloud_bundle, a.training_config, a.embeddings_archive), indent=2))


if __name__ == '__main__':
    main()
