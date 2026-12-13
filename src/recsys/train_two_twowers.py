"""Train a content-based two-tower next-item model; no training on import.

The historical filename spelling `train_two_twowers.py` follows the requested CLI.
python src/recsys/train_two_twowers.py --data-dir course_datasets/recsys_hf_dataset --device cuda
"""
import argparse
import os
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import DataLoader


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class TwoTower(nn.Module):
    """Shared trainable word embedding with separate user and item MLP heads.

    User input is the mean text representation of historical items. Item IDs
    index a token lookup table, not learned ID embeddings, so unseen items work.
    """
    def __init__(self, vocabulary_size, word_dim=64, embedding_dim=64):
        super().__init__()
        self.words = nn.Embedding(vocabulary_size, word_dim, padding_idx=0)
        self.user_head = nn.Sequential(nn.Linear(word_dim, 128), nn.ReLU(), nn.Linear(128, embedding_dim))
        self.item_head = nn.Sequential(nn.Linear(word_dim, 128), nn.ReLU(), nn.Linear(128, embedding_dim))
        self.bias = nn.Parameter(torch.zeros(()))
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def text_mean(self, tokens):
        mask = (tokens != 0).unsqueeze(-1)
        return (self.words(tokens) * mask).sum(-2) / mask.sum(-2).clamp_min(1)

    def encode_items(self, tokens):
        return nn.functional.normalize(self.item_head(self.text_mean(tokens)), dim=-1)

    def encode_users(self, history_tokens):
        valid = (history_tokens != 0).any(-1).unsqueeze(-1)
        means = self.text_mean(history_tokens)
        profile = (means * valid).sum(1) / valid.sum(1).clamp_min(1)
        return nn.functional.normalize(self.user_head(profile), dim=-1)

    def forward(self, history_tokens, item_tokens):
        user = self.encode_users(history_tokens)
        items = self.encode_items(item_tokens)
        return (user[:, None, :] * items).sum(-1) * self.log_scale.exp().clamp(max=100) + self.bias


def load_data(path, vocab_size, max_tokens):
    manifest_path = path / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['format_version'] != 1:
        raise ValueError('Unsupported dataset version')
    catalog = pq.read_table(path / 'catalog/items.parquet').to_pylist()
    # Sort by observed availability, allowing prefix negative sampling by time.
    catalog.sort(key=lambda row: (row['first_seen_timestamp'], row['item_id']))
    item_index = {row['item_id']: i for i, row in enumerate(catalog)}
    train_end = manifest['train_end_exclusive']
    frequencies = Counter(token for row in catalog if row['first_seen_timestamp'] < train_end
                          for token in tokenize(row['title']))
    vocab = {'[PAD]': 0, '[UNK]': 1}
    vocab.update({token: i + 2 for i, (token, _) in enumerate(frequencies.most_common(vocab_size - 2))})
    tokens = torch.zeros((len(catalog), max_tokens), dtype=torch.long)
    for i, row in enumerate(catalog):
        ids = [vocab.get(t, 1) for t in tokenize(row['title'])[:max_tokens]] or [1]
        tokens[i, :len(ids)] = torch.tensor(ids)
    splits = {split: pq.read_table(path / f'interactions/{split}.parquet').to_pylist()
              for split in ('train', 'validation')}
    for rows in splits.values():
        for row in rows:
            if not row['history_item_ids'] or row['item_id'] in row['seen_item_ids']:
                raise ValueError('Invalid history or repeated target')
            if any(item not in item_index for item in [row['item_id']] + row['seen_item_ids']):
                raise ValueError('Unknown catalog ID')
    splits['train'] = [r for r in splits['train']
                       if catalog[item_index[r['item_id']]]['first_seen_timestamp'] < r['timestamp']]
    if not splits['train']:
        raise ValueError('No train queries with an available positive target')
    return manifest, catalog, item_index, vocab, tokens, splits


class BatchBuilder:
    def __init__(self, tokens, index, available_times, negatives, seed):
        self.tokens, self.index, self.times = tokens, index, available_times
        self.negatives = negatives
        self.rng = np.random.default_rng(seed)

    def __call__(self, rows):
        history_length = max(len(row['history_item_ids']) for row in rows)
        histories = torch.zeros((len(rows), history_length, self.tokens.shape[1]), dtype=torch.long)
        candidates = []
        for i, row in enumerate(rows):
            ids = [self.index[item] for item in row['history_item_ids']]
            histories[i, :len(ids)] = self.tokens[ids]
            target = self.index[row['item_id']]
            excluded = {self.index[item] for item in row['seen_item_ids']} | {target}
            # Strictly earlier first-positive-review time approximates available catalog.
            size = int(np.searchsorted(self.times, row['timestamp'], side='left'))
            if size - sum(item < size for item in excluded) < self.negatives:
                raise ValueError('Too few eligible unseen negatives; reduce --negatives')
            negatives = set()
            for _ in range(10000):
                item = int(self.rng.integers(size))
                if item not in excluded:
                    negatives.add(item)
                if len(negatives) == self.negatives:
                    break
            if len(negatives) != self.negatives:
                raise ValueError('Negative sampling did not converge')
            candidates.append([target] + sorted(negatives))
        labels = torch.zeros((len(rows), self.negatives + 1))
        labels[:, 0] = 1
        return histories, self.tokens[torch.tensor(candidates)], labels


@torch.no_grad()
def evaluate(model, rows, tokens, index, times, device, k, max_queries, seed):
    """Exact full eligible-catalog retrieval, one next-item positive per query."""
    model.eval()
    if max_queries and len(rows) > max_queries:
        ids = np.random.default_rng(seed).choice(len(rows), max_queries, replace=False)
        rows = [rows[int(i)] for i in sorted(ids)]
    item_vectors = torch.cat([model.encode_items(chunk.to(device)).cpu()
                              for chunk in tokens.split(1024)])
    item_ids = np.arange(len(tokens))
    recalls, ndcgs, candidate_counts = [], [], []
    random_recall = []
    short_catalog = unavailable_targets = 0
    for row in rows:
        target = index[row['item_id']]
        history = tokens[[index[item] for item in row['history_item_ids']]].unsqueeze(0)
        user = model.encode_users(history.to(device)).cpu().squeeze(0)
        eligible = times < row['timestamp']
        eligible[[index[item] for item in row['seen_item_ids']]] = False
        candidates = item_ids[eligible]
        short_catalog += int(len(candidates) < k)
        target_available = bool(eligible[target])
        unavailable_targets += int(not target_available)
        scores = (item_vectors @ user).numpy()
        # Stable sorting resolves ties by catalog index.
        top = candidates[np.argsort(-scores[candidates], kind='stable')[:k]]
        hit = np.flatnonzero(top == target)
        recalls.append(float(len(hit) > 0))
        ndcgs.append(1 / math.log2(int(hit[0]) + 2) if len(hit) else 0.0)
        candidate_counts.append(len(candidates))
        random_recall.append(min(k, len(candidates)) / len(candidates) if target_available and len(candidates) else 0.0)
    if not recalls:
        raise ValueError('No evaluable queries with at least K candidates')
    return {f'recall@{k}': float(np.mean(recalls)), f'ndcg@{k}': float(np.mean(ndcgs)),
            'expected_random_recall': float(np.mean(random_recall)),
            'queries_evaluated': len(recalls), 'queries_selected': len(rows),
            'queries_skipped_short_catalog': 0, 'queries_short_catalog': short_catalog,
            'target_unavailable_queries': unavailable_targets,
            'catalog_target_coverage': 1 - unavailable_targets / len(rows),
            'catalog_policy': 'strict_first_seen_before_event_v1',
            'mean_candidates': float(np.mean(candidate_counts)),
            'min_candidates': int(min(candidate_counts))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, help='JSON defaults; explicit CLI flags override')
    p.add_argument('--backend', choices=['legacy', 'pretrained'], default='legacy')
    p.add_argument('--smoke', action='store_true', help='Offline forward check without training')
    p.add_argument('--data-dir', type=Path, default=Path(os.getenv('COURSE_DATASETS_DIR', 'course_datasets')) / 'recsys_hf_dataset')
    p.add_argument('--output-dir', type=Path, default=Path(os.getenv('DATA_DIR', 'data')) / 'recsys_two_tower_model')
    p.add_argument('--device', choices=['cpu', 'cuda', 'mps', 'auto'], default='auto')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--negatives', type=int, default=4)
    p.add_argument('--learning-rate', type=float, default=1e-3)
    p.add_argument('--vocab-size', type=int, default=20000)
    p.add_argument('--max-tokens', type=int, default=32)
    p.add_argument('--word-dim', type=int, default=64)
    p.add_argument('--embedding-dim', type=int, default=64)
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--eval-max-queries', type=int, default=1000,
                   help='Fixed random subset for validation; 0 = all validation queries')
    p.add_argument('--evaluate-test', action='store_true', help='Evaluate all test queries once after model selection')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--text-encoder', default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--encoder-revision', default='main')
    p.add_argument('--encoder-max-tokens', type=int, default=128)
    p.add_argument('--encoder-batch-size', type=int, default=128)
    p.add_argument('--embedding-cache', type=Path, default=Path(os.getenv('DATA_DIR', 'data')) / 'recsys_text_embeddings')
    p.add_argument('--hard-negatives', type=int, default=8)
    p.add_argument('--hard-pool-size', type=int, default=128)
    p.add_argument('--temperature', type=float, default=0.07)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--projection-architecture', choices=['mlp', 'residual'], default='mlp')
    p.add_argument('--residual-scale', type=float, default=0.1)
    p.add_argument('--semantic-regularization', type=float, default=0.0)
    preliminary, _ = p.parse_known_args()
    if preliminary.config:
        settings = json.loads(preliminary.config.read_text())
        actions = {action.dest: action for action in p._actions}
        if not isinstance(settings, dict) or set(settings) - (set(actions) - {'help', 'config', 'smoke'}):
            p.error('Config must be an object with supported training options')
        for key, value in settings.items():
            action = actions[key]
            if isinstance(action, argparse._StoreTrueAction):
                if not isinstance(value, bool):
                    p.error(f'{key} must be a JSON boolean')
            elif action.type:
                if action.type in (int, float) and isinstance(value, bool):
                    p.error(f'{key} must be numeric')
                value = action.type(value)
            if action.choices and value not in action.choices:
                p.error(f'Invalid {key}: {value}')
            settings[key] = value
        p.set_defaults(**settings)
    a = p.parse_args()
    for name in ('epochs', 'batch_size', 'negatives', 'max_tokens', 'word_dim', 'embedding_dim', 'k'):
        if getattr(a, name) <= 0:
            p.error(f'{name} must be positive')
    if a.vocab_size < 3 or a.eval_max_queries < 0 or a.learning_rate <= 0:
        p.error('Invalid vocabulary size, evaluation limit or learning rate')
    if a.backend == 'pretrained' or a.smoke:
        if a.backend != 'pretrained':
            p.error('--smoke requires --backend pretrained or the v2 config')
        if (a.encoder_max_tokens <= 0 or a.encoder_batch_size <= 0 or a.patience <= 0
                or not 0 <= a.hard_negatives <= a.negatives
                or a.hard_pool_size < a.negatives or a.temperature <= 0
                or not 0 <= a.dropout < 1 or a.weight_decay < 0
                or a.residual_scale <= 0 or a.semantic_regularization < 0):
            p.error('Invalid pretrained training or sampling settings')
        from two_tower_pretrained import run
        run(a)
        return
    if a.output_dir.exists():
        p.error('Output exists; choose a new --output-dir')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    manifest, catalog, index, vocab, tokens, splits = load_data(a.data_dir, a.vocab_size, a.max_tokens)
    times = np.array([row['first_seen_timestamp'] for row in catalog])
    model = TwoTower(len(vocab), a.word_dim, a.embedding_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.learning_rate)
    builder = BatchBuilder(tokens, index, times, a.negatives, a.seed)
    loader = DataLoader(splits['train'], batch_size=a.batch_size, shuffle=True,
                        collate_fn=builder, num_workers=0,
                        generator=torch.Generator().manual_seed(a.seed))
    criterion = nn.BCEWithLogitsLoss()
    a.output_dir.mkdir(parents=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(a).items()}
    config['catalog_policy'] = 'strict_first_seen_before_event_v1'
    config['train_queries_before_availability_filter'] = manifest['splits']['train']
    config['train_queries_used'] = len(splits['train'])
    config['resolved_device'] = device
    config['torch_version'] = str(torch.__version__)
    config['dataset_manifest_sha256'] = hashlib.sha256((a.data_dir / 'manifest.json').read_bytes()).hexdigest()
    (a.output_dir / 'config.json').write_text(json.dumps(config, indent=2))
    (a.output_dir / 'vocabulary.json').write_text(json.dumps(vocab))
    best, best_epoch = -1.0, None
    for epoch in range(1, a.epochs + 1):
        model.train()
        loss_sum = count = 0
        for history, items, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(history.to(device), items.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(history)
            count += len(history)
        metrics = evaluate(model, splits['validation'], tokens, index, times,
                           device, a.k, a.eval_max_queries, a.seed)
        record = {'epoch': epoch, 'train_bce': loss_sum / count, 'validation': metrics}
        print(json.dumps(record), flush=True)
        with (a.output_dir / 'metrics.jsonl').open('a') as log:
            log.write(json.dumps(record) + '\n')
        score = metrics[f'ndcg@{a.k}']
        if score > best:
            best, best_epoch = score, epoch
            torch.save({'model_state_dict': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                        'vocabulary_size': len(vocab), 'word_dim': a.word_dim,
                        'embedding_dim': a.embedding_dim, 'epoch': epoch}, a.output_dir / 'best.pt')
    checkpoint = torch.load(a.output_dir / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    with torch.no_grad():
        vectors = torch.cat([model.encode_items(chunk.to(device)).cpu() for chunk in tokens.split(1024)])
    np.save(a.output_dir / 'item_embeddings.npy', vectors.numpy())
    (a.output_dir / 'item_ids.json').write_text(json.dumps([row['item_id'] for row in catalog]))
    summary = {'best_epoch': best_epoch, f'best_validation_ndcg@{a.k}': best}
    if a.evaluate_test:
        test = pq.read_table(a.data_dir / 'interactions/test.parquet').to_pylist()
        summary['test'] = evaluate(model, test, tokens, index, times, device, a.k, 0, a.seed)
    (a.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
