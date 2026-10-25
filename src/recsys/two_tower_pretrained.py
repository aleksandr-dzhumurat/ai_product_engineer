"""Frozen sentence embeddings + trainable projection towers and exact retrieval."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import DataLoader


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_data(path):
    manifest = json.loads((path / 'manifest.json').read_text())
    catalog = pq.read_table(path / 'catalog/items.parquet').to_pylist()
    catalog.sort(key=lambda r: (r['first_seen_timestamp'], r['item_id']))
    index = {r['item_id']: i for i, r in enumerate(catalog)}
    splits = {s: pq.read_table(path / f'interactions/{s}.parquet').to_pylist()
              for s in ('train', 'validation')}
    if not all(splits.values()) or len(index) != len(catalog):
        raise ValueError('Empty splits or duplicate catalog IDs')
    times = np.array([r['first_seen_timestamp'] for r in catalog])
    for split, rows in splits.items():
        for r in rows:
            expected = ('train' if r['timestamp'] < manifest['train_end_exclusive'] else
                        'validation' if r['timestamp'] < manifest['validation_end_exclusive'] else 'test')
            if expected != split or not r['history_item_ids'] or r['item_id'] in r['seen_item_ids']:
                raise ValueError('Invalid temporal split or history')
            if r['history_item_ids'] != r['seen_item_ids'][-manifest['max_history']:]:
                raise ValueError('History mismatch')
            if any(item not in index for item in [r['item_id']] + r['seen_item_ids']):
                raise ValueError('Unknown item')
    splits['train'] = [r for r in splits['train'] if times[index[r['item_id']]] < r['timestamp']]
    if not splits['train']:
        raise ValueError('No train queries with an available positive target')
    return manifest, catalog, index, times, splits


def text_features(a, catalog, device):
    """Cache is keyed by encoder revision, truncation and the ordered titles."""
    # A pinned commit permits an offline cache hit. Resolve mutable branches first.
    import re
    if re.fullmatch(r'[0-9a-f]{40}', a.encoder_revision):
        revision = a.encoder_revision
    else:
        from huggingface_hub import HfApi
        revision = HfApi().model_info(a.text_encoder, revision=a.encoder_revision).sha
    a.resolved_encoder_revision = revision
    key = digest({'encoder': a.text_encoder, 'revision': revision,
                  'max_tokens': a.encoder_max_tokens,
                  'items': [(r['item_id'], r['title']) for r in catalog]})
    cache = a.embedding_cache / f'{key}.npy'
    if cache.exists():
        features = np.load(cache, allow_pickle=False)
    else:
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(a.text_encoder, revision=revision,
                                      device=device, trust_remote_code=False)
        encoder.max_seq_length = a.encoder_max_tokens
        features = encoder.encode([r['title'] for r in catalog], batch_size=a.encoder_batch_size,
                                  normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=True).astype(np.float32)
        a.embedding_cache.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix('.tmp.npy')
        np.save(temporary, features)
        temporary.replace(cache)
        del encoder
        if device == 'cuda':
            torch.cuda.empty_cache()
    if features.ndim != 2 or len(features) != len(catalog) or not np.isfinite(features).all():
        raise ValueError('Invalid embedding cache')
    return torch.nn.functional.normalize(torch.tensor(features, dtype=torch.float32), dim=-1), key


class ProjectionTwoTower(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.1):
        super().__init__()
        self.user_head = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                                       nn.Dropout(dropout), nn.Linear(128, output_dim))
        self.item_head = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                                       nn.Dropout(dropout), nn.Linear(128, output_dim))

    def encode_users(self, profile):
        return nn.functional.normalize(self.user_head(profile), dim=-1)

    def encode_items(self, features):
        return nn.functional.normalize(self.item_head(features), dim=-1)

    def forward(self, profile, candidates, temperature):
        return (self.encode_users(profile)[:, None] * self.encode_items(candidates)).sum(-1) / temperature


class ResidualTwoTower(ProjectionTwoTower):
    """Identity-initialized residual heads retain the pretrained cosine baseline."""
    def __init__(self, input_dim, output_dim, dropout=0.1, residual_scale=0.1):
        if input_dim != output_dim:
            raise ValueError('Residual output dimension must equal the text embedding dimension')
        super().__init__(input_dim, output_dim, dropout)
        self.residual_scale = residual_scale
        for head in [self.user_head, self.item_head]:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def encode_users(self, profile):
        base = nn.functional.normalize(profile, dim=-1)
        if not self.training and not torch.count_nonzero(self.user_head[-1].weight).item() and not torch.count_nonzero(self.user_head[-1].bias).item():
            return base
        return nn.functional.normalize(base + self.residual_scale * self.user_head(base), dim=-1)

    def encode_items(self, features):
        # Inputs are cached normalized sentence embeddings.
        base = features
        if not self.training and not torch.count_nonzero(self.item_head[-1].weight).item() and not torch.count_nonzero(self.item_head[-1].bias).item():
            return base
        return nn.functional.normalize(base + self.residual_scale * self.item_head(base), dim=-1)


def make_model(input_dim, a):
    if a.projection_architecture == 'residual':
        return ResidualTwoTower(input_dim, a.embedding_dim, a.dropout, a.residual_scale)
    return ProjectionTwoTower(input_dim, a.embedding_dim, a.dropout)


def semantic_penalty(model, profile, candidates):
    user = model.encode_users(profile)
    items = model.encode_items(candidates)
    user_base = nn.functional.normalize(profile, dim=-1)
    item_base = nn.functional.normalize(candidates, dim=-1)
    return (1 - (user * user_base).sum(-1)).mean() + (1 - (items * item_base).sum(-1)).mean()


def profile_for(row, features, index):
    return features[[index[item] for item in row['history_item_ids']]].mean(0)


class CandidateSampler:
    """Sample random + difficult candidates from a bounded random pool.

    No in-batch negatives: another user's positive is not automatically negative.
    Pool difficulty uses frozen semantic features, with all past positives excluded.
    """
    def __init__(self, features, index, times, negatives, hard_negatives, pool_size, seed):
        self.features, self.index, self.times = features, index, times
        self.negatives, self.hard_negatives, self.pool_size = negatives, hard_negatives, pool_size
        self.rng = np.random.default_rng(seed)

    def sample_ids(self, row, profile):
        target = self.index[row['item_id']]
        blocked = {self.index[item] for item in row['seen_item_ids']} | {target}
        limit = int(np.searchsorted(self.times, row['timestamp'], side='left'))
        available = limit - sum(item < limit for item in blocked)
        if available < self.negatives:
            raise ValueError('Not enough earlier unseen items for negative sampling')
        count = min(available, max(self.pool_size, self.negatives))
        pool = set()
        for _ in range(1000):
            draw = self.rng.integers(limit, size=min(max(2 * (count - len(pool)), 32), 4096))
            for candidate in draw:
                candidate = int(candidate)
                if candidate not in blocked:
                    pool.add(candidate)
                if len(pool) == count:
                    break
            if len(pool) == count:
                break
        if len(pool) < count:
            # Dense/small catalog fallback, O(catalog) memory only for this case.
            eligible = np.array([i for i in range(limit) if i not in blocked])
            pool = set(self.rng.choice(eligible, count, replace=False).tolist())
        pool = np.array(sorted(pool))
        hard_count = min(self.hard_negatives, self.negatives)
        similarity = (self.features[pool] @ profile).numpy()
        hard = pool[np.argsort(-similarity, kind='stable')[:hard_count]]
        remaining = pool[~np.isin(pool, hard)]
        random_ids = self.rng.choice(remaining, self.negatives - hard_count, replace=False)
        return [target] + hard.tolist() + random_ids.tolist()

    def __call__(self, rows):
        profiles = torch.stack([profile_for(r, self.features, self.index) for r in rows])
        ids = [self.sample_ids(r, profile) for r, profile in zip(rows, profiles)]
        return profiles, self.features[torch.tensor(ids)]


def population_counts(train, index, size):
    """Only train-period positives; union recovers first history-only events."""
    pairs = set()
    for row in train:
        for item in row['seen_item_ids'] + [row['item_id']]:
            pairs.add((row['user_id'], index[item]))
    counts = np.zeros(size, dtype=np.float32)
    for _, item in pairs:
        counts[item] += 1
    return counts


def aggregate(records, k):
    if not records:
        return {'queries': 0, f'recall@{k}': None, f'ndcg@{k}': None}
    return {'queries': len(records), 'hits': sum(r[0] for r in records),
            f'recall@{k}': float(np.mean([r[0] for r in records])),
            f'ndcg@{k}': float(np.mean([r[1] for r in records]))}


@torch.no_grad()
def evaluate(model, rows, features, index, times, popularity, train_end, device, k, max_queries, seed):
    """All models use identical selected queries, candidates and temporal exclusions."""
    if max_queries and len(rows) > max_queries:
        chosen = np.sort(np.random.default_rng(seed).choice(len(rows), max_queries, replace=False))
        rows = [rows[int(i)] for i in chosen]
    vectors = None
    if model is not None:
        model.eval()
        vectors = torch.cat([model.encode_items(chunk.to(device)).cpu() for chunk in features.split(2048)])
    semantic_device = features.to(device)
    projected_device = vectors.to(device) if vectors is not None else None
    names = ['popular_train', 'frozen_semantic_mean'] + (['two_tower'] if model is not None else [])
    groups = ['all', 'warm_item', 'cold_item', 'history_1', 'history_2_3', 'history_4_plus']
    records = {name: {group: [] for group in groups} for name in names}
    random_recalls, candidate_counts = [], []
    short_catalog = unavailable_targets = 0
    for row in rows:
        target = index[row['item_id']]
        eligible = times < row['timestamp']
        eligible[[index[item] for item in row['seen_item_ids']]] = False
        ids = np.flatnonzero(eligible)
        short_catalog += int(len(ids) < k)
        target_available = bool(eligible[target])
        unavailable_targets += int(not target_available)
        profile = profile_for(row, features, index)
        scores = {'popular_train': popularity,
                  'frozen_semantic_mean': (semantic_device @ nn.functional.normalize(profile.to(device), dim=0)).cpu().numpy()}
        if model is not None:
            user = model.encode_users(profile[None].to(device))[0]
            scores['two_tower'] = (projected_device @ user).cpu().numpy()
        length = len(row['history_item_ids'])
        group_names = ['all', 'warm_item' if times[target] < train_end else 'cold_item',
                       'history_1' if length == 1 else 'history_2_3' if length <= 3 else 'history_4_plus']
        for name in names:
            # A target's rank with deterministic item-index tie breaking; no full sort.
            selected_scores = scores[name][ids]
            rank = int(np.sum(selected_scores > scores[name][target]) +
                       np.sum((selected_scores == scores[name][target]) & (ids < target))) + 1
            hit = int(target_available and rank <= k)
            record = (hit, 1 / math.log2(rank + 1) if hit else 0.0)
            for group in group_names:
                records[name][group].append(record)
        random_recalls.append(min(k, len(ids)) / len(ids) if target_available and len(ids) else 0.0)
        candidate_counts.append(len(ids))
    if not candidate_counts:
        raise ValueError('No evaluation queries')
    return {'models': {name: {group: aggregate(data, k) for group, data in by_group.items()}
                       for name, by_group in records.items()},
            'queries_selected': len(rows), 'queries_skipped_short_catalog': 0,
            'queries_short_catalog': short_catalog, 'target_unavailable_queries': unavailable_targets,
            'catalog_target_coverage': 1 - unavailable_targets / len(rows),
            'catalog_policy': 'strict_first_seen_before_event_v1',
            'mean_candidates': float(np.mean(candidate_counts)),
            'expected_random_recall': float(np.mean(random_recalls)),
            'warm_item_definition': 'first positive observation strictly before train cutoff',
            'averaging': 'queries, not users'}


def smoke(data_dir, architecture='mlp'):
    """Offline structural and forward checks; no model download or weight update."""
    manifest, catalog, index, times, splits = read_data(data_dir)
    features = nn.functional.normalize(torch.tensor(np.random.default_rng(42).normal(
        size=(len(catalog), 16)), dtype=torch.float32), dim=-1)
    sampler = CandidateSampler(features, index, times, 2, 1, 8, 42)
    rows = splits['train'][-8:]
    profiles, candidates = sampler(rows)
    model = (ResidualTwoTower(16, 16) if architecture == 'residual' else ProjectionTwoTower(16, 8)).eval()
    with torch.no_grad():
        logits = model(profiles, candidates, 0.1)
        assert logits.shape == (len(rows), 3) and torch.isfinite(logits).all()
        if architecture == 'residual':
            base = (nn.functional.normalize(profiles, dim=-1)[:, None] * candidates).sum(-1) / 0.1
            assert torch.allclose(logits, base, atol=1e-5)
            assert abs(semantic_penalty(model, profiles, candidates).item()) < 1e-5
    for row, profile in zip(rows, profiles):
        ids = sampler.sample_ids(row, profile)
        assert len(ids) == len(set(ids))
        assert all(times[i] < row['timestamp'] for i in ids[1:])
        assert not {index[item] for item in row['seen_item_ids']} & set(ids)
    print('SMOKE OK: temporal data, mixed negatives, projection forward; synthetic text vectors, NO download or training')


def run(a):
    if a.smoke:
        smoke(a.data_dir, a.projection_architecture)
        return
    if a.output_dir.exists():
        raise FileExistsError('Choose a new output directory')
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    manifest, catalog, index, times, splits = read_data(a.data_dir)
    features, feature_key = text_features(a, catalog, device)
    popularity_path = a.data_dir / 'catalog/train_popularity.parquet'
    if not popularity_path.exists():
        raise ValueError('Full train popularity is missing: rebuild dataset with the updated preparation script')
    popularity_rows = pq.read_table(popularity_path).to_pylist()
    counts = {row['item_id']: row['positive_count'] for row in popularity_rows}
    if set(counts) != set(index) or any(value < 0 for value in counts.values()):
        raise ValueError('Invalid train popularity catalog')
    if sum(counts.values()) != manifest['train_popularity_events']:
        raise ValueError('Train popularity count mismatch')
    popularity = np.array([counts[row['item_id']] for row in catalog], dtype=np.float32)
    model = make_model(features.shape[1], a).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.learning_rate, weight_decay=a.weight_decay)
    sampler = CandidateSampler(features, index, times, a.negatives, a.hard_negatives, a.hard_pool_size, a.seed)
    loader = DataLoader(splits['train'], batch_size=a.batch_size, shuffle=True, collate_fn=sampler,
                        num_workers=0, generator=torch.Generator().manual_seed(a.seed))
    a.output_dir.mkdir(parents=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(a).items()}
    config.update(catalog_policy='strict_first_seen_before_event_v1',
                  train_queries_before_availability_filter=manifest['splits']['train'],
                  train_queries_used=len(splits['train']),
                  train_queries_unavailable_target=manifest['splits']['train'] - len(splits['train']),
                  resolved_device=device, torch_version=str(torch.__version__), feature_cache_key=feature_key,
                  dataset_manifest_sha256=hashlib.sha256((a.data_dir / 'manifest.json').read_bytes()).hexdigest())
    (a.output_dir / 'config.json').write_text(json.dumps(config, indent=2))
    evaluate_args = (features, index, times, popularity, manifest['train_end_exclusive'], device, a.k)
    baseline = evaluate(None, splits['validation'], *evaluate_args, a.eval_max_queries, a.seed)
    (a.output_dir / 'baselines.json').write_text(json.dumps(baseline, indent=2))
    def save_checkpoint(epoch):
        torch.save({'format_version': 3 if a.projection_architecture == 'residual' else 2,
                    'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    'input_dim': features.shape[1], 'embedding_dim': a.embedding_dim,
                    'projection_architecture': a.projection_architecture,
                    'residual_scale': a.residual_scale, 'dropout': a.dropout,
                    'epoch': epoch, 'feature_cache_key': feature_key}, a.output_dir / 'best.pt')

    initial = evaluate(model, splits['validation'], *evaluate_args, a.eval_max_queries, a.seed)
    best = initial['models']['two_tower']['all'][f'ndcg@{a.k}']
    stale, best_epoch = 0, 0
    save_checkpoint(0)
    (a.output_dir / 'best_validation.json').write_text(json.dumps(initial, indent=2))
    (a.output_dir / 'initial_validation.json').write_text(json.dumps(initial, indent=2))
    if a.projection_architecture == 'residual':
        expected = baseline['models']['frozen_semantic_mean']['all'][f'ndcg@{a.k}']
        if abs(best - expected) > 1e-6:
            raise ValueError('Residual initialization failed to preserve the semantic baseline')
    with (a.output_dir / 'metrics.jsonl').open('a') as stream:
        stream.write(json.dumps({'epoch': 0, 'validation': initial}) + '\n')
    for epoch in range(1, a.epochs + 1):
        model.train()
        loss_sum = ranking_sum = regularization_sum = count = 0
        for profiles, candidates in loader:
            profiles, candidates = profiles.to(device), candidates.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(profiles, candidates, a.temperature)
            ranking_loss = nn.functional.cross_entropy(logits, torch.zeros(len(profiles), dtype=torch.long, device=device))
            # Frozen semantic geometry is a teacher, not a future-label target.
            penalty = semantic_penalty(model, profiles, candidates) if a.semantic_regularization else logits.new_zeros(())
            loss = ranking_loss + a.semantic_regularization * penalty
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item() * len(profiles)
            ranking_sum += ranking_loss.item() * len(profiles)
            regularization_sum += penalty.item() * len(profiles)
            count += len(profiles)
        metrics = evaluate(model, splits['validation'], *evaluate_args, a.eval_max_queries, a.seed)
        record = {'epoch': epoch, 'train_total_loss': loss_sum / count,
                  'train_sampled_softmax': ranking_sum / count,
                  'train_semantic_penalty': regularization_sum / count, 'validation': metrics}
        with (a.output_dir / 'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)
        score = metrics['models']['two_tower']['all'][f'ndcg@{a.k}']
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            (a.output_dir / 'best_validation.json').write_text(json.dumps(metrics, indent=2))
            save_checkpoint(epoch)
        else:
            stale += 1
        if stale >= a.patience:
            break
    checkpoint = torch.load(a.output_dir / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    with torch.no_grad():
        vectors = torch.cat([model.encode_items(c.to(device)).cpu() for c in features.split(2048)])
    np.save(a.output_dir / 'item_embeddings.npy', vectors.numpy())
    np.save(a.output_dir / 'text_embeddings.npy', features.numpy())
    (a.output_dir / 'item_ids.json').write_text(json.dumps([r['item_id'] for r in catalog]))
    summary = {'best_epoch': best_epoch, f'best_validation_ndcg@{a.k}': best,
               'validation_baseline_ndcg': {name: groups['all'][f'ndcg@{a.k}'] for name, groups in baseline['models'].items()},
               'beats_frozen_semantic_validation': best > baseline['models']['frozen_semantic_mean']['all'][f'ndcg@{a.k}'],
               'epochs_completed': epoch, 'test_evaluated': False}
    if a.evaluate_test:
        test = pq.read_table(a.data_dir / 'interactions/test.parquet').to_pylist()
        summary['test'] = evaluate(model, test, *evaluate_args, 0, a.seed)
        summary['test_evaluated'] = True
    (a.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
