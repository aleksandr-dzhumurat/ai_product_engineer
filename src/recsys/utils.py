import pandas as pd
import polars as pl

def prepare_evaluation_df(input_df, negatives_per_one_positive=2):
    input_df = pl.from_pandas(input_df) if isinstance(input_df, pd.DataFrame) else input_df
    key_fields = ['category']
    # Select distinct combinations of 'dt', 'StoreID', 'CustomerID', and 'IsOnline'
    prepared_input_df = (
        input_df
        .select(key_fields + ['CustomerID', 'ProductID']).unique()
        .with_columns([pl.lit(1).alias('target').cast(pl.Int64)])
    )
    print('Transformation started...')
    cadidates_full_df = (
        input_df.select(key_fields + ['CustomerID']).unique()
        .join(
            input_df.select(key_fields + ['ProductID']).unique(),
            on=key_fields,
            how='inner'
        )
        .join(
            prepared_input_df,
            on=key_fields+['ProductID', 'CustomerID'],
            how='left'
        )
    )
    print(f"Negative candidates: {cadidates_full_df.filter(pl.col('target').is_null()).height}, Positive samples: {input_df.height}")
    negative_candidates_df = (
        cadidates_full_df.filter(pl.col('target').is_null())
        .sample(n=int(input_df.height * negatives_per_one_positive), seed=42)
        .with_columns([pl.lit(0).alias('target').cast(pl.Int64)])
    )
    user_item_df = (
        pl.concat([
            prepared_input_df.select(key_fields+['CustomerID', 'ProductID', 'target']),
            negative_candidates_df.select(key_fields+['CustomerID', 'ProductID', 'target'])
        ])
        .sort(by=['CustomerID'])
    )
    print(f"Num negatives {user_item_df.to_pandas()['target'].value_counts(normalize=True).to_dict().get(0)}")
    return user_item_df

def prepare_sampled_pairs(input_df, negatives_per_one_positive=2, seed=42):
    """Sample unique unobserved pairs per category without a Cartesian join.

    Retains every distinct observed pair. Raises when the requested negative
    count is impossible or rejection sampling cannot converge on a dense group.
    """
    import numpy as np

    if negatives_per_one_positive < 0 or not np.isfinite(negatives_per_one_positive):
        raise ValueError("Negative ratio must be finite and nonnegative")
    columns = ["category", "CustomerID", "ProductID"]
    data = input_df.to_pandas() if isinstance(input_df, pl.DataFrame) else input_df
    positives = data[columns].dropna().drop_duplicates().copy()
    if positives.empty:
        raise ValueError("No observed pairs")
    rng = np.random.default_rng(seed)
    frames = [positives.assign(target=1)]
    for category, group in positives.groupby("category", sort=True):
        user_codes, users = pd.factorize(group["CustomerID"], sort=True)
        item_codes, products = pd.factorize(group["ProductID"], sort=True)
        num_items = len(products)
        total = len(users) * num_items
        observed = np.unique(user_codes.astype(np.int64) * num_items + item_codes)
        requested = int(len(observed) * negatives_per_one_positive)
        if requested > total - len(observed):
            raise ValueError(f"Not enough unobserved pairs in category {category!r}")
        if requested == 0:
            continue
        # Bounded temporary arrays; IDs encode (user_index, item_index).
        selected = set()
        observed_ids = set(observed.tolist())
        for _ in range(1000):
            remaining = requested - len(selected)
            if remaining == 0:
                break
            draw = rng.integers(total, size=min(max(remaining * 2, 1024), 100_000))
            for pair_id in draw:
                pair_id = int(pair_id)
                if pair_id not in observed_ids:
                    selected.add(pair_id)
                    if len(selected) == requested:
                        break
        if len(selected) != requested:
            raise ValueError("Negative sampling did not converge; reduce the ratio for dense data")
        ids = np.array(sorted(selected), dtype=np.int64)
        frames.append(pd.DataFrame({
            "category": category,
            "CustomerID": np.asarray(users)[ids // num_items],
            "ProductID": np.asarray(products)[ids % num_items],
            "target": 0,
        }))
    return pd.concat(frames, ignore_index=True)


def user_profile(row, item_index, item_features):
    """Normalized mean of item vectors from the event's positive history."""
    from scipy.sparse import csr_matrix
    from sklearn.preprocessing import normalize

    history_indices = [item_index[item] for item in row['history_item_ids']]
    if not history_indices:
        raise ValueError('Expected a nonempty positive history')
    if row['item_id'] in row['seen_item_ids']:
        raise ValueError('Target must not appear in positive history')
    return normalize(csr_matrix(item_features[history_indices].mean(axis=0)))


def eligible_items(row, item_index, item_times):
    """Indices known strictly before the event, excluding past positives."""
    import numpy as np

    eligible = np.asarray(item_times) < row['timestamp']
    seen_indices = [item_index[item] for item in row['seen_item_ids']]
    eligible[seen_indices] = False
    return np.flatnonzero(eligible)


def personalized_scores(row, item_index, item_features):
    """Cosine scores for an L2-normalized TF-IDF catalog and user profile."""
    profile = user_profile(row, item_index, item_features)
    return (item_features @ profile.T).toarray().ravel()


def ranking_result(scores, candidates, target, k):
    """Single-target hit and NDCG; ties favor the smaller catalog index."""
    import numpy as np

    if k <= 0:
        raise ValueError('k must be positive')
    if target not in candidates:
        return 0, 0.0
    values = scores[candidates]
    rank = int(
        np.sum(values > scores[target])
        + np.sum((values == scores[target]) & (candidates < target))
    ) + 1
    hit = int(rank <= k)
    return hit, float(1.0 / np.log2(rank + 1)) if hit else 0.0


def build_content_features(metadata):
    """Product attributes and card completeness, without ratings or TF-IDF.

    Returns a product-indexed frame and explicit categorical/numeric columns.
    No statistics are fitted on this metadata snapshot.
    """
    import re
    import numpy as np

    detail_fields = {
        'brand': 'Brand', 'manufacturer': 'Manufacturer',
        'item_form': 'Item Form', 'material': 'Material', 'size': 'Size',
        'color': 'Color', 'unit_count': 'Unit Count',
    }
    categorical = ['main_category', 'category_path', 'store', *detail_fields]
    numeric = [
        'price', 'price_missing', 'number_of_items', 'title_length',
        'title_word_count', 'description_length', 'feature_text_length',
        'feature_count', 'image_count', 'detail_count',
        'has_description', 'has_features',
    ]

    def category(value):
        if value is None:
            return '__MISSING__'
        if isinstance(value, (list, tuple)):
            value = ' > '.join(category(part) for part in value)
        return str(value).strip() or '__MISSING__'

    def text(value):
        if isinstance(value, list):
            return ' '.join(str(part) for part in value if part is not None)
        return str(value) if value is not None else ''

    def number(value):
        try:
            # Parse simple prices/counts only; do not guess currency conversions or ranges.
            cleaned = str(value).strip().replace('$', '').replace(',', '')
            if not re.fullmatch(r'\d+(?:\.\d+)?', cleaned):
                return np.nan
            parsed = float(cleaned)
            return parsed if np.isfinite(parsed) else np.nan
        except (TypeError, ValueError, OverflowError):
            return np.nan

    rows = []
    for item in metadata:
        details = item.get('details') or {}
        details = details if isinstance(details, dict) else {}
        title = text(item.get('title'))
        description = text(item.get('description'))
        feature_list = item.get('features') or []
        price = number(item.get('price'))
        images = item.get('images') or []
        row = {
            'ProductID': item['parent_asin'],
            'main_category': category(item.get('main_category')),
            'category_path': category(item.get('categories')),
            'store': category(item.get('store')),
            **{name: category(details.get(key)) for name, key in detail_fields.items()},
            'price': price, 'price_missing': int(np.isnan(price)),
            'number_of_items': number(details.get('Number of Items')),
            'title_length': len(title), 'title_word_count': len(title.split()),
            'description_length': len(description),
            'feature_text_length': len(text(feature_list)),
            'feature_count': len(feature_list) if isinstance(feature_list, list) else int(bool(feature_list)),
            'image_count': len(images) if isinstance(images, list) else 0,
            'detail_count': len(details),
            'has_description': int(bool(description.strip())),
            'has_features': int(bool(text(feature_list).strip())),
        }
        rows.append(row)
    frame = pd.DataFrame(rows).set_index('ProductID')
    if frame.index.has_duplicates:
        raise ValueError('Expected unique product metadata')
    frame[numeric] = frame[numeric].astype(np.float32)
    return frame[categorical + numeric], {'cat': categorical, 'num': numeric}
