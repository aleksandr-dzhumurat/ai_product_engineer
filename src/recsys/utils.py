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
