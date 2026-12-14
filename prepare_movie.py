"""ReChorus MovieLens-1M Top-K protocol, using only general CF columns.

Based on data/MovieLens_1M/MovieLens-1M.ipynb at THUwangcy/ReChorus
c164ec4303cc20ddcfbd1b57de366a481811d1e5. See the GroupLens terms at
https://grouplens.org/datasets/movielens/1m/ before downloading.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
# TFDS archive digest and the repacked copy used for this experiment
# (AbhiRaa/movielens-recommender-systems@106468db, ml-1m.zip).
# The ratings file is checked independently of the archive container.
ARCHIVES = {
    "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20",
    "231dd88536a30f67d1f7b666050659f836ab66f1ba0752ab686b3c605f9a093b",
}
RATINGS_SHA256 = "506d64ca44484487c11dc2d9a28de5c54948213e6b96285e298afe28d6ea4e0f"
TMP = Path(__file__).resolve().parent.parent / "tmp"
OUT = TMP / "ReChorus-master" / "data" / "MovieLens_1M"


def load_ratings(archive):
    if archive.is_file():
        content = archive.read_bytes()
    else:
        with urlopen(URL, timeout=90) as response:
            content = response.read()
    if sha256(content).hexdigest() not in ARCHIVES:
        raise ValueError(f"MovieLens-1M checksum mismatch for {archive}")
    if not archive.is_file():
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(content)
    with ZipFile(BytesIO(content)) as zf:
        records = zf.read("ml-1m/ratings.dat")
    if sha256(records).hexdigest() != RATINGS_SHA256:
        raise ValueError("Unexpected MovieLens-1M ratings")
    return pd.read_csv(BytesIO(records.replace(b"::", b",")),
                       names=["user_id", "item_id", "rating", "time"])


def split(raw):
    # The notebook computes frequencies once on positive ratings and filters
    # both sides simultaneously. Its loop ends after this pass on ML-1M.
    pos = raw[raw.rating >= 4]
    users = pos.user_id.value_counts()
    items = pos.item_id.value_counts()
    kept = raw[raw.user_id.isin(users[users >= 5].index) &
               raw.item_id.isin(items[items >= 5].index)]
    data = kept.loc[kept.rating >= 4, ["user_id", "item_id", "time"]].copy()
    # Pin UTC+8 instead of datetime.fromtimestamp's host-local timezone.
    origin = (kept.time.min() + 8 * 3600) // 86400
    day = (data.time + 8 * 3600) // 86400 - origin
    train_end, dev_end = int(day.max() * 0.8), int(day.max() * 0.9)
    train = data[day <= train_end].copy()
    heldout = data[(day > train_end) & data.user_id.isin(train.user_id) &
                   data.item_id.isin(train.item_id)].sort_values("time", kind="stable")
    dev = heldout[day.loc[heldout.index] <= dev_end].copy()
    test = heldout[day.loc[heldout.index] > dev_end].copy()
    print(f"{len(raw)} ratings, {len(kept)} filtered, {len(data)} positive. "
          f"Cutoff days {train_end}/{dev_end} of {day.max()}.")
    # The notebook assigns one-based IDs by sorting the original string IDs.
    for col in ["user_id", "item_id"]:
        mapping = {v: i for i, v in enumerate(sorted(train[col].unique(), key=str), 1)}
        for frame in [train, dev, test]:
            frame[col] = frame[col].map(mapping)
    return train, dev, test


def negatives(frame, items, clicked, seed):
    # Use RandomState to retain the notebook's MT19937 stream. Indexing [0]
    # avoids deprecated conversion from a one-element array to a scalar.
    rng = np.random.RandomState(seed)
    samples = rng.choice(items, (len(frame), 99))
    for row, uid in zip(samples, frame.user_id):
        seen = clicked[uid].copy()
        for j in range(99):
            while row[j] in seen:
                row[j] = rng.choice(items, 1)[0]
            seen.add(row[j])
        if len(set(row)) != 99 or not clicked[uid].isdisjoint(row):
            raise ValueError("Invalid negative samples")
    return samples.tolist()


def prepare(archive, output):
    train, dev, test = split(load_ratings(archive))
    all_rows = pd.concat([train, dev, test], ignore_index=True)
    clicked = all_rows.groupby("user_id").item_id.agg(set).to_dict()
    items = all_rows.item_id.unique()
    if not (train.time.max() < dev.time.min() <= dev.time.max() < test.time.min()):
        raise ValueError("Split timestamps overlap")
    if all_rows.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Repeated user-item pair")
    dev["neg_items"] = negatives(dev, items, clicked, seed=1)
    test["neg_items"] = negatives(test, items, clicked, seed=2)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(("train", "dev", "test"), (train, dev, test)):
        file = output / (name + ".csv")
        frame.to_csv(file, sep="\t", index=False, lineterminator="\n")
        print(f"{name}: {len(frame)} rows, {frame.user_id.nunique()} users, "
              f"{frame.item_id.nunique()} items, sha256={sha256(file.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=TMP / "ml-1m.zip",
                        help="Official GroupLens ZIP file, downloaded if absent")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    prepare(args.archive, args.output)
