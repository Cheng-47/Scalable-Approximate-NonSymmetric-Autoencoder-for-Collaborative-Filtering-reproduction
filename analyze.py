"""Audit saved ranks and calculate paired, user-clustered bootstrap intervals."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SETS = ["Grocery_and_Gourmet_Food", "MovieLens_1M"]
METRICS = ["ndcg5", "hr5", "ndcg10", "hr10", "ndcg20", "hr20"]


def user_boot(delta, groups, samples=2000):
    """Resample whole users; ratio of sums preserves event weighting."""
    rng = np.random.default_rng(2026)
    counts = np.bincount(groups)
    sums = np.bincount(groups, weights=delta)
    boots = []
    for start in range(0, samples, 32):
        draw = rng.integers(len(counts), size=(min(32, samples-start), len(counts)))
        boots.extend(sums[draw].sum(axis=1) / counts[draw].sum(axis=1))
    return np.quantile(boots, [.025, .975])


def audit(path, out, name):
    frames = []
    info = {}
    for key in ("train", "dev", "test"):
        f = path / name / (key + ".csv")
        info[key + "_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
        data = pd.read_csv(f, sep="\t").sort_values(["user_id", "time"])
        frames.append(data)
        info[key + "_nusers"] = int(data.user_id.nunique())
    tr, dev, te = frames
    combined = pd.concat(frames)
    assert not combined.duplicated(["user_id", "item_id"]).any()
    clicked = combined.groupby("user_id").item_id.agg(set).to_dict()
    for key, data in [("dev", dev), ("test", te)]:
        repeats = 0
        for u, raw in zip(data.user_id, data.neg_items):
            ids = ast.literal_eval(raw)
            assert len(ids) == 99 and clicked[u].isdisjoint(ids)
            repeats += len(set(ids)) < len(ids)
        info[key + "_negative_repeat_rows"] = repeats
    j = out / (name + "_audit.json")
    j.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(name, info)
    return np.unique(te.user_id.to_numpy(), return_inverse=True)[1]


def summarize(args):
    root = args.results
    summary, ci, slices = [], [], []
    baselines = pd.read_csv(root / "baselines.csv")
    for name in args.datasets:
        def file(s):
            return root / (name + "_" + s)
        cluster = file("cluster_sizes.npy")
        if args.audit:
            groups = audit(args.framework / "data", root, name)
            np.save(cluster, np.bincount(groups))
        else:
            sizes = np.load(cluster)
            groups = np.repeat(np.arange(len(sizes)), sizes)
        post = pd.read_csv(file("post_final.csv"))
        post["model"] = "post_" + post.model
        rows = pd.concat([baselines.loc[baselines.dataset == name],
                          pd.read_csv(file("final.csv")), post], ignore_index=True)
        diagnostics = np.load(file("diagnostics.npz"))
        values = {}
        for model, frame in rows.groupby("model", sort=False):
            scores = []
            for _, r in frame.iterrows():
                suffix = "" if pd.isna(r.seed) else "_" + str(int(r.seed))
                rank = np.load(file(model + suffix + ".npy"))
                assert len(rank) == len(groups) and np.all((rank >= 1) & (rank <= 100))
                for k in [5, 10, 20]:
                    hit = rank <= k
                    ndcg = hit / np.log2(rank+1)
                    np.testing.assert_allclose([hit.mean(), ndcg.mean()],
                                               [r["hr"+str(k)], r["ndcg"+str(k)]], atol=1e-12)
                    if k == 10:
                        scores.append(ndcg)
            values[model] = np.mean(scores, axis=0)
            summary.append(dict(dataset=name, model=model, runs=len(frame),
                                **frame[METRICS].mean().to_dict(),
                                sd_ndcg10=frame.ndcg10.std() if len(frame) > 1 else None))
        for left, right in [("SANSA_Pop","SANSA"), ("SANSA","EASE"),
                            ("SANSA_Pop","EASE"), ("SANSA_Pop","LightGCN"),
                            ("post_SANSA_Pop","post_SANSA"), ("post_SANSA","post_EASE"),
                            ("post_SANSA_Pop","post_EASE"), ("post_SANSA_Pop","LightGCN")]:
            delta = values[left] - values[right]
            lo, hi = user_boot(delta, groups)
            ci.append(dict(dataset=name, left=left, right=right,
                           delta=delta.mean(), low=lo, high=hi,
                           better=(delta>0).sum(), worse=(delta<0).sum(), tied=(delta==0).sum()))
        freq = diagnostics["freq"]
        median = np.median(freq)
        for label, mask in [("lower",freq<=median), ("upper",freq>median),
                            ("tie",diagnostics["ties"]>1), ("unique",diagnostics["ties"]==1)]:
            if mask.any():
                slices.append(dict(dataset=name, segment=label, median=median, events=mask.sum(),
                                   **{m:s[mask].mean() for m,s in values.items()}))
    for key, data in [("summary",summary), ("bootstrap",ci), ("segments",slices)]:
        frame = pd.DataFrame(data)
        frame.to_csv(root / (key + ".csv"), index=False)
        print(frame.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--framework", type=Path, default=ROOT.parent / "tmp/ReChorus-master")
    p.add_argument("--datasets", nargs="+", default=SETS)
    p.add_argument("--audit", action="store_true", help="Recheck splits and recreate cluster sizes")
    summarize(p.parse_args())

