"""Run SANSA, the popularity extension and a dense EASE control on ReChorus."""
import argparse
import ast
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch  # Load the PyTorch runtime before MKL on Windows.
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg.lapack import dpotrf, dpotri
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parent / "tmp" / "ReChorus-master"
DATA = ["Grocery_and_Gourmet_Food", "MovieLens_1M"]
DENSITIES = [.001, .005, .01]
BETAS = [0., .05, .15, .3, .6, 1.]


def dense_ease(gram, ridge):
    """Dense reference only. LAPACK overwrites the Cholesky triangle in place."""
    a = gram.toarray(order="F")
    a.flat[::len(a)+1] += ridge
    a, info = dpotrf(a, lower=True, clean=False, overwrite_a=True)
    if info:
        raise ArithmeticError(info)
    a, info = dpotri(a, lower=True, overwrite_c=True)
    if info:
        raise ArithmeticError(info)
    for i in range(len(a)):
        a[i, i+1:] = a[i+1:, i]
    a = a.T
    a /= -a.diagonal().copy()
    np.fill_diagonal(a, 0.)
    return a


def examples(corpus, phase):
    df = corpus.data_df[phase]
    return (df.user_id.to_numpy(), np.column_stack((df.item_id, np.asarray(df.neg_items.tolist()))))


def metrics(scores, runner):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite prediction")
    return {k.lower().replace("@", ""): float(v) for k, v in
            runner.evaluate_method(scores, [5, 10, 20], ["NDCG", "HR"]).items()}


def predict(model, pair, dense=None, batch=256):
    u, i = pair
    chunks = []
    for start in range(0, len(u), batch):
        users = u[start:start+batch]
        items = i[start:start+batch]
        if dense is None:
            chunks.append(model.scores(users, items))
        else:
            y = model.x[users-1] @ dense
            chunks.append(np.take_along_axis(y, items-1, axis=1))
    return np.vstack(chunks)


def main(args):
    sys.path.insert(0, str(args.framework / "src"))
    from helpers.BaseReader import BaseReader
    from helpers.BaseRunner import BaseRunner
    from utils import utils
    def parse_lists(df):
        if "neg_items" in df:
            df["neg_items"] = df["neg_items"].apply(ast.literal_eval)
        return df
    utils.eval_list_columns = parse_lists
    from SANSA import SANSA, calibrate, incomplete_factor, post_factor, layers, scan, storage
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    name = args.dataset
    post = args.factor == "post"
    prefix = name + ("_post" if post else "")
    factorize = post_factor if post else incomplete_factor
    config = SimpleNamespace(path=str(args.framework / "data"), dataset=name, sep="\t",
                             device="cpu", model_path="", buffer=0, test_all=0,
                             dropout=0, num_neg=1, beta=0)
    corpus = BaseReader(config)
    model = SANSA(config, corpus, defer_fit=True)
    x = model.x
    gram = x.T @ x
    n = x.shape[1]
    dev = examples(corpus, "dev")
    stats = dict(users=x.shape[0], items=n, train=x.nnz, gram_nnz=gram.nnz,
                 dev=len(dev[0]), test=len(corpus.data_df["test"]), candidates=dev[1].shape[1],
                 train_cold_items=int((model.pop == 0).sum()))
    print(name, stats, flush=True)
    (folder / f"{name}_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    ridges = [10., 50., 200.] if name == DATA[0] else [100., 300., 800.]
    if post:
        # Match the initial (pre-shift) ridge chosen on dev in the ICF study.
        grid = pd.read_csv(folder / f"{name}_grid.csv")
        ridges = [float(grid.loc[grid.dev_ndcg10.idxmax(), "ridge"])]
    rows, winners, best, best_value = [], [], None, -np.inf
    for rho in DENSITIES:
        for ridge in ridges:
            tic = perf_counter()
            lower, d, perm, effective = factorize(gram, ridge, rho)
            inv = 2 * sp.eye(n, format="csc") - lower
            elapsed = perf_counter() - tic
            for step in range(3):
                begin = perf_counter()
                if step:
                    inv, loss = scan(lower, inv, max(n, int(rho * n**2)))
                    rows[-1]["residual"] = loss
                elapsed += perf_counter() - begin
                begin = perf_counter()
                model.encoder, model.decoder = layers(inv, d, perm)
                fit_s = elapsed + perf_counter() - begin
                if step == 2:
                    r = sp.eye(n, format="csc") - lower @ inv
                    final_loss = np.dot(r.data, r.data) / n
                    del r
                dev_scores = predict(model, dev)
                value = metrics(dev_scores, BaseRunner)["ndcg10"]
                row = dict(dataset=name, density=rho, ridge=ridge, effective=effective,
                           scans=step, dev_ndcg10=value, nnz=inv.nnz, fit_s=fit_s,
                           model_bytes=storage(model.encoder) + storage(model.decoder),
                           residual=final_loss if step == 2 else None)
                rows.append(row)
                if value > best_value:
                    best_value = value
                    best = (row, model.encoder, model.decoder, dev_scores)
                print(f"rho={rho} lambda={ridge:g}->{effective:g} scans={step} dev={value:.6f} fit={fit_s:.2f}s", flush=True)
            pd.DataFrame(rows).to_csv(folder / f"{prefix}_grid.csv", index=False)
    chosen, model.encoder, model.decoder, dev_raw = best
    tuning = []
    for beta in BETAS:
        scores = calibrate(dev_raw, model.pop[dev[1]-1], beta)
        tuning.append(dict(beta=beta, dev_ndcg10=metrics(scores, BaseRunner)["ndcg10"]))
    pd.DataFrame(tuning).to_csv(folder / f"{prefix}_calibration.csv", index=False)
    aug = max(tuning, key=lambda r: r["dev_ndcg10"])

    # Freeze all choices before using any test ranking.
    test = examples(corpus, "test")
    raw = predict(model, test)
    popularity = model.pop[test[1]-1]
    def record(label, scores, meta):
        rank = (scores >= scores[:, :1]).sum(1)
        np.save(folder / f"{prefix}_{label}.npy", rank)
        winners.append({**meta, "model":label, **metrics(scores, BaseRunner),
                        "tied": ((scores == scores[:, :1]).sum(1) > 1).mean()})
        print(winners[-1], flush=True)
    record("SANSA", raw, dict(**chosen, beta=0.))
    record("SANSA_Pop", calibrate(raw, popularity, aug["beta"]),
           {**chosen, **aug, "model_bytes":chosen["model_bytes"] + model.pop.nbytes})
    np.savez_compressed(folder / f"{prefix}_diagnostics.npz",
                        length=np.diff(x.indptr)[test[0]-1], freq=popularity[:, 0],
                        ties=(raw == raw[:, :1]).sum(1), zero=(raw[:, 0] == 0))
    if not args.skip_dense:
        begin = perf_counter()
        dense = dense_ease(gram, chosen["effective"])
        fit_s = perf_counter() - begin
        ref_dev = metrics(predict(model, dev, dense), BaseRunner)["ndcg10"]
        record("EASE", predict(model, test, dense),
               dict(dataset=name, effective=chosen["effective"], dev_ndcg10=ref_dev,
                    model_bytes=dense.nbytes, fit_s=fit_s))
    pd.DataFrame(winners).to_csv(folder / f"{prefix}_final.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--dataset", choices=DATA, required=True)
    parser.add_argument("--factor", choices=["icf","post"], default="icf")
    parser.add_argument("--skip-dense", action="store_true")
    with threadpool_limits(limits=6, user_api="blas"):
        main(parser.parse_args())

