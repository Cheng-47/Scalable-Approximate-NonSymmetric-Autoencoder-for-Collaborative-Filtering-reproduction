"""Refit each selected SANSA configuration through the actual ReChorus runner.

Run after reproduce.py --prepare-only, or pass --results rerun to check a new run.
No metric or prediction files are modified.
"""
import argparse
import ast
import csv
from pathlib import Path
import sys

import torch
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent


def parse_lists(frame):
    if "neg_items" in frame:
        frame["neg_items"] = frame["neg_items"].apply(ast.literal_eval)
    return frame


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--framework", type=Path, default=HERE.parent / "tmp/ReChorus-master")
    cli.add_argument("--results", type=Path, default=HERE / "results")
    cli.add_argument("--dataset", default="MovieLens_1M",
                     choices=["MovieLens_1M", "Grocery_and_Gourmet_Food"])
    options = cli.parse_args()
    sys.path.insert(0, str(options.framework / "src"))
    from helpers.BaseReader import BaseReader
    from helpers.BaseRunner import BaseRunner
    from utils import utils
    from SANSA import SANSA

    utils.eval_list_columns = parse_lists
    parser = BaseReader.parse_data_args(argparse.ArgumentParser())
    parser = BaseRunner.parse_runner_args(parser)
    parser = SANSA.parse_model_args(parser)
    # Differ from the grid search's 256-row batches to check batch independence.
    parser.set_defaults(dataset=options.dataset, path=str(options.framework / "data"),
                        device=torch.device("cpu"), train=0, log_file="", buffer=0,
                        num_workers=0, eval_batch_size=173, topk="5,10,20")
    corpus = BaseReader(parser.parse_args([]))
    for factor, suffix in (("icf", ""), ("post", "_post")):
        prefix = options.dataset + suffix
        with (options.results / f"{prefix}_final.csv").open(encoding="utf8", newline="") as f:
            rows = {r["model"]: r for r in csv.DictReader(f) if r["dataset"] == options.dataset}
        for label in ("SANSA", "SANSA_Pop"):
            row = rows[label]
            args = parser.parse_args([
                "--factor", factor, "--ridge", row["ridge"], "--density", row["density"],
                "--scans", str(int(float(row["scans"]))), "--beta", row["beta"]])
            model = SANSA(args, corpus).to(args.device)
            np.testing.assert_equal(model.effective, float(row["effective"]))
            runner = BaseRunner(args)
            for phase in ("dev", "test"):
                data = model.Dataset(model, corpus, phase)
                data.prepare()
                scores = runner.predict(data)
                np.testing.assert_equal(scores.shape, (len(data), 100))
                if not np.isfinite(scores).all():
                    raise ValueError(f"{prefix} {label} {phase}: non-finite scores")
                metrics = runner.evaluate_method(scores, runner.topk, runner.metrics)
                if phase == "dev":
                    np.testing.assert_allclose(metrics["NDCG@10"], float(row["dev_ndcg10"]),
                                               atol=1e-12, rtol=0)
                else:
                    for key, value in metrics.items():
                        column = key.lower().replace("@", "")
                        np.testing.assert_allclose(value, float(row[column]), atol=1e-12, rtol=0)
                    ranks = (scores >= scores[:, :1]).sum(axis=1)
                    expected = np.load(options.results / f"{prefix}_{label}.npy", allow_pickle=False)
                    np.testing.assert_array_equal(ranks, expected)
                print(f"OK {prefix} {label} {phase} n={len(data)} NDCG@10={metrics['NDCG@10']:.8f}")


if __name__ == "__main__":
    with threadpool_limits(limits=6, user_api="blas"):
        main()
