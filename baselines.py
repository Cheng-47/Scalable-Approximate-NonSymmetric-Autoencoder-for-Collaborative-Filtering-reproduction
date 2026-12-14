"""Run the ReChorus general recommenders on identical held-out candidates.

The training loop batches arrays directly. The readers, model forward methods,
BPR objective and evaluation are from the pinned ReChorus source tree.
"""
import argparse
import ast
import copy
import csv
from pathlib import Path
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parent
SETS = ["Grocery_and_Gourmet_Food", "MovieLens_1M"]
MODELS = ["POP", "BPRMF", "LightGCN"]
KS = [5, 10, 20]


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", type=Path, default=ROOT.parent / "tmp/ReChorus-master")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--datasets", nargs="+", default=SETS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=7)
    return parser.parse_args()


def load_rechorus(framework):
    src = framework.resolve() / "src"
    if not (src / "models/general/LightGCN.py").is_file():
        raise FileNotFoundError(f"Check --framework: {src}")
    sys.path.insert(0, str(src))
    from helpers.BaseReader import BaseReader
    from helpers.BaseRunner import BaseRunner
    from models.general.BPRMF import BPRMF
    from models.general.LightGCN import LightGCN, LGCNEncoder
    from models.general.POP import POP
    from utils import utils

    # The two Top-K input formats contain just one list-valued column.
    def parse_candidates(df):
        if "neg_items" in df:
            df["neg_items"] = df["neg_items"].apply(ast.literal_eval)
        return df

    utils.eval_list_columns = parse_candidates

    class PortableEncoder(LGCNEncoder):
        """Use the original parameters and propagation, without forced .cuda()."""

        def __init__(self, users, items, dim, adj, layers):
            torch.nn.Module.__init__(self)
            self.user_count, self.item_count = users, items
            self.emb_size, self.norm_adj = dim, adj
            self.layers = [dim] * layers
            self.embedding_dict = self._init_model()
            # Construct the same fixed graph once, in CSR storage for sparse.mm.
            matrix = torch.sparse_csr_tensor(
                torch.from_numpy(adj.indptr), torch.from_numpy(adj.indices),
                torch.from_numpy(adj.data), size=adj.shape)
            self.register_buffer("sparse_norm_adj", matrix, persistent=False)

    class PortableLightGCN(LightGCN):
        @staticmethod
        def build_adjmat(user_count, item_count, train_mat, selfloop_flag=False):
            # Sparse assembly of the original binary D^(-1/2) A D^(-1/2).
            u = np.repeat(np.arange(user_count),
                          [len(train_mat.get(x, ())) for x in range(user_count)])
            v = np.fromiter((i for x in range(user_count)
                             for i in train_mat.get(x, ())), dtype=np.int64) + user_count
            n = user_count + item_count
            adj = sp.csr_matrix((np.ones(2*len(u), np.float32),
                                 (np.r_[u, v], np.r_[v, u])), shape=(n, n))
            if selfloop_flag:
                adj += sp.eye(n, dtype=np.float32)
            scale = sp.diags(np.power(np.asarray(adj.sum(1)).ravel() + 1e-10, -.5))
            norm = (scale @ adj @ scale).tocsr()
            norm.sort_indices()
            return norm

        def _base_define_params(self):
            self.encoder = PortableEncoder(self.user_num, self.item_num,
                                           self.emb_size, self.norm_adj, self.n_layers)

    return BaseReader, BaseRunner, utils, dict(POP=POP, BPRMF=BPRMF, LightGCN=PortableLightGCN)


def batches(df, device, size=2048):
    user = df["user_id"].to_numpy(dtype=np.int64)
    items = np.column_stack((df["item_id"].to_numpy(), np.stack(df["neg_items"])))
    for i in range(0, len(user), size):
        part = slice(i, i+size)
        yield dict(user_id=torch.tensor(user[part], device=device),
                   item_id=torch.tensor(items[part], device=device, dtype=torch.long),
                   batch_size=len(user[part]))


@torch.no_grad()
def evaluate(model, data, runner):
    model.eval()
    pred = np.concatenate([model(batch)["prediction"].cpu().numpy() for batch in data])
    if not np.isfinite(pred).all():
        raise FloatingPointError("Non-finite prediction")
    rank = (pred >= pred[:, :1]).sum(axis=1)
    return runner.evaluate_method(pred, KS, ["NDCG", "HR"]), rank


def sample_epoch(users, items, seen, device):
    """Independent uniform negatives, rejecting train positives only."""
    neg = np.random.randint(1, seen.shape[1], size=len(users))
    reject = np.flatnonzero(seen[users, neg])
    while reject.size:
        neg[reject] = np.random.randint(1, seen.shape[1], size=len(reject))
        reject = reject[seen[users[reject], neg[reject]]]
    idx = np.random.permutation(len(users))
    return (torch.tensor(users[idx], device=device),
            torch.tensor(np.column_stack((items[idx], neg[idx])), device=device))


def run(args, corpus, name, seed, cls, runner, utils):
    utils.init_seed(seed)
    start = time.perf_counter()
    prefix = args.output / f"{corpus.dataset}_{name}_{seed}"
    print(prefix.name, "starting", flush=True)
    h = cls.parse_model_args(argparse.ArgumentParser()).parse_args([])
    h.device = torch.device(args.device)
    h.emb_size, h.n_layers = 64, 2
    model = cls(h, corpus).to(h.device)
    batch_size, lr = (8192, 0.005) if name == "LightGCN" else (2048, 0.003)
    l2 = 1e-6
    dev = list(batches(corpus.data_df["dev"], h.device))
    epoch, best_epoch, best_dev = 0, 0, -1.
    if name == "POP":
        best_dev = evaluate(model, dev, runner)[0]["NDCG@10"]
        batch_size = lr = l2 = 0
    else:
        optimizer = torch.optim.Adam(model.customize_parameters(), lr=lr, weight_decay=l2)
        train = corpus.data_df["train"]
        users = train["user_id"].to_numpy(dtype=np.int64)
        positives = train["item_id"].to_numpy(dtype=np.int64)
        seen = np.zeros((corpus.n_users, corpus.n_items), dtype=bool)
        seen[users, positives] = True
        if (seen.sum(1) == corpus.n_items-1).any():
            raise ValueError("A user has no valid negatives")
        with prefix.with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
            log = csv.writer(f)
            log.writerow(["epoch", "mean_loss", "dev_ndcg10", "dev_hr10", "seconds"])
            for epoch in range(1, args.epochs+1):
                tick = time.perf_counter()
                model.train()
                u, pairs = sample_epoch(users, positives, seen, h.device)
                losses = []
                for ub, ib in zip(u.split(batch_size), pairs.split(batch_size)):
                    # Both dot-product models score each column independently.
                    feed = dict(user_id=ub, item_id=ib, batch_size=len(ub))
                    optimizer.zero_grad(set_to_none=True)
                    loss = model.loss(model(feed))
                    loss.backward()
                    optimizer.step()
                    losses.append(loss.detach())
                m, _ = evaluate(model, dev, runner)
                ndcg = m["NDCG@10"]
                if ndcg > best_dev:
                    best_epoch, best_dev = epoch, ndcg
                    best_state = copy.deepcopy(model.state_dict())
                elapsed = time.perf_counter()-tick
                log.writerow([epoch, torch.stack(losses).mean().item(), ndcg, m["HR@10"], elapsed])
                f.flush()
                if epoch == 1 or epoch % 5 == 0:
                    print(f"  epoch {epoch} dev NDCG@10={ndcg:.5f} ({elapsed:.2f}s)", flush=True)
                if epoch - best_epoch >= args.patience:
                    break
        model.load_state_dict(best_state)

    met, rank = evaluate(model, batches(corpus.data_df["test"], h.device), runner)
    np.save(prefix.with_suffix(".npy"), rank)
    row = dict(dataset=corpus.dataset, model=name, seed=seed, best_epoch=best_epoch,
               dev_ndcg10=best_dev)
    row.update({k.lower().replace("@", ""): v for k, v in met.items()})
    row.update(epochs=epoch, batch_size=batch_size, lr=lr, l2=l2,
               seconds=round(time.perf_counter()-start, 3))
    print(row, flush=True)
    return row


def write_row(path, row):
    # Re-running a subset replaces only that subset of summary rows.
    keys = ("dataset", "model", "seed")
    rows = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if any(str(row[k]) != r[k] for k in keys)]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows + [row])


def main():
    args = cli()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    reader, runner, utils, classes = load_rechorus(args.framework)
    corpora = {}
    for seed in args.seeds:
        for dataset in args.datasets:
            if dataset not in corpora:
                params = argparse.Namespace(dataset=dataset, path=args.framework/"data", sep="\t")
                corpora[dataset] = reader(params)
            for name in args.models:
                if name == "POP" and seed != args.seeds[0]:
                    continue
                row = run(args, corpora[dataset], name, 42 if name == "POP" else seed,
                          classes[name], runner, utils)
                write_row(args.output/"baselines.csv", row)


if __name__ == "__main__":
    main()
