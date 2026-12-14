"""ReChorus GeneralModel extension. SANSA (Spišák et al., RecSys 2023), Algorithm 1.

Only fit() of the closed-form model uses the interaction history. It is built
from train.csv alone. Item i is column i-1 internally, as 0 is padding.
"""
import torch
import numpy as np
import scipy.sparse as sp
from scipy.linalg.lapack import dpotrf
from models.BaseModel import GeneralModel


def interactions(corpus):
    tr = corpus.data_df["train"]
    x = sp.csr_matrix((np.ones(len(tr)), (tr.user_id.to_numpy() - 1,
                                         tr.item_id.to_numpy() - 1)),
                      shape=(corpus.n_users - 1, corpus.n_items - 1))
    x.data.fill(1)
    return x


def _icf(a, ridge, cap):
    """Left-looking incomplete LDLᵀ. Keep the largest cap-1 entries below each pivot."""
    n = a.shape[0]
    d = np.empty(n)
    # incidence[j] gives retained (column k, position of row j in column k).
    incidence = [[] for _ in range(n)]
    rows, values = [], []
    work = np.zeros(n)
    for j in range(n):
        work[j:] = 0.
        s = slice(a.indptr[j], a.indptr[j + 1])
        work[a.indices[s]] = a.data[s]
        work[j] += ridge
        for k, pos in incidence[j]:
            v = values[k]
            work[rows[k][pos:]] -= (v[pos] * d[k]) * v[pos:]
        if not np.isfinite(work[j]) or work[j] <= 1e-10:
            raise np.linalg.LinAlgError("Nonpositive incomplete pivot")
        d[j] = work[j]
        keep = np.flatnonzero(work[j + 1:]) + j + 1
        if keep.size >= cap:
            if cap == 1:
                keep = keep[:0]
            else:
                keep = np.sort(keep[np.argpartition(-np.abs(work[keep]), cap - 2)[:cap-1]])
        for pos, row in enumerate(keep):
            incidence[row].append((j, pos))
        rows.append(keep)
        values.append(work[keep] / d[j])
    ptr = np.cumsum([0] + [len(r) for r in rows])
    lower = sp.csc_matrix((np.concatenate(values), np.concatenate(rows), ptr), (n, n))
    return lower + sp.eye(n, format="csc"), d


def incomplete_factor(gram, ridge, density):
    """Stable increasing graph degree order, then diagonal shift on breakdown."""
    if not 0 < density <= 1 or ridge <= 0:
        raise ValueError("density in (0,1] and ridge > 0 required")
    perm = np.argsort(np.diff(gram.tocsr().indptr), kind="stable")
    a = gram.tocsr()[perm, :].tocsc()[:, perm]
    n = len(perm)
    cap = max(1, int(n * density))
    for retry in range(12):
        effective = ridge * 2**retry
        try:
            lower, diag = _icf(a, effective, cap)
            return lower, diag, perm, effective
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("ICF failed after diagonal shifts")


def post_factor(gram, ridge, density):
    """Exact Cholesky + posterior drop. Dense LAPACK for course-scale data only."""
    n = gram.shape[0]
    perm = np.argsort(np.diff(gram.tocsr().indptr), kind="stable")
    a = gram.tocsr()[perm, :].tocsc()[:, perm].toarray(order="F")
    a.flat[::n+1] += ridge
    a, info = dpotrf(a, lower=True, clean=True, overwrite_a=True)
    if info:
        raise ArithmeticError(info)
    root = a.diagonal().copy()
    a /= root
    np.fill_diagonal(a, 0.)
    budget = max(n, int(density * n**2))
    need = min(n*(n-1)//2, budget-n)
    if not need:
        return sp.eye(n, format="csc"), root**2, perm, ridge
    # Streaming top-k threshold: keep only k magnitudes between blocks.
    top = np.empty(0)
    for offset in range(0, n, 256):
        block = np.abs(a[:, offset:offset+256]).ravel(order="F")
        top = np.concatenate([top, block])
        if top.size > need:
            top.partition(top.size - need)
            top = top[-need:].copy()
    cutoff = top.min()
    for offset in range(0, n, 256):
        block = a[:, offset:offset+256]
        block[np.abs(block) < cutoff] = 0.
    np.fill_diagonal(a, 1.)
    lower = prune(sp.csc_matrix(a), budget)
    return lower, root**2, perm, ridge


def prune(x, budget):
    """Global top magnitudes, preserving all existing diagonal ones."""
    x = x.tocsc()
    x.eliminate_zeros()
    if x.nnz <= budget:
        return x
    x.setdiag(0.)
    x.eliminate_zeros()
    k = budget - x.shape[0]
    if k < 0:
        raise ValueError("Budget must include the diagonal")
    if k:
        small = np.argpartition(np.abs(x.data), x.nnz-k)[:x.nnz-k]
        x.data[small] = 0.
    else:
        x.data.fill(0.)
    x.setdiag(1.)
    x.eliminate_zeros()
    x.sort_indices()
    return x


def scan(lower, inv, budget, block=128):
    """One UMR scan. Each column uses min_t ||r - t Lr||₂, then global dropping."""
    n = lower.shape[0]
    identity = sp.eye(n, format="csc")
    parts, loss = [], 0.
    for start in range(0, n, block):
        j = slice(start, min(n, start + block))
        old = inv[:, j]
        r = identity[:, j] - lower @ old
        loss += np.dot(r.data, r.data)
        lr = lower @ r
        num = np.asarray(lr.multiply(r).sum(axis=0)).ravel()
        den = np.asarray(lr.multiply(lr).sum(axis=0)).ravel()
        step = np.divide(num, den, out=np.zeros_like(num), where=den > 0.)
        parts.append(old + r.multiply(step))
    return prune(sp.hstack(parts, format="csc"), budget), loss / n


def layers(inv, diag, perm):
    """W = K P. Extract diag(Wᵀ D⁻¹ W) without a square product."""
    w = inv[:, np.argsort(perm)].tocsr()
    z0 = w.multiply((1. / diag)[:, None])
    r = np.asarray(w.multiply(z0).sum(axis=0)).ravel()
    if (r <= 0).any() or not np.isfinite(r).all():
        raise ArithmeticError("Invalid decoder scale")
    return w.T.tocsr(), z0.multiply(-1. / r).tocsr()


def storage(matrix):
    return matrix.indptr.nbytes + matrix.indices.nbytes + matrix.data.nbytes


def calibrate(scores, popularity, beta):
    """Candidate-list reranking. No labels or candidate positions are used."""
    if not beta:
        return scores
    def z(x):
        std = x.std(axis=1, keepdims=True)
        return (x - x.mean(axis=1, keepdims=True)) / np.where(std > 1e-12, std, 1.)
    return z(scores) + beta * z(np.log1p(popularity))


class SANSA(GeneralModel):
    reader, runner = "BaseReader", "BaseRunner"
    extra_log_args = ["ridge", "density", "scans", "beta", "factor"]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument("--ridge", type=float, default=100.)
        parser.add_argument("--density", type=float, default=.005)
        parser.add_argument("--scans", type=int, default=2)
        parser.add_argument("--beta", type=float, default=0.)
        parser.add_argument("--factor", choices=["icf", "post"], default="icf")
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus, *, defer_fit=False):
        super().__init__(args, corpus)
        self.x = interactions(corpus)
        self.pop = np.asarray(self.x.sum(axis=0)).ravel()
        self.beta = args.beta
        self.factor = getattr(args, "factor", "icf")
        if not defer_fit:
            self.fit(self.x.T @ self.x, args.ridge, args.density, args.scans)

    def fit(self, gram, ridge, density, scans):
        n = gram.shape[0]
        factorize = post_factor if self.factor == "post" else incomplete_factor
        lower, diag, perm, self.effective = factorize(gram, ridge, density)
        inv = 2 * sp.eye(n, format="csc") - lower
        self.losses = []
        for _ in range(scans):
            inv, loss = scan(lower, inv, max(n, int(density * n**2)))
            self.losses.append(loss)
        self.encoder, self.decoder = layers(inv, diag, perm)
        self.model_bytes = storage(self.encoder) + storage(self.decoder)
        return self

    def scores(self, users, items):
        history = self.x[users - 1]
        out = (history @ self.encoder) @ self.decoder + history
        return out[np.arange(len(users))[:, None], items - 1].toarray()

    def forward(self, feed_dict):
        users = feed_dict["user_id"].detach().cpu().numpy()
        items = feed_dict["item_id"].detach().cpu().numpy()
        pred = calibrate(self.scores(users, items), self.pop[items-1], self.beta)
        return {"prediction": torch.from_numpy(pred).to(self.device)}

