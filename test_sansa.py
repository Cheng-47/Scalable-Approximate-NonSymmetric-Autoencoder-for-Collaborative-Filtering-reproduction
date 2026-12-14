"""Numerical and interface-level invariants (no downloaded datasets needed)."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
import numpy as np
import pandas as pd
import scipy.sparse as sp
from experiment import DEFAULT, dense_ease
sys.path.insert(0, str(DEFAULT / "src"))
from SANSA import SANSA, incomplete_factor, post_factor, scan, layers, calibrate, prune
from helpers.BaseRunner import BaseRunner


class TestSansa(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.x = (rng.random((28, 13)) < .22).astype(float)
        self.g = sp.csc_matrix(self.x.T @ self.x)
        self.n = self.g.shape[0]
        self.eye = np.eye(self.n)

    def test_exact(self):
        l, d, p, lam = incomplete_factor(self.g, 8., 1.)
        a = self.g.toarray() + 8 * self.eye
        self.assertEqual(lam, 8.)
        self.assertFalse(np.array_equal(p, np.arange(self.n)))
        np.testing.assert_allclose((l @ sp.diags(d) @ l.T).toarray(),
                                   a[p][:, p], atol=1e-12)
        w, z = layers(sp.csc_matrix(np.linalg.inv(l.toarray())), d, p)
        expected = np.linalg.inv(a)
        expected /= -expected.diagonal().copy()
        np.fill_diagonal(expected, 0)
        np.testing.assert_allclose((w @ z).toarray() + self.eye, expected, atol=1e-12)
        np.testing.assert_allclose(dense_ease(self.g, 8.), expected, atol=1e-12)

    def test_scan(self):
        l, d, p, _ = incomplete_factor(self.g, 8., .35)
        k = 2 * sp.eye(self.n, format="csc") - l
        r0 = self.eye - (l @ k).toarray()
        np.testing.assert_allclose(r0, (l.toarray()-self.eye) @ (l.toarray()-self.eye), atol=1e-12)
        for _ in range(4):
            k, loss = scan(l, k, self.n**2, block=3)
            err = np.linalg.norm(self.eye - (l @ k).toarray())**2 / self.n
            self.assertLessEqual(err, loss + 1e-15)
        k = prune(k, 32)
        self.assertLessEqual(k.nnz, 32)
        np.testing.assert_allclose(k.diagonal(), 1)
        w, z = layers(k, d, p)
        np.testing.assert_allclose((w @ z).diagonal(), -1)

    def test_posterior(self):
        l, d, p, _ = post_factor(self.g, 8., 1.)
        a = self.g.toarray() + 8 * self.eye
        np.testing.assert_allclose((l @ sp.diags(d) @ l.T).toarray(),
                                   a[p][:, p], atol=1e-12)
        sparse, *_ = post_factor(self.g, 8., .25)
        self.assertLessEqual(sparse.nnz, int(.25 * self.n**2))
        np.testing.assert_allclose(sparse.diagonal(), 1)

    def test_framework(self):
        ids = np.nonzero(self.x)
        frame = pd.DataFrame(dict(user_id=ids[0]+1, item_id=ids[1]+1))
        corpus = SimpleNamespace(n_users=29, n_items=14, data_df={"train": frame})
        cfg = SimpleNamespace(device="cpu", model_path="", buffer=0, test_all=0, dropout=0,
                              num_neg=1, ridge=8., density=.35, scans=2, beta=0.)
        model = SANSA(cfg, corpus)
        batch = dict(user_id=torch.tensor([3, 4]), item_id=torch.tensor([[2,7,9],[6,3,1]]))
        scores = model(batch)["prediction"].numpy()
        full = self.x[[2,3]] @ ((model.encoder @ model.decoder).toarray() + self.eye)
        np.testing.assert_allclose(scores, np.take_along_axis(full, batch["item_id"].numpy()-1, 1), atol=1e-12)
        b = np.zeros((2, 3))
        self.assertEqual(BaseRunner.evaluate_method(b, [1], ["HR"])["HR@1"], 0.)
        pop = np.array([[1,2,3], [4,4,4]])
        self.assertTrue(np.isfinite(calibrate(b, pop, .5)).all())
        np.testing.assert_allclose(calibrate(scores[:, ::-1], pop[:, ::-1], .5),
                                   calibrate(scores, pop, .5)[:, ::-1], atol=1e-12)


if __name__ == "__main__":
    unittest.main()

