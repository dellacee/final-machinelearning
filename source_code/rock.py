"""
ROCK — RObust Clustering using linKs (Guha, Rastogi, Shim, 1999).

A hierarchical agglomerative clustering algorithm for categorical / boolean
data.  Instead of pairwise distance, ROCK uses the *number of common
neighbours* between two points (the "link" count); pairs of clusters with
many shared neighbours are merged first.

Reference
---------
S. Guha, R. Rastogi, K. Shim.  "ROCK: A robust clustering algorithm for
categorical attributes."  In Proc. 15th IEEE ICDE, 1999.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


# --------------------------------------------------------------------------- #
#  Similarity                                                                 #
# --------------------------------------------------------------------------- #
def jaccard_similarity(X: np.ndarray) -> np.ndarray:
    """Pairwise Jaccard similarity for a 0/1 (boolean) matrix.

    sim(p, q) = |Tp ∩ Tq| / |Tp ∪ Tq|.

    Returns an (n × n) matrix with diagonal = 1.
    """
    X = X.astype(bool).astype(np.int32)
    inter = X @ X.T
    sizes = X.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - inter
    sim = np.zeros_like(inter, dtype=float)
    np.divide(inter, union, out=sim, where=union != 0)
    np.fill_diagonal(sim, 1.0)
    return sim


# --------------------------------------------------------------------------- #
#  Core ROCK clustering                                                       #
# --------------------------------------------------------------------------- #
class ROCK:
    """ROCK clustering for boolean / one-hot encoded categorical data.

    Parameters
    ----------
    n_clusters : target number of clusters.
    theta      : similarity threshold for the neighbour relation (0–1).
                 Higher θ ⇒ stricter neighbours ⇒ tighter clusters.
    """

    def __init__(self, n_clusters: int, theta: float = 0.5) -> None:
        if not 0.0 < theta < 1.0:
            raise ValueError("theta must lie in (0, 1)")
        self.n_clusters = n_clusters
        self.theta = theta
        self.labels_: np.ndarray | None = None
        self.X_: np.ndarray | None = None  # ma trận huấn luyện, cần cho predict
        self.n_merges_: int = 0
        self.history_: list[float] = []   # goodness of each merge

    # -------- helpers ------------------------------------------------------ #
    def _f(self) -> float:
        """f(θ) = (1 − θ) / (1 + θ)."""
        return (1.0 - self.theta) / (1.0 + self.theta)

    @staticmethod
    def _goodness(link: float, ni: int, nj: int, exp: float) -> float:
        if link <= 0:
            return -np.inf
        denom = (ni + nj) ** exp - ni ** exp - nj ** exp
        return link / denom if denom > 0 else -np.inf

    # -------- main fit ------------------------------------------------------ #
    def fit(self, X: np.ndarray) -> "ROCK":
        n = len(X)
        sim = jaccard_similarity(X)
        neigh = (sim >= self.theta).astype(np.int32)
        np.fill_diagonal(neigh, 0)
        L = neigh @ neigh                          # link matrix

        sizes   = np.ones(n, dtype=int)
        members = {i: [i] for i in range(n)}
        active  = list(range(n))                   # active cluster ids
        alive   = np.ones(n, dtype=bool)
        exp     = 1.0 + 2.0 * self._f()
        self.history_ = []

        while len(active) > self.n_clusters:
            best = (-np.inf, -1, -1)
            for a in range(len(active)):
                i = active[a]
                for b in range(a + 1, len(active)):
                    j = active[b]
                    g = self._goodness(L[i, j], sizes[i], sizes[j], exp)
                    if g > best[0]:
                        best = (g, i, j)
            g, i, j = best
            if g == -np.inf:
                break                              # no more linkable pairs

            # merge j into i
            for k in active:
                if k == i or k == j:
                    continue
                L[i, k] = L[i, k] + L[j, k]
                L[k, i] = L[i, k]
            members[i].extend(members[j])
            sizes[i] += sizes[j]
            alive[j] = False
            active.remove(j)
            del members[j]
            self.history_.append(float(g))
            self.n_merges_ += 1

        labels = np.full(n, -1, dtype=int)
        for cid, (_, ms) in enumerate(sorted(members.items())):
            for m in ms:
                labels[m] = cid
        self.labels_ = labels
        self.X_ = np.asarray(X)
        return self

    # -------- out-of-sample labeling --------------------------------------- #
    def predict(self, X_new: np.ndarray, return_scores: bool = False):
        """Gán điểm mới vào cụm đã học (out-of-sample labeling, ROCK gốc).

        Mỗi điểm p được gán vào cụm Ci tối đa hóa  Ni / (ni + 1)^f(θ),
        với Ni = số láng giềng của p trong Ci (Jaccard ≥ θ) và ni = cỡ cụm —
        đây là chuẩn hóa theo số link kỳ vọng như trong bài báo Guha et al.
        Điểm không có láng giềng nào (outlier) được gán theo điểm tương đồng
        nhất để vẫn trả về một nhãn.

        Trả về mảng nhãn; nếu return_scores=True trả thêm ma trận điểm
        (m × k) và ma trận tương đồng Jaccard (m × n) cho mục đích giải thích.
        """
        if self.X_ is None or self.labels_ is None:
            raise RuntimeError("Cần gọi fit() trước khi predict().")

        Xtr = self.X_.astype(bool).astype(np.int32)
        Xq = np.asarray(X_new)
        if Xq.ndim == 1:
            Xq = Xq[None, :]
        Xq = Xq.astype(bool).astype(np.int32)

        inter = Xq @ Xtr.T
        sizes_q = Xq.sum(axis=1)
        sizes_t = Xtr.sum(axis=1)
        union = sizes_q[:, None] + sizes_t[None, :] - inter
        sim = np.zeros_like(inter, dtype=float)
        np.divide(inter, union, out=sim, where=union != 0)
        neigh = sim >= self.theta

        k = int(self.labels_.max()) + 1
        f = self._f()
        scores = np.empty((len(Xq), k), dtype=float)
        for c in range(k):
            mask = self.labels_ == c
            Ni = neigh[:, mask].sum(axis=1)
            scores[:, c] = Ni / (mask.sum() + 1) ** f

        pred = scores.argmax(axis=1)
        no_neigh = scores.max(axis=1) <= 0
        if no_neigh.any():
            pred[no_neigh] = self.labels_[sim[no_neigh].argmax(axis=1)]

        if return_scores:
            return pred, scores, sim
        return pred
