"""
Step-by-step trace of ROCK on a tiny categorical dataset.

Six transactions over five items, two hidden clusters.  Used to produce
the worked example in the written report (Chapter 3).
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from rock import ROCK, jaccard_similarity

FIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

# ---- toy dataset: 6 transactions, 8 items ---------------------------------- #
# Block A (items 1..4): T1, T2, T3   |   Block B (items 5..8): T4, T5, T6
ITEMS = ["i1", "i2", "i3", "i4", "i5", "i6", "i7", "i8"]
TRANS = {
    "T1": ["i1", "i2", "i3", "i4"],
    "T2": ["i1", "i2", "i3"],
    "T3": ["i2", "i3", "i4"],
    "T4": ["i5", "i6", "i7", "i8"],
    "T5": ["i5", "i6", "i7"],
    "T6": ["i6", "i7", "i8"],
}
THETA = 0.40

ids = list(TRANS.keys())
n   = len(ids)
X   = np.array([[1 if it in TRANS[t] else 0 for it in ITEMS] for t in ids],
               dtype=np.int8)


def fmt(M, names):
    head = "      " + "  ".join(f"{n:>5s}" for n in names)
    lines = [head]
    for r, name in zip(M, names):
        lines.append(f"  {name:<3s} " + "  ".join(f"{v:5.2f}" if isinstance(v, float)
                                                  else f"{v:5d}" for v in r))
    return "\n".join(lines)


print("=" * 70)
print("ROCK trace example  ·  6 transactions, 8 items, theta = 0.40")
print("=" * 70)

print("\n[1] Bang giao dich  (1 = co mua mat hang):")
print("       " + "  ".join(f"{it:>3s}" for it in ITEMS))
for t, row in zip(ids, X):
    print(f"  {t}  " + "  ".join(f"{v:>3d}" for v in row))

print("\n[2] Ma tran tuong dong Jaccard:")
S = jaccard_similarity(X)
print(fmt(S.round(2).tolist(), ids))

print(f"\n[3] Ma tran lang gieng A (sim >= theta = {THETA}, bo duong cheo):")
A = (S >= THETA).astype(int)
np.fill_diagonal(A, 0)
print(fmt(A.tolist(), ids))

print("\n[4] Ma tran link L = A x A  (so lang gieng chung):")
L = A @ A
print(fmt(L.tolist(), ids))

# ---- compute goodness for every active pair --------------------------------
f = (1 - THETA) / (1 + THETA)
exp = 1.0 + 2.0 * f
print(f"\n[5] He so f(theta) = (1-{THETA})/(1+{THETA}) = {f:.4f}")
print(f"   So mu trong cong thuc goodness:  1 + 2f(theta) = {exp:.4f}")

print("\n[6] Diem goodness cua cac cap singleton (ni = nj = 1):")
print(f"   Mau so chung:  (1+1)^{exp:.2f} - 1 - 1 = {2**exp - 2:.4f}")
print(f"   Goodness = link / {2**exp - 2:.4f}")
pairs = []
for i in range(n):
    for j in range(i + 1, n):
        if L[i, j] > 0:
            g = L[i, j] / (2**exp - 2)
            pairs.append((g, ids[i], ids[j], L[i, j]))
pairs.sort(reverse=True)
for g, a, b, ln in pairs:
    print(f"   ({a}, {b}): link = {ln}, g = {g:.4f}")

# ---- run ROCK to verify ----------------------------------------------------
print("\n[7] Chay ROCK den khi con k = 2 cum:")
clf = ROCK(n_clusters=2, theta=THETA).fit(X)
for i, t in enumerate(ids):
    print(f"   {t} -> Cum {clf.labels_[i]}")

print(f"\n   So lan merge: {clf.n_merges_}")
print(f"   Lich su goodness: {[round(g, 3) for g in clf.history_]}")

# ---- visualize ------------------------------------------------------------- #
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))

axes[0].imshow(X, aspect="auto", cmap="Greys", interpolation="nearest")
axes[0].set_xticks(range(len(ITEMS))); axes[0].set_xticklabels(ITEMS)
axes[0].set_yticks(range(n));         axes[0].set_yticklabels(ids)
axes[0].set_title("Bảng giao dịch")

im = axes[1].imshow(S, cmap="viridis", vmin=0, vmax=1)
plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
axes[1].set_xticks(range(n)); axes[1].set_xticklabels(ids)
axes[1].set_yticks(range(n)); axes[1].set_yticklabels(ids)
axes[1].set_title(f"Jaccard similarity  (ngưỡng θ = {THETA})")

axes[2].imshow(A, cmap="Greys", interpolation="nearest")
axes[2].set_xticks(range(n)); axes[2].set_xticklabels(ids)
axes[2].set_yticks(range(n)); axes[2].set_yticklabels(ids)
axes[2].set_title(f"Ma trận láng giềng  (link = A·A)")

plt.tight_layout()
out = os.path.join(FIG_DIR, "rock_trace.png")
plt.savefig(out, dpi=170, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out}")
