"""
So sánh trực tiếp ROCK với các thuật toán gom cụm cùng họ trên cùng một mẫu
Mushroom (800 điểm), cùng số cụm k=30, cùng bộ chỉ số đánh giá.

Các thuật toán so sánh:
  • ROCK (theta=0.70)                  — link-based, dữ liệu phân loại.
  • k-modes                            — biến thể k-means cho dữ liệu phân loại.
  • Agglomerative (Jaccard, average)   — phân cấp dùng khoảng cách Jaccard.
  • Spectral (affinity = Jaccard)      — phân cụm phổ trên ma trận tương đồng.
  • k-means (one-hot, Euclid)          — tham chiếu "ngây thơ".

Chỉ số (đo trên cùng mẫu): Purity, ARI, NMI, V-measure, Silhouette(Jaccard).
Đầu ra: results/baseline_compare.csv, figures/baseline_compare.png
Chạy:  python source_code/compare_baselines.py
"""

from __future__ import annotations

import csv
import os
import sys
import warnings

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score, v_measure_score)

from mushroom_meta import FEATURE_ORDER
from rock import ROCK, jaccard_similarity

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(__file__)
DATA = os.path.abspath(os.path.join(ROOT, "..", "data", "mushroom_clean.csv"))
FIG_DIR = os.path.abspath(os.path.join(ROOT, "..", "figures"))
RES_DIR = os.path.abspath(os.path.join(ROOT, "..", "results"))
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)

N_SAMPLE, K, THETA, SEED = 800, 30, 0.70, 42
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11,
    "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False})
PALETTE = ["#2E86AB", "#06A77D", "#E63946", "#F4A261"]


def purity(labels, y):
    return sum(np.bincount(y[labels == c]).max() for c in np.unique(labels)) / len(y)


def evaluate(name, labels, ys, dist):
    kf = len(np.unique(labels))
    sil = (silhouette_score(dist, labels, metric="precomputed")
           if 1 < kf < len(labels) else float("nan"))
    return {"Thuật toán": name, "k": int(kf), "Purity": round(purity(labels, ys), 3),
            "ARI": round(adjusted_rand_score(ys, labels), 3),
            "NMI": round(normalized_mutual_info_score(ys, labels), 3),
            "V-measure": round(v_measure_score(ys, labels), 3),
            "Silhouette": round(float(sil), 3)}


def main():
    print("=" * 74)
    print("So sánh ROCK với các thuật toán gom cụm cùng họ — Mushroom")
    print("=" * 74)

    df = pd.read_csv(DATA)
    y = (df["class"] == "p").astype(int).to_numpy()
    Xoh = pd.get_dummies(df[FEATURE_ORDER]).to_numpy(np.int8)
    Xcat = df[FEATURE_ORDER].to_numpy()

    rng = np.random.default_rng(SEED)
    idx = []
    for c in np.unique(y):
        pool = np.where(y == c)[0]
        idx.append(rng.choice(pool, size=round(N_SAMPLE * len(pool) / len(y)), replace=False))
    idx = np.concatenate(idx); rng.shuffle(idx)
    Xs, Xc, ys = Xoh[idx], Xcat[idx], y[idx]
    sim = jaccard_similarity(Xs); dist = 1.0 - sim; np.fill_diagonal(dist, 0.0)
    print(f"Mẫu: {len(Xs)} điểm | k = {K} | đánh giá Silhouette trên khoảng cách Jaccard\n")

    rows = []
    # ROCK
    rows.append(evaluate("ROCK (θ=0.70)", ROCK(n_clusters=K, theta=THETA).fit(Xs).labels_, ys, dist))
    # k-modes
    try:
        from kmodes.kmodes import KModes
        km = KModes(n_clusters=K, init="Huang", n_init=3, random_state=SEED, verbose=0)
        rows.append(evaluate("k-modes", km.fit_predict(Xc), ys, dist))
    except Exception as e:  # noqa: BLE001
        print("  (Bỏ qua k-modes:", e, ")")
    # Agglomerative (Jaccard)
    agg = AgglomerativeClustering(n_clusters=K, metric="precomputed", linkage="average")
    rows.append(evaluate("Agglomerative (Jaccard)", agg.fit_predict(dist), ys, dist))
    # Spectral (affinity = Jaccard)
    sp = SpectralClustering(n_clusters=K, affinity="precomputed",
                            assign_labels="discretize", random_state=SEED)
    rows.append(evaluate("Spectral (Jaccard)", sp.fit_predict(sim), ys, dist))
    # k-means (one-hot)
    km2 = KMeans(n_clusters=K, n_init=10, random_state=SEED)
    rows.append(evaluate("k-means (one-hot)", km2.fit_predict(Xs.astype(float)), ys, dist))

    # in bảng
    cols = ["Thuật toán", "k", "Purity", "ARI", "NMI", "V-measure", "Silhouette"]
    print("  " + "".join(f"{c:>16}" if i else f"{c:<24}" for i, c in enumerate(cols)))
    for r in rows:
        print("  " + "".join(f"{r[c]:>16}" if i else f"{r[c]:<24}" for i, c in enumerate(cols)))

    with open(os.path.join(RES_DIR, "baseline_compare.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

    # hình: gom nhóm cột theo 4 chỉ số
    metrics = ["Purity", "ARI", "V-measure", "Silhouette"]
    names = [r["Thuật toán"] for r in rows]
    x = np.arange(len(names)); w = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for j, m in enumerate(metrics):
        ax.bar(x + (j - 1.5) * w, [r[m] for r in rows], w, label=m, color=PALETTE[j])
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Giá trị (cao = tốt)"); ax.set_ylim(0, 1.05)
    ax.set_title("So sánh ROCK với các thuật toán gom cụm cùng họ (Mushroom, k=30)")
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "baseline_compare.png"), dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nĐã lưu: {RES_DIR}/baseline_compare.csv  và  {FIG_DIR}/baseline_compare.png")


if __name__ == "__main__":
    main()
