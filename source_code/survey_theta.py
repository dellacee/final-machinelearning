"""
Khảo sát ngưỡng θ và đánh giá hiệu quả phân cụm ROCK trên tập Mushroom.

Logic hai bước (đã chỉnh, phiên bản notebook ở notebooks/survey_theta.ipynb):
  (1) KHÁM PHÁ PHÂN BỐ JACCARD → XÁC ĐỊNH MIỀN KHẢO SÁT. KHÔNG tiên đoán giá trị θ
      tối ưu (không có công thức tiên đoán như vậy trong bài báo gốc Guha 1999/2000).
      Mục đích duy nhất: loại các θ rõ ràng vô nghĩa (đồ thị quá đầy / quá rỗng) để
      tránh quét mù dải [0, 1]. Kết quả: miền khảo sát [0.30, 0.85].
  (2) QUÉT θ TRONG MIỀN ĐÓ + ĐO ĐA CHỈ SỐ.
        • Nội tại (không nhãn): Silhouette, Dunn, Davies-Bouldin, within-cluster sim.
        • Ngoại tại (nhãn binary, chỉ để đánh giá): Purity, V-measure, ARI, NMI, FMI.
        • An toàn ứng dụng: Recall lớp độc (out-of-sample 2000 điểm).
        • Chọn θ theo nguyên tắc: Recall ≥ 0.98 → Silhouette max → θ nhỏ hơn nếu hoà.

Đầu ra: figures/jaccard_dispersion.png, figures/theta_survey.png, results/theta_survey.csv
Chạy:  python source_code/survey_theta.py
"""

from __future__ import annotations

import csv
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (adjusted_rand_score, confusion_matrix,
                             davies_bouldin_score, fowlkes_mallows_score,
                             normalized_mutual_info_score, silhouette_score,
                             v_measure_score)

from mushroom_meta import FEATURE_ORDER
from rock import ROCK, jaccard_similarity

ROOT = os.path.dirname(__file__)
DATA = os.path.abspath(os.path.join(ROOT, "..", "data", "mushroom_clean.csv"))
FIG_DIR = os.path.abspath(os.path.join(ROOT, "..", "figures"))
RES_DIR = os.path.abspath(os.path.join(ROOT, "..", "results"))
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

N_SAMPLE = 800           # cùng cỡ mẫu với train_mushroom.py để kết quả áp dụng trực tiếp
N_TEST = 2000
N_CLUSTERS = 30
THETAS = [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]  # bỏ 0.30/0.85 (loại bằng lập luận bước 1)
RANDOM_STATE = 42

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 11,
    "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False,
})
GREEN, RED, BLUE, ORANGE = "#06A77D", "#E63946", "#2E86AB", "#F4A261"


def stratified_sample(y, n, rng):
    idx = []
    for cls in np.unique(y):
        pool = np.where(y == cls)[0]
        idx.append(rng.choice(pool, size=min(round(n * len(pool) / len(y)), len(pool)),
                              replace=False))
    out = np.concatenate(idx); rng.shuffle(out)
    return out


def purity(labels, y):
    return sum(np.bincount(y[labels == c]).max() for c in np.unique(labels)) / len(y)


def dunn_index(dist, labels):
    """(khoảng cách liên cụm nhỏ nhất) / (đường kính nội cụm lớn nhất); cao = tốt."""
    uniq = np.unique(labels)
    diam = max((dist[np.ix_(labels == c, labels == c)].max()
                for c in uniq if (labels == c).sum() > 1), default=np.nan)
    seps = [dist[np.ix_(labels == uniq[i], labels == uniq[j])].min()
            for i in range(len(uniq)) for j in range(i + 1, len(uniq))]
    return float(min(seps) / diam) if seps and diam > 0 else float("nan")


def main():
    print("=" * 74)
    print("Khảo sát θ và đánh giá phân cụm ROCK — Mushroom")
    print("=" * 74)

    df = pd.read_csv(DATA)
    y = (df["class"] == "p").astype(int).to_numpy()
    X = pd.get_dummies(df[FEATURE_ORDER]).to_numpy(np.int8)
    rng = np.random.default_rng(RANDOM_STATE)
    tr = stratified_sample(y, N_SAMPLE, rng)
    rest = np.setdiff1d(np.arange(len(y)), tr)
    te = rng.choice(rest, size=min(N_TEST, len(rest)), replace=False)
    Xs, ys, Xte, yte = X[tr], y[tr], X[te], y[te]
    print(f"Mẫu khảo sát: {len(Xs)} | tập kiểm tra: {len(Xte)}\n")

    # ---- (1) Khám phá phân bố Jaccard → MIỀN KHẢO SÁT ----------------------
    # Không tiên đoán θ tối ưu. Chỉ xác định biên dưới / biên trên hợp lý:
    #   - dưới 0.30: hầu hết các cặp là láng giềng → đồ thị quá đầy → vô nghĩa.
    #   - trên 0.85: rất ít cặp đạt → đồ thị quá rỗng → vô nghĩa.
    # Phân bố theo nhãn binary chỉ TRƯNG BÀY, không dùng để chọn θ.
    sim = jaccard_similarity(Xs)
    iu, ju = np.triu_indices(len(Xs), k=1)
    s = sim[iu, ju]
    same = ys[iu] == ys[ju]
    within, between = s[same], s[~same]
    q05, q50, q95, q99 = np.percentile(s, [5, 50, 95, 99])
    LO_BOUND, HI_BOUND = 0.30, 0.85
    print("[1] Phân bố Jaccard trên TOÀN BỘ cặp (không dùng nhãn):")
    print(f"    Quantile 5/50/95/99 : {q05:.3f} / {q50:.3f} / {q95:.3f} / {q99:.3f}")
    print(f"    → Miền khảo sát hợp lý: [{LO_BOUND:.2f}, {HI_BOUND:.2f}]")
    print("    Tham khảo (KHÔNG dùng để chọn θ):")
    print(f"      Trung bình cặp cùng lớp binary: {within.mean():.3f}")
    print(f"      Trung bình cặp khác lớp binary: {between.mean():.3f}\n")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bins = np.linspace(0, 1, 41)
    ax.hist(s, bins=bins, density=True, color=BLUE, alpha=0.30, label="Toàn bộ cặp")
    ax.hist(between, bins=bins, density=True, color=RED, alpha=0.45, label="Cặp khác lớp (tham khảo)")
    ax.hist(within, bins=bins, density=True, color=GREEN, alpha=0.45, label="Cặp cùng lớp (tham khảo)")
    ax.axvspan(LO_BOUND, HI_BOUND, color=ORANGE, alpha=0.15,
               label=f"Miền khảo sát [{LO_BOUND:.2f}, {HI_BOUND:.2f}]")
    ax.axvline(LO_BOUND, color=ORANGE, lw=1.3, ls=":")
    ax.axvline(HI_BOUND, color=ORANGE, lw=1.3, ls=":")
    ax.set_xlabel("Độ tương đồng Jaccard giữa hai cây nấm")
    ax.set_ylabel("Mật độ")
    ax.set_title("Bước 1 — Phân bố Jaccard và miền θ đáng khảo sát")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/jaccard_dispersion.png", dpi=160, bbox_inches="tight")
    plt.close()

    # ---- (2) Quét θ -------------------------------------------------------
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    print(f"[2] Quét θ (ROCK, k={N_CLUSTERS}); ROCK là O(n³) nên chờ chút…\n")
    print(f"    {'θ':>5} {'k':>4} {'Silhou':>7} {'Dunn':>6} {'Dav-Bo':>7} "
          f"{'purity':>7} {'V-meas':>7} {'ARI':>6} {'FMI':>6} {'poisRec':>8}")
    rows = []
    for th in THETAS:
        r = ROCK(n_clusters=N_CLUSTERS, theta=th).fit(Xs)
        lab = r.labels_; kf = len(np.unique(lab))
        sil = (silhouette_score(dist, lab, metric="precomputed") if 1 < kf < len(lab) else float("nan"))
        dunn = dunn_index(dist, lab)
        db = davies_bouldin_score(Xs.astype(float), lab)
        within_sim = np.mean([sim[np.ix_(lab == c, lab == c)][np.triu_indices((lab == c).sum(), 1)].mean()
                              for c in np.unique(lab) if (lab == c).sum() > 1])
        pur = purity(lab, ys)
        ari = adjusted_rand_score(ys, lab); nmi = normalized_mutual_info_score(ys, lab)
        vme = v_measure_score(ys, lab); fmi = fowlkes_mallows_score(ys, lab)
        c2c = {int(c): int(np.bincount(ys[lab == c]).argmax()) for c in np.unique(lab)}
        py = np.array([c2c[int(c)] for c in r.predict(Xte)])
        tn, fp, fn, tp = confusion_matrix(yte, py).ravel()
        rec = tp / (tp + fn) if (tp + fn) else float("nan")
        rows.append({"theta": th, "k_found": kf, "silhouette": round(sil, 3),
                     "dunn": round(dunn, 3), "davies_bouldin": round(db, 3),
                     "within_sim": round(float(within_sim), 3), "purity": round(pur, 3),
                     "v_measure": round(vme, 3), "ARI": round(ari, 3), "NMI": round(nmi, 3),
                     "fowlkes_mallows": round(fmi, 3), "poison_recall": round(rec, 3)})
        print(f"    {th:>5.2f} {kf:>4d} {sil:>7.3f} {dunn:>6.3f} {db:>7.3f} "
              f"{pur:>7.3f} {vme:>7.3f} {ari:>6.3f} {fmi:>6.3f} {rec:>8.3f}")

    with open(f"{RES_DIR}/theta_survey.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # Chọn θ theo nguyên tắc: (1) AN TOÀN trước — Recall lớp độc ≥ 0.98;
    # (2) trong số đó lấy Silhouette cao nhất (chất lượng nội tại);
    # (3) hòa thì lấy θ nhỏ hơn (cụm ít phân mảnh, điểm mới dễ có láng giềng).
    ok = [r for r in rows if r["poison_recall"] >= 0.98]
    best = (max(ok, key=lambda r: (r["silhouette"], -r["theta"])) if ok
            else max(rows, key=lambda r: r["purity"]))
    print(f"\n→ θ đề xuất = {best['theta']:.2f} "
          f"(Recall lớp độc={best['poison_recall']}, Silhouette={best['silhouette']}, "
          f"Purity={best['purity']}, k={best['k_found']}).")

    # ---- hình đường cong --------------------------------------------------
    th = [r["theta"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(th, [r["purity"] for r in rows], "o-", color=GREEN, label="Purity")
    ax.plot(th, [r["poison_recall"] for r in rows], "s-", color=RED, label="Recall lớp độc")
    ax.plot(th, [r["silhouette"] for r in rows], "^--", color=BLUE, label="Silhouette")
    ax.plot(th, [r["v_measure"] for r in rows], "d:", color=ORANGE, label="V-measure")
    ax.axvline(best["theta"], color="#444", lw=1.4, ls=":", label=f"θ chọn = {best['theta']:.2f}")
    ax.set_xlabel("Ngưỡng θ"); ax.set_ylabel("Giá trị chỉ số (cao = tốt)")
    ax.set_ylim(0, 1.05); ax.set_title("Khảo sát θ: nội tại (Silhouette) & ngoại tại (purity, Recall lớp độc)")
    ax.legend(frameon=False, fontsize=9, loc="lower center", ncol=2)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/theta_survey.png", dpi=160, bbox_inches="tight")
    plt.close()

    print(f"\nĐã lưu: {RES_DIR}/theta_survey.csv")
    print(f"        {FIG_DIR}/jaccard_dispersion.png")
    print(f"        {FIG_DIR}/theta_survey.png")


if __name__ == "__main__":
    main()
