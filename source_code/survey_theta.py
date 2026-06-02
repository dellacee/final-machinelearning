"""
Khảo sát ngưỡng θ và đánh giá hiệu quả phân cụm ROCK trên tập Mushroom.

Logic hai bước:
  (1) DỰ ĐOÁN θ TỪ ĐỘ PHÂN TÁN DỮ LIỆU — phân tích phân bố độ tương đồng Jaccard,
      so sánh các cặp TRONG cùng lớp với các cặp KHÁC lớp. θ tốt nằm ở vùng tách phần
      lớn cặp khác loài (Jaccard thấp) khỏi các cặp cùng loài (Jaccard cao).
  (2) KIỂM CHỨNG BẰNG QUÉT θ — với mỗi θ chạy ROCK rồi đo:
        • Nội tại (không cần nhãn): Silhouette trên khoảng cách Jaccard, độ tương đồng
          trung bình trong cụm.
        • Ngoại tại (có nhãn): ARI, NMI, Purity.
        • An toàn: Recall lớp độc (out-of-sample).
      → vẽ đường cong, lưu CSV, đề xuất θ tối ưu.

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
THETAS = [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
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

    # ---- (1) Độ phân tán: phân bố Jaccard trong-lớp vs khác-lớp ------------
    sim = jaccard_similarity(Xs)
    iu, ju = np.triu_indices(len(Xs), k=1)
    s = sim[iu, ju]
    same = ys[iu] == ys[ju]
    within, between = s[same], s[~same]
    p_between = np.percentile(between, [90, 95, 99])
    print("[1] Độ phân tán (Jaccard) trên các cặp:")
    print(f"    Trong cùng lớp  : trung bình {within.mean():.3f}")
    print(f"    Khác lớp        : trung bình {between.mean():.3f}")
    print(f"    Phân vị 90/95/99 của cặp khác lớp: "
          f"{p_between[0]:.3f} / {p_between[1]:.3f} / {p_between[2]:.3f}")
    lo, hi = round(float(p_between[1]), 2), round(float(within.mean()) + 0.1, 2)
    print(f"    → Khoảng θ ứng viên (tách đa số cặp khác loài): ≈ [{lo}, {hi}]\n")

    fig, ax = plt.subplots(figsize=(6.6, 4))
    bins = np.linspace(0, 1, 41)
    ax.hist(between, bins=bins, density=True, color=RED, alpha=0.55, label="Cặp khác lớp")
    ax.hist(within, bins=bins, density=True, color=GREEN, alpha=0.55, label="Cặp cùng lớp")
    for t, c, lb in [(0.70, BLUE, "θ chọn = 0.70")]:
        ax.axvline(t, color=c, lw=2, ls="--", label=lb)
    ax.axvspan(lo, hi, color=ORANGE, alpha=0.12, label=f"Khoảng θ ứng viên [{lo}, {hi}]")
    ax.set_xlabel("Độ tương đồng Jaccard giữa hai cây nấm")
    ax.set_ylabel("Mật độ"); ax.set_title("Độ phân tán dữ liệu → dự đoán khoảng θ")
    ax.legend(frameon=False, fontsize=9)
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
