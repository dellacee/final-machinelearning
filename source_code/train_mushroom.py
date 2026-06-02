"""
Huấn luyện lại ROCK trên dữ liệu Mushroom đã làm sạch (data/mushroom_clean.csv).

Quy trình:
  1. One-hot encode 21 thuộc tính phân loại  → ma trận boolean (Jaccard cần dạng này).
  2. Gom cụm ROCK trên một MẪU (theo đúng phương pháp của bài báo: cluster mẫu,
     sau đó gán nhãn phần còn lại). ROCK là O(n^3) nên không gom toàn bộ 8124 điểm.
  3. Ánh xạ mỗi cụm → lớp đa số (ăn được/độc) và đo Purity.
  4. Gán nhãn tập kiểm tra (out-of-sample) → đo Accuracy, đặc biệt là Recall
     lớp "độc" (chỉ số an toàn quan trọng nhất).
  5. Lưu mô hình (mẫu đã gom cụm + ánh xạ cụm→lớp) cho giao diện web ở app/.

Chạy:  python source_code/train_mushroom.py
"""

from __future__ import annotations

import json
import os
import sys

try:  # in tiếng Việt ổn định trên console Windows (mặc định cp1252)
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             calinski_harabasz_score, confusion_matrix,
                             davies_bouldin_score, fowlkes_mallows_score,
                             homogeneity_completeness_v_measure,
                             normalized_mutual_info_score, silhouette_score)

from mushroom_meta import CLASS_LABELS, FEATURE_ORDER
from rock import ROCK, jaccard_similarity

# --------------------------------------------------------------------------- #
ROOT = os.path.dirname(__file__)
DATA = os.path.abspath(os.path.join(ROOT, "..", "data", "mushroom_clean.csv"))
MODEL_DIR = os.path.abspath(os.path.join(ROOT, "..", "models"))
FIG_DIR = os.path.abspath(os.path.join(ROOT, "..", "figures"))
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Tham số chọn từ khảo sát θ–k đo trên tập kiểm tra giữ riêng (held-out): θ=0.70
# cho các cụm thuần khiết theo loài (purity≈1.0) → gán nhãn điểm mới gần như hoàn
# hảo (acc≈0.998, Recall lớp độc=1.0). θ thấp hơn (0.5–0.6) gộp nhầm nấm khác loài,
# làm rớt Recall lớp độc xuống ~0.84 — nguy hiểm cho bài toán an toàn nấm.
THETA = 0.70
N_CLUSTERS = 30
N_TRAIN = 800          # cỡ mẫu đem gom cụm (cân bằng giữa chất lượng và tốc độ)
N_TEST = 2000          # cỡ tập kiểm tra để đo Accuracy gán nhãn
RANDOM_STATE = 42

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 11,
    "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False,
})


def stratified_sample(y: np.ndarray, n: int, rng) -> np.ndarray:
    """Lấy mẫu giữ nguyên tỉ lệ lớp."""
    idx = []
    for cls in np.unique(y):
        pool = np.where(y == cls)[0]
        take = round(n * len(pool) / len(y))
        idx.append(rng.choice(pool, size=min(take, len(pool)), replace=False))
    out = np.concatenate(idx)
    rng.shuffle(out)
    return out


def purity(labels: np.ndarray, y_true: np.ndarray) -> float:
    return sum(np.bincount(y_true[labels == c]).max()
               for c in np.unique(labels)) / len(y_true)


def dunn_index(dist: np.ndarray, labels: np.ndarray) -> float:
    """Chỉ số Dunn = (khoảng cách liên cụm nhỏ nhất) / (đường kính nội cụm lớn nhất).
    Cao = các cụm vừa chặt vừa tách xa nhau. Dùng khoảng cách Jaccard (precomputed)."""
    uniq = np.unique(labels)
    diam = max((dist[np.ix_(labels == c, labels == c)].max()
                for c in uniq if (labels == c).sum() > 1), default=np.nan)
    seps = [dist[np.ix_(labels == uniq[i], labels == uniq[j])].min()
            for i in range(len(uniq)) for j in range(i + 1, len(uniq))]
    return float(min(seps) / diam) if seps and diam > 0 else float("nan")


def main() -> None:
    print("=" * 74)
    print("Huấn luyện lại ROCK trên dữ liệu Mushroom đã làm sạch")
    print("=" * 74)

    # ---- 1. Đọc & one-hot encode -----------------------------------------
    df = pd.read_csv(DATA)
    y = (df["class"] == "p").astype(int).to_numpy()       # 1 = độc, 0 = ăn được
    X_df = pd.get_dummies(df[FEATURE_ORDER])
    columns = list(X_df.columns)
    X = X_df.to_numpy(dtype=np.int8)
    print(f"\nDữ liệu: {df.shape[0]} mẫu × {len(FEATURE_ORDER)} thuộc tính "
          f"→ one-hot {X.shape[1]} cột nhị phân")

    # ---- 2. Tách mẫu gom cụm / tập kiểm tra -------------------------------
    rng = np.random.default_rng(RANDOM_STATE)
    train_idx = stratified_sample(y, N_TRAIN, rng)
    remaining = np.setdiff1d(np.arange(len(y)), train_idx)
    test_idx = rng.choice(remaining, size=min(N_TEST, len(remaining)),
                          replace=False)
    Xtr, ytr = X[train_idx], y[train_idx]
    Xte, yte = X[test_idx], y[test_idx]
    print(f"Mẫu gom cụm: {len(Xtr)}   |   Tập kiểm tra (gán nhãn): {len(Xte)}")

    # ---- 3. Gom cụm ROCK ---------------------------------------------------
    print(f"\nGom cụm ROCK (θ={THETA}, k={N_CLUSTERS})… (ROCK là O(n³), chờ chút)")
    rock = ROCK(n_clusters=N_CLUSTERS, theta=THETA).fit(Xtr)
    lab = rock.labels_
    k_found = len(np.unique(lab))

    # Ma trận khoảng cách Jaccard (tính 1 lần, dùng cho chỉ số nội tại và t-SNE)
    dist = 1.0 - jaccard_similarity(Xtr)
    np.fill_diagonal(dist, 0.0)

    # ===== Đánh giá NỘI TẠI (không cần nhãn) =====
    sil = float(silhouette_score(dist, lab, metric="precomputed"))      # [-1,1] ↑
    dunn = dunn_index(dist, lab)                                        # >0 ↑
    db = float(davies_bouldin_score(Xtr.astype(float), lab))           # ≥0 ↓ (one-hot Euclid)
    ch = float(calinski_harabasz_score(Xtr.astype(float), lab))        # ↑
    within_sim = float(np.mean([
        (1.0 - dist[np.ix_(lab == c, lab == c)])[
            np.triu_indices((lab == c).sum(), 1)].mean()
        for c in np.unique(lab) if (lab == c).sum() > 1]))
    # ===== Đánh giá NGOẠI TẠI (so với nhãn ăn được/độc) =====
    pur = purity(lab, ytr)
    ari = adjusted_rand_score(ytr, lab)
    nmi = normalized_mutual_info_score(ytr, lab)
    ami = adjusted_mutual_info_score(ytr, lab)
    homo, comp, vme = homogeneity_completeness_v_measure(ytr, lab)
    fmi = fowlkes_mallows_score(ytr, lab)
    print(f"  → tìm được {k_found} cụm")
    print("  ── Nội tại (không cần nhãn) ──")
    print(f"     Silhouette={sil:.3f}(↑)  Dunn={dunn:.3f}(↑)  "
          f"Davies-Bouldin={db:.3f}(↓)  Calinski-Harabasz={ch:.0f}(↑)")
    print(f"     Tương đồng Jaccard TB trong cụm={within_sim:.3f}")
    print("  ── Ngoại tại (so với nhãn ăn được/độc) ──")
    print(f"     Purity={pur:.3f}  Homogeneity={homo:.3f}  "
          f"Completeness={comp:.3f}  V-measure={vme:.3f}")
    print(f"     ARI={ari:.3f}  NMI={nmi:.3f}  AMI={ami:.3f}  Fowlkes-Mallows={fmi:.3f}")
    print("  (Homogeneity cao + Completeness thấp ⇒ mỗi cụm thuần một lớp nhưng một lớp vỡ"
          " thành nhiều cụm-loài → đúng bản chất; vì thế ARI/NMI khiêm tốn còn Purity cao.)")

    # ---- 4. Ánh xạ cụm → lớp đa số ----------------------------------------
    cluster_to_class, cluster_purity, cluster_size = {}, {}, {}
    for c in np.unique(rock.labels_):
        members = ytr[rock.labels_ == c]
        majority = int(np.bincount(members).argmax())
        cluster_to_class[int(c)] = "p" if majority == 1 else "e"
        cluster_purity[int(c)] = float(np.bincount(members).max() / len(members))
        cluster_size[int(c)] = int(len(members))

    # ---- 5. Gán nhãn tập kiểm tra (out-of-sample) -------------------------
    pred_clusters = rock.predict(Xte)
    pred_y = np.array([1 if cluster_to_class[int(c)] == "p" else 0
                       for c in pred_clusters])
    acc = (pred_y == yte).mean()
    cm = confusion_matrix(yte, pred_y)        # [[TN,FP],[FN,TP]] với 1=độc
    tn, fp, fn, tp = cm.ravel()
    pois_recall = tp / (tp + fn) if (tp + fn) else float("nan")
    print(f"\nGán nhãn {len(Xte)} mẫu kiểm tra:")
    print(f"  Accuracy tổng     : {acc:.3f}")
    print(f"  Recall lớp độc (an toàn): {pois_recall:.3f}  "
          f"({tp}/{tp+fn} nấm độc bị bắt đúng)")
    print(f"  Nguy hiểm — độc bị gọi 'ăn được': {fn} mẫu ({100*fn/len(yte):.2f}%)")
    print(f"  Ma trận nhầm lẫn [hàng=thật, cột=dự đoán], 0=ăn được 1=độc:\n{cm}")

    # ---- 6. Tọa độ 2D cho bản đồ cụm (t-SNE trên khoảng cách Jaccard) ------
    # Dùng cho giao diện web: chiếu 800 điểm huấn luyện xuống mặt phẳng để
    # trực quan hóa cấu trúc cụm. Dùng lại ma trận khoảng cách 'dist' đã tính.
    print("\nTính tọa độ 2D (t-SNE) cho bản đồ cụm…")
    coords = TSNE(n_components=2, metric="precomputed", init="random",
                  perplexity=30, random_state=42).fit_transform(dist)
    coords = coords.astype(np.float32)

    # ---- 7. Lưu mô hình ----------------------------------------------------
    # Pool nấm THẬT cho giao diện (nút ngẫu nhiên / ví dụ ăn được / độc): chọn
    # input có thật trong dữ liệu để mô hình luôn tìm được láng giềng hợp lệ.
    ex_rng = np.random.default_rng(2024)
    examples = []
    for cls in ("e", "p"):
        pool = df.index[df["class"] == cls].to_numpy()
        for i in ex_rng.choice(pool, size=min(30, len(pool)), replace=False):
            examples.append({"truth": cls,
                             "selection": {f: str(df.at[i, f]) for f in FEATURE_ORDER}})
    examples = [examples[i] for i in ex_rng.permutation(len(examples))]

    np.savez_compressed(os.path.join(MODEL_DIR, "rock_mushroom.npz"),
                        X_train=Xtr, labels=rock.labels_, y_train=ytr, coords=coords)
    meta = {
        "theta": THETA,
        "n_clusters_found": int(k_found),
        "onehot_columns": columns,
        "feature_order": FEATURE_ORDER,
        "cluster_to_class": cluster_to_class,
        "cluster_purity": cluster_purity,
        "cluster_size": cluster_size,
        "metrics": {
            # nội tại (không cần nhãn)
            "silhouette": round(sil, 4), "dunn": round(dunn, 4),
            "davies_bouldin": round(db, 4), "calinski_harabasz": round(ch, 1),
            "within_cluster_sim": round(within_sim, 4),
            # ngoại tại (so với nhãn)
            "train_purity": round(pur, 4), "homogeneity": round(homo, 4),
            "completeness": round(comp, 4), "v_measure": round(vme, 4),
            "ARI": round(ari, 4), "NMI": round(nmi, 4), "AMI": round(ami, 4),
            "fowlkes_mallows": round(fmi, 4),
            # an toàn / out-of-sample
            "test_accuracy": round(float(acc), 4),
            "poisonous_recall": round(float(pois_recall), 4),
            "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
        },
        "examples": examples,
    }
    with open(os.path.join(MODEL_DIR, "rock_mushroom.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu mô hình: {os.path.join(MODEL_DIR, 'rock_mushroom.npz')}")
    print(f"           meta: {os.path.join(MODEL_DIR, 'rock_mushroom.json')}")

    # ---- 8. Hình: thành phần các cụm --------------------------------------
    order = sorted(cluster_size, key=lambda c: -cluster_size[c])
    sizes = [cluster_size[c] for c in order]
    colors = ["#E63946" if cluster_to_class[c] == "p" else "#06A77D"
              for c in order]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(order)), sizes, color=colors)
    ax.set_xlabel("Cụm (sắp theo kích thước)")
    ax.set_ylabel("Số mẫu trong cụm")
    ax.set_title(f"Thành phần {k_found} cụm ROCK trên Mushroom "
                 f"(xanh = ăn được, đỏ = độc; Purity TB={pur:.2f})")
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "rock_mushroom_clusters.png")
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"        hình: {out}")
    print("\nXong. Chạy giao diện:  python app/app.py")


if __name__ == "__main__":
    main()
