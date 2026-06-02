"""
Trực quan hóa 3D bản đồ gom cụm ROCK trên tập Mushroom (dùng Plotly).

Vì không gian Jaccard nhiều chiều, mọi phép chiếu xuống ít chiều đều bóp méo
khoảng cách. Thay vì chỉ một bản đồ 2D, script này sinh một biểu đồ 3D XOAY ĐƯỢC
với BA phép chiếu để so sánh, kèm chỉ số "độ trung thực" (trustworthiness) cho
biết phép chiếu nào giữ cấu trúc láng giềng tốt nhất:

  • PCA   — giữ phương sai toàn cục (tuyến tính).
  • MDS   — giữ trực tiếp khoảng cách Jaccard (sát bản chất ROCK nhất).
  • t-SNE — giữ cấu trúc cụm cục bộ (các đám tách rõ).

Đầu ra: rock_3d.html (mở bằng trình duyệt, không cần server).

Chạy:  python source_code/visualize_3d.py
"""

from __future__ import annotations

import json
import os
import sys

try:  # in tiếng Việt ổn định trên console Windows
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.manifold import MDS, TSNE, trustworthiness

sys.path.insert(0, os.path.dirname(__file__))
from rock import jaccard_similarity  # noqa: E402

ROOT = os.path.dirname(__file__)
MODEL_DIR = os.path.abspath(os.path.join(ROOT, "..", "models"))
OUT = os.path.abspath(os.path.join(ROOT, "..", "rock_3d.html"))

GREEN, RED = "#06A77D", "#E63946"
RANDOM_STATE = 42


def main() -> None:
    data = np.load(os.path.join(MODEL_DIR, "rock_mushroom.npz"))
    with open(os.path.join(MODEL_DIR, "rock_mushroom.json"), encoding="utf-8") as f:
        meta = json.load(f)

    X = data["X_train"].astype(np.int8)          # (n, 116) one-hot
    labels = data["labels"]                       # nhãn cụm
    y = data["y_train"]                           # 0 = ăn được, 1 = độc
    n = len(X)
    print(f"Nạp {n} mẫu huấn luyện ({X.shape[1]} cột one-hot), "
          f"{len(set(labels))} cụm.")

    # Ma trận khoảng cách Jaccard (dùng cho MDS, t-SNE, và đo độ trung thực)
    dist = (1.0 - jaccard_similarity(X)).astype(np.float64)
    np.fill_diagonal(dist, 0.0)

    print("Tính 3 phép chiếu 3D…")
    embeds = {
        "PCA": PCA(n_components=3, random_state=RANDOM_STATE).fit_transform(X.astype(float)),
        "MDS": MDS(n_components=3, dissimilarity="precomputed", random_state=RANDOM_STATE,
                   n_init=1, max_iter=300, normalized_stress="auto").fit_transform(dist),
        "t-SNE": TSNE(n_components=3, metric="precomputed", init="random",
                      perplexity=30, random_state=RANDOM_STATE).fit_transform(dist),
    }

    # Độ trung thực (trustworthiness): tỉ lệ láng giềng gần được bảo toàn sau khi chiếu
    trust = {name: trustworthiness(dist, emb, n_neighbors=10, metric="precomputed")
             for name, emb in embeds.items()}
    print("Độ trung thực (trustworthiness, càng cao càng giữ đúng láng giềng):")
    for name, t in trust.items():
        print(f"  {name:<6s}: {t:.3f}")

    # Màu & nhãn hover
    colors = np.where(y == 1, RED, GREEN)
    cls_name = np.where(y == 1, "Độc", "Ăn được")
    customdata = np.stack([labels.astype(str), cls_name], axis=1)
    hover = ("<b>%{customdata[1]}</b><br>Cụm #%{customdata[0]}"
             "<extra></extra>")

    # Mặc định hiện phép chiếu có độ trung thực cao nhất (giữ láng giềng đúng nhất)
    default = max(trust, key=trust.get)
    order = ["t-SNE", "MDS", "PCA"]
    fig = go.Figure()
    for name in order:
        emb = embeds[name]
        fig.add_trace(go.Scatter3d(
            x=emb[:, 0], y=emb[:, 1], z=emb[:, 2], mode="markers",
            marker=dict(size=3.2, color=colors, opacity=0.72, line=dict(width=0)),
            customdata=customdata, hovertemplate=hover,
            name=name, visible=(name == default), showlegend=False))

    def title_for(name):
        return (f"<b>Bản đồ gom cụm ROCK · Mushroom — 3D ({name})</b>"
                f"<br><span style='font-size:13px;color:#6b7280'>"
                f"🟢 ăn được · 🔴 độc — kéo để xoay, lăn chuột để zoom. "
                f"Độ trung thực phép chiếu này: {trust[name]:.2f} "
                f"(1.0 = giữ đúng hoàn toàn láng giềng)</span>")

    buttons = []
    for i, name in enumerate(order):
        vis = [j == i for j in range(len(order))]
        buttons.append(dict(label=f"{name}  (trust {trust[name]:.2f})",
                            method="update",
                            args=[{"visible": vis}, {"title.text": title_for(name)}]))

    fig.update_layout(
        title=dict(text=title_for(default), x=0.02, xanchor="left", y=0.97),
        updatemenus=[dict(buttons=buttons, direction="down", showactive=True,
                          x=0.01, xanchor="left", y=0.86, yanchor="top",
                          bgcolor="#ffffff", bordercolor="#e5e7eb")],
        annotations=[dict(text="Phép chiếu:", x=0.01, xref="paper", y=0.90,
                          yref="paper", showarrow=False, font=dict(size=12, color="#374151"))],
        scene=dict(xaxis_title="", yaxis_title="", zaxis_title="",
                   xaxis=dict(showspikes=False), yaxis=dict(showspikes=False),
                   zaxis=dict(showspikes=False)),
        margin=dict(l=0, r=0, t=70, b=0), template="plotly_white",
        font=dict(family="Segoe UI, Arial", size=13),
    )

    fig.write_html(OUT, include_plotlyjs=True, full_html=True,
                   config={"displaylogo": False})
    print(f"\nĐã sinh: {OUT}")
    print("Mở file này bằng trình duyệt để xoay/zoom bản đồ 3D.")


if __name__ == "__main__":
    main()
