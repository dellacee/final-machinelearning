"""
Giao diện web dự đoán nấm ăn được / độc bằng mô hình ROCK đã huấn luyện.

Backend dùng thư viện chuẩn (http.server) — KHÔNG thêm phụ thuộc nào ngoài
numpy đã có sẵn. Mô hình (mẫu đã gom cụm + ánh xạ cụm→lớp) nạp một lần khi
khởi động; mỗi yêu cầu /predict gọi ROCK.predict để gán điểm mới vào cụm.

Chạy:  python app/app.py   →  mở http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import os
import random
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

try:  # in tiếng Việt ổn định trên console Windows (mặc định cp1252)
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "..", "source_code"))

from mushroom_meta import (CLASS_LABELS, FEATURE_LABELS,  # noqa: E402
                           FEATURE_ORDER, LEGEND)
from rock import ROCK  # noqa: E402

MODEL_DIR = os.path.join(ROOT, "..", "models")
NPZ = os.path.join(MODEL_DIR, "rock_mushroom.npz")
META_JSON = os.path.join(MODEL_DIR, "rock_mushroom.json")
INDEX = os.path.join(ROOT, "index.html")

if not (os.path.exists(NPZ) and os.path.exists(META_JSON)):
    sys.exit("Chưa có mô hình. Hãy chạy trước:  python source_code/train_mushroom.py")

# ---- nạp mô hình ---------------------------------------------------------- #
_data = np.load(NPZ)
with open(META_JSON, encoding="utf-8") as f:
    META = json.load(f)

_rock = ROCK(n_clusters=META["n_clusters_found"], theta=META["theta"])
_rock.X_ = _data["X_train"]
_rock.labels_ = _data["labels"]

COLUMNS = META["onehot_columns"]
COL_INDEX = {c: i for i, c in enumerate(COLUMNS)}
CLUSTER_TO_CLASS = {int(k): v for k, v in META["cluster_to_class"].items()}
CLUSTER_PURITY = {int(k): v for k, v in META["cluster_purity"].items()}
EXAMPLES = META.get("examples", [])
COORDS = _data["coords"]      # (n, 2) tọa độ 2D (t-SNE) của các mẫu huấn luyện
Y_TRAIN = _data["y_train"]    # 0 = ăn được, 1 = độc
LABELS = _data["labels"]      # nhãn cụm của từng mẫu


def pick_example(kind: str) -> dict:
    """Trả về một mẫu nấm THẬT (kèm nhãn thật) để minh họa."""
    pool = EXAMPLES
    if kind == "edible":
        pool = [e for e in EXAMPLES if e["truth"] == "e"]
    elif kind == "poisonous":
        pool = [e for e in EXAMPLES if e["truth"] == "p"]
    return random.choice(pool) if pool else {}


def feature_schema() -> list[dict]:
    """Lược đồ đặc trưng cho frontend dựng dropdown."""
    return [{
        "feature": f,
        "label": FEATURE_LABELS[f],
        "options": [{"code": c, "label": lbl} for c, lbl in LEGEND[f].items()],
    } for f in FEATURE_ORDER]


def map_data() -> dict:
    """Dữ liệu bản đồ cụm 2D: tọa độ + nhãn cụm + lớp của từng mẫu huấn luyện."""
    sizes = {int(c): int((LABELS == c).sum()) for c in np.unique(LABELS)}
    points = [{"x": round(float(COORDS[i, 0]), 2), "y": round(float(COORDS[i, 1]), 2),
               "c": int(LABELS[i]), "k": int(Y_TRAIN[i])} for i in range(len(COORDS))]
    clusters = {str(c): {"cls": CLUSTER_TO_CLASS[c], "purity": round(CLUSTER_PURITY[c], 3),
                         "size": sizes[c]} for c in sizes}
    return {"points": points, "clusters": clusters,
            "theta": META["theta"], "n_train": len(COORDS)}


def query_sim(selection: dict[str, str]) -> dict:
    """selection = {feature: code} → vector tương đồng Jaccard tới toàn bộ mẫu
    huấn luyện. Client tự ngưỡng theo θ để dựng láng giềng/cụm (θ live)."""
    vec = np.zeros(len(COLUMNS), dtype=np.int8)
    for feat, code in selection.items():
        idx = COL_INDEX.get(f"{feat}_{code}")
        if idx is not None:
            vec[idx] = 1
    _, _, sim = _rock.predict(vec, return_scores=True)
    return {"sim": [round(float(s), 3) for s in sim[0]]}


# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self):  # noqa: N802
        route = urlparse(self.path)
        if route.path in ("/", "/index.html"):
            with open(INDEX, "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif route.path == "/features":
            self._json(feature_schema())
        elif route.path == "/model-info":
            self._json(META["metrics"])
        elif route.path == "/map-data":
            self._json(map_data())
        elif route.path == "/example":
            kind = parse_qs(route.query).get("kind", ["random"])[0]
            self._json(pick_example(kind))
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):  # noqa: N802
        if self.path != "/predict":
            self._send(404, b"not found", "text/plain")
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n) or b"{}")
            self._json(query_sim(payload.get("selection", {})))
        except Exception as e:  # noqa: BLE001
            self._json({"error": str(e)}, code=400)

    def log_message(self, *_):  # tắt log mỗi request cho gọn
        pass


def main() -> None:
    host, port = "127.0.0.1", 8000
    m = META["metrics"]
    print("=" * 60)
    print("  Phân loại nấm ăn được / độc  ·  mô hình ROCK")
    print("=" * 60)
    print(f"  Accuracy (tập kiểm tra) : {m['test_accuracy']:.1%}")
    print(f"  Recall lớp độc        : {m['poisonous_recall']:.1%}")
    print(f"  Mở trình duyệt tại    : http://{host}:{port}")
    print("  Nhấn Ctrl+C để dừng.")
    print("=" * 60)
    try:
        webbrowser.open(f"http://{host}:{port}")
    except Exception:  # noqa: BLE001
        pass
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
