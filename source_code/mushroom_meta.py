"""
Metadata cho tập dữ liệu UCI Mushroom — nguồn chân lý duy nhất (single source
of truth) dùng chung cho EDA notebook, huấn luyện và giao diện web.

Tập dữ liệu gồm 22 thuộc tính phân loại + nhãn `class` (e = ăn được, p = độc).
Sau khi làm sạch ta bỏ cột hằng `veil-type`, nên mô hình dùng 21 đặc trưng.

Mỗi đặc trưng ánh xạ ký tự viết tắt (mã UCI) sang nhãn tiếng người để hiển thị.
Legend lấy theo file agaricus-lepiota.names của UCI, chỉ giữ các mã thực sự
xuất hiện sau khi làm sạch.
"""

from __future__ import annotations

# Thứ tự 21 đặc trưng dùng để huấn luyện (đã bỏ veil-type vì là hằng số).
FEATURE_ORDER = [
    "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
    "gill-attachment", "gill-spacing", "gill-size", "gill-color",
    "stalk-shape", "stalk-root",
    "stalk-surface-above-ring", "stalk-surface-below-ring",
    "stalk-color-above-ring", "stalk-color-below-ring",
    "veil-color", "ring-number", "ring-type",
    "spore-print-color", "population", "habitat",
]

# Tên hiển thị tiếng Việt cho mỗi đặc trưng.
FEATURE_LABELS = {
    "cap-shape": "Hình dạng mũ",
    "cap-surface": "Bề mặt mũ",
    "cap-color": "Màu mũ",
    "bruises": "Có vết bầm",
    "odor": "Mùi",
    "gill-attachment": "Cách bám phiến nấm",
    "gill-spacing": "Khoảng cách phiến",
    "gill-size": "Kích thước phiến",
    "gill-color": "Màu phiến",
    "stalk-shape": "Hình dạng cuống",
    "stalk-root": "Gốc cuống",
    "stalk-surface-above-ring": "Bề mặt cuống trên vòng",
    "stalk-surface-below-ring": "Bề mặt cuống dưới vòng",
    "stalk-color-above-ring": "Màu cuống trên vòng",
    "stalk-color-below-ring": "Màu cuống dưới vòng",
    "veil-color": "Màu màng bao",
    "ring-number": "Số vòng",
    "ring-type": "Kiểu vòng",
    "spore-print-color": "Màu dấu bào tử",
    "population": "Mật độ mọc",
    "habitat": "Môi trường sống",
}

# Giải mã ký tự -> nhãn tiếng người cho từng đặc trưng.
LEGEND: dict[str, dict[str, str]] = {
    "cap-shape": {"b": "chuông", "c": "nón", "x": "lồi", "f": "phẳng",
                  "k": "u bướu", "s": "lõm"},
    "cap-surface": {"f": "sợi", "g": "rãnh", "y": "vảy", "s": "trơn"},
    "cap-color": {"n": "nâu", "b": "vàng nhạt", "c": "quế", "g": "xám",
                  "r": "xanh lá", "p": "hồng", "u": "tím", "e": "đỏ",
                  "w": "trắng", "y": "vàng"},
    "bruises": {"t": "có vết bầm", "f": "không"},
    "odor": {"a": "hạnh nhân", "l": "hồi", "c": "hắc ín", "y": "tanh cá",
             "f": "hôi", "m": "mốc", "n": "không mùi", "p": "hăng",
             "s": "cay nồng"},
    "gill-attachment": {"a": "dính cuống", "f": "tự do"},
    "gill-spacing": {"c": "khít", "w": "dày"},
    "gill-size": {"b": "rộng", "n": "hẹp"},
    "gill-color": {"k": "đen", "n": "nâu", "b": "vàng nhạt", "h": "sô-cô-la",
                   "g": "xám", "r": "xanh lá", "o": "cam", "p": "hồng",
                   "u": "tím", "e": "đỏ", "w": "trắng", "y": "vàng"},
    "stalk-shape": {"e": "phình to", "t": "thon nhỏ"},
    "stalk-root": {"b": "phình củ", "c": "chùy", "e": "đều",
                   "r": "có rễ", "missing": "(thiếu dữ liệu)"},
    "stalk-surface-above-ring": {"f": "sợi", "y": "vảy", "k": "tơ", "s": "trơn"},
    "stalk-surface-below-ring": {"f": "sợi", "y": "vảy", "k": "tơ", "s": "trơn"},
    "stalk-color-above-ring": {"n": "nâu", "b": "vàng nhạt", "c": "quế",
                               "g": "xám", "o": "cam", "p": "hồng", "e": "đỏ",
                               "w": "trắng", "y": "vàng"},
    "stalk-color-below-ring": {"n": "nâu", "b": "vàng nhạt", "c": "quế",
                               "g": "xám", "o": "cam", "p": "hồng", "e": "đỏ",
                               "w": "trắng", "y": "vàng"},
    "veil-color": {"n": "nâu", "o": "cam", "w": "trắng", "y": "vàng"},
    "ring-number": {"n": "không", "o": "một", "t": "hai"},
    "ring-type": {"e": "thoáng qua", "f": "loe", "l": "lớn",
                  "n": "không", "p": "rủ xuống"},
    "spore-print-color": {"k": "đen", "n": "nâu", "b": "vàng nhạt",
                          "h": "sô-cô-la", "r": "xanh lá", "o": "cam",
                          "u": "tím", "w": "trắng", "y": "vàng"},
    "population": {"a": "phong phú", "c": "thành cụm", "n": "đông",
                   "s": "rải rác", "v": "nhiều", "y": "đơn độc"},
    "habitat": {"g": "đồng cỏ", "l": "lá mục", "m": "đồng hoang",
                "p": "lối đi", "u": "đô thị", "w": "bãi thải", "d": "rừng"},
}

CLASS_LABELS = {"e": "Ăn được", "p": "Độc"}

CONSTANT_DROP = ["veil-type"]      # cột bị loại khi làm sạch (hằng số)
MISSING_TOKEN = "missing"          # giá trị thay cho NaN ở stalk-root


def decode(feature: str, code: str) -> str:
    """Đổi mã UCI sang nhãn tiếng người, vd decode('odor','a') -> 'hạnh nhân'."""
    return LEGEND.get(feature, {}).get(code, code)


def options(feature: str) -> list[tuple[str, str]]:
    """Danh sách (mã, nhãn) cho 1 đặc trưng — dùng dựng dropdown UI."""
    return list(LEGEND[feature].items())
