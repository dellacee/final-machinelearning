# Đồ án Máy học — ROCK (RObust Clustering using linKs)

Đề tài: **ROCK** — thuật toán gom cụm phân cấp cho dữ liệu phân loại, dùng số *link* (số láng giềng chung) làm tín hiệu gộp, do Guha, Rastogi & Shim đề xuất năm 1999.

Đồ án trình bày lý thuyết + ví dụ minh họa từng bước, cài đặt Python, rồi **áp dụng trên tập dữ liệu nổi tiếng Mushroom (UCI)** — chính tập mà bài báo ROCK dùng để thực nghiệm: EDA → huấn luyện → giao diện web dự đoán nấm **ăn được / độc**.

## Cấu trúc thư mục

```
final/
├── BaoCao_ROCK.docx          # Báo cáo viết (Word, 9 chương)
├── build_report.js           # Script Node.js sinh báo cáo
├── eda.ipynb                 # EDA chi tiết 5 bước (Mục tiêu→Thao tác→Kết quả→Nhận xét)
├── rock_3d.html              # Bản đồ cụm 3D xoay được (Plotly) — mở bằng trình duyệt
├── data/
│   ├── mushroom_raw.csv      # Dữ liệu thô tải từ OpenML/UCI (8124 × 23)
│   └── mushroom_clean.csv    # Dữ liệu sạch do eda.ipynb sinh ra (dùng để train)
├── source_code/
│   ├── rock.py               # Thuật toán ROCK + predict() gán nhãn điểm mới
│   ├── mushroom_meta.py      # Bảng giải mã thuộc tính UCI (dùng chung)
│   ├── train_mushroom.py     # Huấn luyện ROCK + đánh giá đa chỉ số + lưu mô hình
│   ├── survey_theta.py       # Khảo sát θ (độ phân tán → quét θ → Silhouette,…) 
│   ├── visualize_3d.py       # Sinh rock_3d.html (Plotly 3D, dropdown PCA/MDS/t-SNE)
│   ├── trace_example.py      # Ví dụ minh họa từng bước trên 6 giao dịch (Chương 3)
│   └── requirements.txt
├── models/                   # Mô hình đã huấn luyện cho giao diện web
│   ├── rock_mushroom.npz     #   mẫu đã gom cụm + nhãn cụm + tọa độ 2D
│   └── rock_mushroom.json    #   ánh xạ cụm→lớp, lược đồ one-hot, 13 chỉ số, ví dụ
├── app/                      # Giao diện web (bản đồ cụm 2D tương tác, 0 phụ thuộc thêm)
│   ├── app.py                #   server http.server + /map-data + /predict
│   └── index.html            #   bản đồ cụm + thanh trượt θ + thả nấm mới
├── results/                  # theta_survey.csv (kết quả quét θ)
└── figures/                  # rock_trace, eda_*, rock_mushroom_clusters, jaccard_dispersion, theta_survey
```

## Cài đặt

```bash
cd source_code
pip install -r requirements.txt
```

## Quy trình chạy (lần lượt)

```bash
# 1) EDA: đọc → làm sạch → thống kê mô tả → trực quan, xuất data/mushroom_clean.csv
#    Mở eda.ipynb trong Jupyter và Run All, hoặc:
jupyter nbconvert --to notebook --execute --inplace eda.ipynb

# 2) Khảo sát θ + đánh giá phân cụm (Silhouette, Davies–Bouldin, V-measure, Recall lớp độc…)
python source_code/survey_theta.py     # → results/theta_survey.csv + figures/theta_survey.png

# 3) Huấn luyện ROCK ở θ tối ưu (O(n³) → gom cụm trên mẫu rồi gán nhãn phần còn lại)
python source_code/train_mushroom.py

# 4) Mở giao diện web (bản đồ cụm 2D tương tác)
python app/app.py            # → http://127.0.0.1:8000

# 5) Bản đồ cụm 3D xoay được (Plotly) — sinh file rồi mở bằng trình duyệt
python source_code/visualize_3d.py     # → rock_3d.html

# (tùy chọn) Ví dụ minh họa từng bước trên 6 giao dịch — Chương 3
python source_code/trace_example.py
```

## Làm sạch dữ liệu (bước 2 của EDA)

| Vấn đề                         | Xử lý                                                        |
|--------------------------------|-------------------------------------------------------------|
| `stalk-root` thiếu 2480 (30.5%) | Xem "thiếu" là **một hạng mục riêng** (như bài báo xử lý `?`) |
| `veil-type` chỉ 1 giá trị       | **Bỏ** cột hằng số (phương sai 0, vô nghĩa với gom cụm)      |
| Dòng trùng lặp                  | Kiểm tra: **0 dòng trùng** → giữ nguyên                    |

## Kết quả huấn luyện (θ = 0.70, k = 30, mẫu = 800)

| Chỉ số                              | Giá trị |
|-------------------------------------|---------|
| Purity cụm (train)          | 0.993   |
| Accuracy gán nhãn (2000 mẫu test)| **0.994** |
| Recall lớp **độc** (chỉ số an toàn) | **0.986** |
| Nấm độc bị gọi nhầm "ăn được"       | 0.65%   |

## Khảo sát θ & đánh giá chất lượng phân cụm

`survey_theta.py` (hoặc bản notebook `notebooks/survey_theta.ipynb`) chọn θ theo 2 bước:
(1) **xác định miền khảo sát [0.30, 0.85]** từ phân bố Jaccard (loại vùng đồ thị quá đầy / quá rỗng — *không* tiên đoán θ tối ưu);
(2) **quét θ** trong miền đó và đo nhiều chỉ số, chọn θ an toàn (Recall lớp độc ≥ 0.98) + Silhouette cao nhất → **θ = 0.70**.

Mô hình cuối được đánh giá bằng **bộ chỉ số đầy đủ** (lưu trong `models/rock_mushroom.json`):

| Nhóm | Chỉ số | Giá trị |
|---|---|---|
| **Nội tại** (không cần nhãn) | Silhouette ↑ / Dunn ↑ / Davies–Bouldin ↓ / Calinski–Harabasz ↑ | 0.389 / 0.141 / 0.914 / 43.5 |
| **Ngoại tại** (so nhãn) | Purity / Homogeneity / Completeness / V-measure | 0.993 / 0.984 / 0.290 / 0.448 |
| | ARI / NMI / AMI / Fowlkes–Mallows | 0.268 / 0.448 / 0.440 / 0.518 |
| **An toàn** | Accuracy (tập kiểm tra) / Recall lớp độc | 0.994 / 0.986 |

> **Homogeneity cao (0.98) + Completeness thấp (0.29)** ⇒ mỗi cụm gần như thuần một lớp nhưng một
> lớp vỡ thành nhiều cụm-loài → đây là lý do ARI/NMI khiêm tốn mà KHÔNG phản ánh chất lượng kém.
> Với bài toán an toàn nấm, điều quyết định là Purity và Recall lớp độc, đều ≈ 0.99.

## Cách hoạt động của giao diện

ROCK là thuật toán *gom cụm* (không giám sát). Để "dự đoán" cho một cây nấm mới, ta dùng cách
**gán nhãn ngoài mẫu** của bài báo: gán điểm mới vào cụm tối đa hóa `Ni / (ni+1)^f(θ)` (Ni = số
láng giềng trong cụm). Mỗi cụm được ánh xạ sang lớp đa số → trả về "ăn được / độc" kèm độ thuần
khiết và số nấm tương tự tìm được. *(Demo học thuật — không dùng để quyết định ăn nấm thật.)*

## Rebuild báo cáo

Báo cáo Word được sinh từ `build_report.js` (9 chương: lý thuyết, ví dụ, cài đặt, EDA, gom cụm & dự đoán, khảo sát θ & đánh giá, ưu nhược điểm, kết luận). Chương 7 tự đọc số liệu từ `results/theta_survey.csv` và `models/rock_mushroom.json` — chạy lại survey/train rồi rebuild là báo cáo tự cập nhật.

```bash
npm install -g docx                              # nếu chưa có
NODE_PATH="$(npm root -g)" node build_report.js  # tạo BaoCao_ROCK.docx

# Nếu BaoCao_ROCK.docx đang mở trong Word, ghi ra file khác:
OUT=BaoCao_ROCK_new.docx NODE_PATH="$(npm root -g)" node build_report.js
```
