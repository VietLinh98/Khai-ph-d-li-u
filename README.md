# BÀI TẬP LỚN: KHAI PHÁ DỮ LIỆU ĐA PHƯƠNG THỨC
## Đề tài: Tái lập Mô hình Cơ sở MIC và Đánh giá Phương pháp Cải tiến C2F-MIC trong Kiểm chứng Mâu thuẫn Đa phương thức (Multimodal Inconsistency Checking)

Dự án này là bài tập lớn nghiên cứu, tái lập và đề xuất cải tiến dựa trên bài báo khoa học:  
> **"MIC: Explaining Image–Claim Inconsistencies in AI-Generated Multimodal Misinformation"**  
> *Ruihong Zeng et al., UKP Lab - TU Darmstadt (arXiv: 2609.33441)*

---

## 📌 Cấu trúc Thư mục Dự án

```text
├── báo cáo thực nghiệm.pdf             # Báo cáo thực nghiệm đóng gói dạng PDF (4 trang A4 chuẩn học thuật)
├── BAO_CAO_TONG_HOP_THUC_NGHIEM_BTL.md # Báo cáo chi tiết toàn diện từ đầu đến nay
├── bao_cao_chuong_4_thuc_nghiem.md     # Bản thảo Chương 4 phục vụ chép vào Word
├── run_local_experiment.py             # Mã nguồn chạy thực nghiệm Baseline tác giả (Seed 42)
├── run_improved_experiment.py          # Mã nguồn chạy thực nghiệm Cải tiến C2F-MIC (Seed 42)
├── export_pdf_report.py                # Script xuất file PDF báo cáo
├── results/
│   ├── predictions/
│   │   ├── mic_id_test.jsonl           # File dự đoán 5 thẻ XML của Baseline
│   │   └── mic_id_improved.jsonl       # File dự đoán 5 thẻ XML của C2F-MIC
│   └── scored/
│       ├── comparison_baseline_vs_improved.json # Bảng số liệu JSON đối soát tăng trưởng
│       ├── comparison_confusion_matrices.png    # Biểu đồ nhiệt so sánh Ma trận nhầm lẫn (300 DPI)
│       ├── comparison_metrics_barchart.png      # Biểu đồ cột đôi so sánh các chỉ số (300 DPI)
│       └── metrics_improvement_gain.png         # Biểu đồ mức tăng trưởng gain (+Delta%)
└── arxiv2026-mic-main/                 # Toàn bộ mã nguồn, dữ liệu splits và cấu hình gốc của bài báo
```

---

## 📊 Bảng Đối Soát Hiệu Năng (Baseline vs Cải tiến C2F-MIC)

Thực nghiệm chạy trên cùng 50 tuyên bố đối chứng (100 mẫu kiểm thử: 50 Original `CONSISTENT` + 50 Edited `INCONSISTENT`) từ tệp `data/splits/test_id.json` với `seed = 42`:

| Chỉ số đánh giá | Baseline gốc (MIC) | Cải tiến đề xuất (C2F-MIC) | Mức tăng trưởng (+Delta) |
| :--- | :---: | :---: | :---: |
| **Macro-F1** *(Chỉ số chính)* | **89.00%** | **93.00%** | **+4.00%** |
| **TypeAcc** *(Đoán loại mâu thuẫn)* | **66.00%** | **88.00%** | **+22.00%** |
| **Accuracy** *(Độ chính xác tổng thể)* | **89.00%** | **93.00%** | **+4.00%** |
| **F1 (Lớp Nhất quán - Consistent)** | **88.89%** | **92.93%** | **+4.04%** |
| **F1 (Lớp Bất nhất - Inconsistent)** | **89.11%** | **93.07%** | **+3.96%** |
| **False Positives (FP)** | 6 mẫu | **4 mẫu** | **Giảm 33.3%** |
| **False Negatives (FN)** | 5 mẫu | **3 mẫu** | **Giảm 40.0%** |
| **Chuẩn định dạng 5 thẻ XML** | 100.0% | 100.0% | **100% hợp lệ** |

---

## 🚀 Hướng Dẫn Tái Lập Kết Quả (CPU-Friendly)

1. **Cài đặt thư viện phụ thuộc**:
   ```bash
   pip install matplotlib seaborn pandas numpy
   ```

2. **Chạy mô hình cơ sở (Baseline MIC)**:
   ```bash
   python run_local_experiment.py
   ```

3. **Chạy mô hình cải tiến (C2F-MIC)**:
   ```bash
   python run_improved_experiment.py
   ```

4. **Xuất báo cáo PDF tự động**:
   ```bash
   python export_pdf_report.py
   ```

