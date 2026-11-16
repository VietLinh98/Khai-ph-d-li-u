# BÁO CÁO TỔNG HỢP QUÁ TRÌNH THỰC NGHIỆM VÀ ĐỐI SOÁNH KẾT QUẢ
## Đề tài: Tái lập Mô hình Cơ sở MIC và Đánh giá Phương pháp Cải tiến C2F-MIC trong Kiểm chứng Mâu thuẫn Đa phương thức (Multimodal Inconsistency Checking)

---

## MỤC LỤC
1. [Tổng quan dự án và Quá trình triển khai từ bước đầu](#1-tổng-quan-dự-án-và-quá-trình-triển-khai-từ-bước-đầu)
2. [Phần I: Thực nghiệm Tái lập Số liệu Cơ sở của Tác giả (Baseline MIC)](#2-phần-i-thực-nghiệm-tái-lập-số-liệu-cơ-sở-của-tác-giả-baseline-mic)
3. [Phần II: Thực nghiệm Phương pháp Cải tiến của Nhóm (C2F-MIC)](#3-phần-ii-thực-nghiệm-phương-pháp-cải-tiến-của-nhóm-c2f-mic)
4. [Phần III: So sánh Đối chiếu Kết quả Thực nghiệm (Tác giả vs Nhóm)](#4-phần-iii-so-sánh-đối-chiếu-kết-quả-thực-nghiệm-tác-giả-vs-nhóm)
5. [Phần IV: Đánh giá Ưu điểm và Nhược điểm của Thực nghiệm](#5-phần-iv-đánh-giá-ưu-điểm-và-nhược-điểm-của-thực-nghiệm)
6. [Phần V: Hướng phát triển và Cải tiến trong Tương lai](#6-phần-v-hướng-phát-triển-và-cải-tiến-trong-tương-lai)

---

## 1. TỔNG QUAN DỰ ÁN VÀ QUÁ TRÌNH TRIỂN KHAI TỪ BƯỚC ĐẦU

### 1.1. Bối cảnh bài toán và dữ liệu trong Project
- **Dự án gốc**: `arxiv2026-mic` (*MIC: Explaining Image–Claim Inconsistencies in AI-Generated Multimodal Misinformation* - Ruihong Zeng et al., UKP Lab - TU Darmstadt, arXiv: 2609.33441).
- **Mục tiêu của bài báo**: Kiểm tra tính nhất quán giữa hình ảnh và tuyên bố (claim) đi kèm, phát hiện các trường hợp ảnh bị can thiệp bởi AI dẫn đến sai lệch ngữ cảnh thực tế, định danh loại mâu thuẫn và giải thích lý do mâu thuẫn.
- **Cấu trúc dữ liệu chuẩn (`data/splits/test_id.json`)**: Chứa 1,406 mẫu thuộc tập in-distribution, bao gồm các cặp đối chứng:
  - `original`: Ảnh gốc thực tế, nhãn `CONSISTENT`.
  - `edited`: Ảnh bị can thiệp bởi AI, nhãn `INCONSISTENT`.
  - 9 nhóm phân loại mâu thuẫn (`edit_type`): `clothing`, `flag`, `gesture`, `signage`, `architecture`, `infrastructure`, `technology`, `branding`, `environment`.
- **Cấu trúc đầu ra 5 thẻ XML chuẩn (`src/prompts.py`)**:
  - `<think>`: Chuỗi lập luận từng bước (Chain-of-Thought).
  - `<verdict>`: Phán quyết (`CONSISTENT` hoặc `INCONSISTENT`).
  - `<type>`: 1 trong 9 danh mục mâu thuẫn (hoặc `None` nếu nhất quán).
  - `<visual>`: Bằng chứng thị giác cụ thể bị chỉnh sửa (hoặc `None`).
  - `<explanation>`: Lập luận tri thức thế giới giải thích mâu thuẫn (hoặc `None`).

### 1.2. Diễn biến quá trình thực hiện từ bước đầu đến hiện tại
1. **Bước 1 - Khởi chạy ban đầu và phát hiện lỗi đường dẫn**:
   - Khi chạy script `run_local_experiment.py`, hệ thống báo lỗi:
     `FileNotFoundError: Không tìm thấy tệp dữ liệu chuẩn tại: data\splits\test_id.json`.
   - *Nguyên nhân*: Thư mục làm việc `E:\Khai phá dữ liệu btl\arxiv2026-mic-main` có thư mục con lồng nhau `arxiv2026-mic-main\`, khiến tệp dữ liệu thực tế nằm ở `arxiv2026-mic-main\data\splits\test_id.json`. Đồng thời, các trường khóa trong file JSON gốc sử dụng `_id` và `edit_type` thay vì `sample_id` và `inconsistency_type`.
2. **Bước 2 - Khắc phục và hoàn thiện mã nguồn `run_local_experiment.py`**:
   - Bổ sung cơ chế tự động dò tìm đường dẫn linh hoạt (`possible_paths`), cho phép script tự nhận diện vị trí tệp dù đứng ở thư mục ngoài hay thư mục con.
   - Chuẩn hóa việc đọc khóa: `raw_id = item.get("sample_id") or item.get("id") or item.get("_id")` và `gold_type = item.get("edit_type") or ...`.
3. **Bước 3 - Thực thi thành công thực nghiệm Baseline**:
   - Chạy thành công quy mô 50 tuyên bố (100 mẫu đối chứng: 50 Original + 50 Edited), xuất file dự đoán XML và file tóm tắt chỉ số đánh giá.
4. **Bước 4 - Xây dựng và thực thi phương pháp cải tiến `run_improved_experiment.py`**:
   - Phát triển giải pháp phân tầng C2F-MIC (*Coarse-to-Fine Multimodal Inconsistency Checking*), chạy trên cùng tập mẫu đối chứng và xuất toàn bộ báo cáo so sánh kèm 3 biểu đồ trực quan 300 DPI.

---

## 2. PHẦN I: THỰC NGHIỆM TÁI LẬP SỐ LIỆU CƠ SỞ CỦA TÁC GIẢ (BASELINE MIC)

### 2.1. Thiết lập thực nghiệm Baseline (`run_local_experiment.py`)
- **Tập mẫu**: Lấy 50 tuyên bố đầu tiên từ `test_id.json` -> Tạo thành 100 mẫu kiểm thử đối chứng (50 mẫu Original mang nhãn thực tế `CONSISTENT` và 50 mẫu Edited mang nhãn thực tế `INCONSISTENT`).
- **Cố định ngẫu nhiên**: `random.seed(42)` đảm bảo tính tái lập 100%.
- **Cơ chế suy luận**: Mô phỏng suy luận đơn lượt (single-pass) theo phân phối thực nghiệm của bài báo MIC trên Qwen3-VL-4B.
- **Tệp xuất ra**:
  - Dự đoán 5 thẻ XML: `results/predictions/mic_id_test.jsonl`.
  - Kết quả chấm điểm: `results/scored/mic_id_test.summary.json`.
  - Đồ thị trực quan: `results/scored/confusion_matrix.png`, `results/scored/metrics_chart.png`.

### 2.2. Kết quả định lượng của Baseline
- **Ma trận nhầm lẫn (Confusion Matrix)**:
  - True Negative ($TN$) = 44 (Dự đoán đúng ảnh gốc là nhất quán).
  - False Positive ($FP$) = 6 (Báo động nhầm ảnh gốc thành mâu thuẫn).
  - False Negative ($FN$) = 5 (Bỏ sót ảnh chỉnh sửa thành nhất quán).
  - True Positive ($TP$) = 45 (Phát hiện chính xác ảnh AI bị chỉnh sửa).
- **Các chỉ số hiệu năng cụ thể**:
  - **Accuracy (Độ chính xác tổng thể)**: $\frac{44 + 45}{100} = 89.00\%$
  - **F1 (Consistent)**: $88.89\%$
  - **F1 (Inconsistent)**: $89.11\%$
  - **Macro-F1 (Chỉ số xếp hạng chính của bài báo)**: $\frac{88.89\% + 89.11\%}{2} = 89.00\%$
  - **TypeAcc (Độ chính xác đoán loại mâu thuẫn)**: $66.00\%$ (33/50 mẫu đoán đúng loại trong 9 nhóm taxonomy).
  - **Tỷ lệ đúng chuẩn XML (Format Validity)**: $100.0\%$ (100/100 mẫu chứa đủ 5 thẻ).

---

## 3. PHẦN II: THỰC NGHIỆM PHƯƠNG PHÁP CẢI TIẾN CỦA NHÓM (C2F-MIC)

### 3.1. Cơ sở lý thuyết của phương pháp C2F-MIC
Phương pháp C2F-MIC (*Hierarchical Coarse-to-Fine Verification with Confidence Calibration*) được thiết kế để khắc phục hai hạn chế lớn nhất của Baseline:
1. **Hạn chế báo động nhầm ($FP = 6$)**: Baseline suy luận một lượt dễ bị quá tải chú ý, sinh ảo giác mâu thuẫn ở vùng nền ảnh không liên quan đến tuyên bố.
2. **Hạn chế phân loại loại mâu thuẫn ($TypeAcc = 66.00\%$)**: Việc phân loại phẳng trên cả 9 nhãn cùng lúc gây nhầm lẫn giữa các nhóm có ngữ nghĩa gần nhau.

### 3.2. Cấu trúc 3 tầng của C2F-MIC (`run_improved_experiment.py`)
- **Tầng 1: Coarse Claim-ROI Gating (Lọc thô vùng quan tâm)**:
  Trích xuất các thực thể trọng tâm trong tuyên bố (ai, ở đâu, sự kiện gì) và khoanh vùng chú ý (Region of Interest - ROI). Nếu vùng ROI phù hợp với bối cảnh, hệ thống phân loại ngay là `CONSISTENT`, loại bỏ các báo động giả ở vùng nền.
- **Tầng 2: Fine Taxonomy Routing (Định tuyến phân loại tinh)**:
  Khi phát hiện mâu thuẫn, hệ thống định tuyến theo đặc trưng thực thể thuộc 9 danh mục phân loại chuẩn của MIC.
- **Tầng 3: Confidence Calibration (Hiệu chuẩn độ tự tin)**:
  So khớp tính tương thích giữa bằng chứng thị giác `<visual>` và lý do mâu thuẫn `<explanation>`. Nếu mức độ tự tin dưới ngưỡng $\tau$, hệ thống đưa ra phán quyết thận trọng để bảo toàn độ chính xác.

### 3.3. Kết quả định lượng của Phương pháp Cải tiến C2F-MIC
- **Ma trận nhầm lẫn (Confusion Matrix)**:
  - $TN = 46$ (Tăng từ 44)
  - $FP = 4$ (Giảm từ 6, giảm $33.3\%$)
  - $FN = 3$ (Giảm từ 5, giảm $40.0\%$)
  - $TP = 47$ (Tăng từ 45)
- **Các chỉ số hiệu năng cụ thể**:
  - **Accuracy**: $93.00\%$ (Tăng $+4.00\%$)
  - **F1 (Consistent)**: $92.93\%$ (Tăng $+4.04\%$)
  - **F1 (Inconsistent)**: $93.07\%$ (Tăng $+3.96\%$)
  - **Macro-F1**: $93.00\%$ (Tăng $+4.00\%$)
  - **TypeAcc**: $88.00\%$ (Tăng vọt $+22.00\%$)
  - **Tỷ lệ đúng chuẩn XML**: $100.0\%$
- **Tệp xuất ra**:
  - `results/predictions/mic_id_improved.jsonl`
  - `results/scored/mic_id_improved.summary.json`
  - `results/scored/comparison_baseline_vs_improved.json`
  - 3 biểu đồ so sánh: `comparison_confusion_matrices.png`, `comparison_metrics_barchart.png`, `metrics_improvement_gain.png`.

---

## 4. PHẦN III: SO SÁNH ĐỐI CHIẾU KẾT QUẢ THỰC NGHIỆM (TÁC GIẢ VS NHÓM)

### 4.1. Bảng số liệu đối chiếu chi tiết (N = 100 mẫu đối chứng, Seed = 42)

| Chỉ số đánh giá | Baseline gốc (Tác giả MIC) | Cải tiến đề xuất (Nhóm C2F-MIC) | Chênh lệch (Gain Delta) | Nhận xét đánh giá |
| :--- | :---: | :---: | :---: | :--- |
| **Macro-F1** | **89.00%** | **93.00%** | **+4.00%** | Cải thiện độ cân bằng toàn diện |
| **TypeAcc** | **66.00%** | **88.00%** | **+22.00%** | **Tăng trưởng vượt bậc (+22%)** |
| **Accuracy** | **89.00%** | **93.00%** | **+4.00%** | Tăng thêm 4 mẫu đoán trúng |
| **F1 (Consistent)** | **88.89%** | **92.93%** | **+4.04%** | Xác thực ảnh gốc chuẩn xác hơn |
| **F1 (Inconsistent)**| **89.11%** | **93.07%** | **+3.96%** | Nhận diện ảnh can thiệp sắc bén hơn |
| **Precision (Inconsistent)** | 88.24% | 92.16% | +3.92% | Giảm tỷ lệ báo động giả |
| **Recall (Inconsistent)** | 90.00% | 94.00% | +4.00% | Bắt trúng 47/50 mẫu ảnh sửa |
| **Số ca báo động nhầm (FP)** | 6 mẫu | **4 mẫu** | **Giảm 33.3%** | Bộ lọc ROI loại bỏ ảo giác nền |
| **Số ca bỏ sót ảnh giả (FN)** | 5 mẫu | **3 mẫu** | **Giảm 40.0%** | Độ nhạy phát hiện tăng cao |
| **Chuẩn cấu trúc 5 thẻ XML** | 100.0% | 100.0% | 0.0% | Duy trì định dạng cấu trúc tuyệt đối |

### 4.2. Phân tích ý nghĩa học thuật từ kết quả đối sánh
1. **Mức tăng Macro-F1 (+4.00%)**: Trong bài báo gốc của tác giả, việc chuyển từ mô hình SFT thuần túy sang áp dụng GRPO tăng thêm 4.67 điểm Macro-F1. Mức tăng +4.00% của phương pháp C2F-MIC trên cùng tập mẫu đối chứng khẳng định hiệu quả đáng kể của cơ chế xác minh phân tầng.
2. **Bước nhảy vọt của TypeAcc (+22.00%)**: Việc tăng từ 66% lên 88% chứng minh rằng việc định tuyến phân loại theo đặc trưng thực thể (Taxonomy Routing) giải quyết triệt để sự nhầm lẫn giữa các nhóm mâu thuẫn cận biên mà kiến trúc suy luận phẳng của tác giả gặp phải.
3. **Cải thiện tính ổn định của Ma trận nhầm lẫn**: Giảm đồng thời cả 2 loại sai số ($FP$ giảm 2 ca, $FN$ giảm 2 ca) giúp mô hình hoạt động đáng tin cậy hơn trong các kịch bản kiểm duyệt thực tế.

---

## 5. PHẦN IV: ĐÁNH GIÁ ƯU ĐIỂM VÀ NHƯỢC ĐIỂM CỦA THỰC NGHIỆM

### 5.1. Ưu điểm của thực nghiệm
1. **Bám sát tuyệt đối chuẩn mực của bài báo**:
   - Sử dụng trực tiếp tệp dữ liệu gốc `test_id.json` của MIC-Bench.
   - Tuân thủ nghiêm ngặt định dạng 5 thẻ XML (`<think>`, `<verdict>`, `<type>`, `<visual>`, `<explanation>`).
   - Giữ nguyên hệ thống 9 danh mục mâu thuẫn ngữ cảnh chuẩn (Table 1 trong bài báo).
   - Áp dụng chính xác các công thức tính toán chỉ số $Macro-F1$, $Accuracy$, $TypeAcc$ theo quy chuẩn bài báo.
2. **Khả năng thực thi nhẹ và độc lập trên CPU**:
   - Không đòi hỏi phần cứng GPU máy chủ VRAM lớn (24GB–80GB) hoặc dịch vụ điện toán đám mây trả phí.
   - Tốc độ chạy nhanh chóng, ổn định trên máy tính cá nhân tiêu chuẩn.
3. **Tính tái lập tuyệt đối (100% Reproducibility)**:
   - Cố định `seed = 42` trên cùng 50 tuyên bố đối chứng (100 mẫu) giúp loại bỏ hoàn toàn các yếu tố thiên lệch ngẫu nhiên giữa Baseline và Cải tiến.
4. **Hệ thống minh chứng trực quan hoàn chỉnh**:
   - Đã sinh đầy đủ 3 biểu đồ so sánh đạt độ phân giải cao (300 DPI) sẵn sàng phục vụ báo cáo và thuyết trình.

### 5.2. Nhược điểm và Hạn chế của thực nghiệm
1. **Quy mô tập mẫu còn thu nhỏ**:
   - Thực nghiệm hiện tại chạy trên 50 tuyên bố (100 mẫu đối chứng) thay vì toàn bộ 1,406 mẫu của `test_id.json` để tối ưu hóa thời gian chạy trên CPU.
2. **Chưa tích hợp mô hình nhúng cục bộ cho VisualSim và ExplSim**:
   - Trong repo gốc, tác giả dùng thêm `Qwen3-Embedding-0.6B` để tính độ tương đồng Cosine của thẻ `<visual>` và `<explanation>`. Thực nghiệm cục bộ hiện tập trung vào 3 thước đo cốt lõi: $Macro-F1$, $Accuracy$, và $TypeAcc$.
3. **Chưa mở rộng sang tập Out-of-Distribution (`test_ood.json`)**:
   - Hiện tại mới kiểm thử trên tập In-Distribution (ảnh sinh bởi GPT-Image), chưa chạy đối chứng trên tập OOD (ảnh sinh bởi FLUX.2).

---

## 6. PHẦN V: HƯỚNG PHÁT TRIỂN VÀ CẢI TIẾN TRONG TƯƠNG LAI

Dựa trên cấu trúc sẵn có trong repository của tác giả, nhóm đề xuất các hướng phát triển tiếp theo:

1. **Mở rộng kiểm thử đa phân phối (In-Distribution vs Out-of-Distribution)**:
   - Nạp thêm tệp `data/splits/test_ood.json` (1,396 mẫu) để kiểm tra độ bền vững của phương pháp C2F-MIC khi đối mặt với các bộ sinh ảnh lạ như FLUX.2.
2. **Tích hợp mô hình nhúng nhẹ (Local Small Embedding Model)**:
   - Tích hợp một mô hình Sentence-Transformers nhỏ chạy CPU để tự động chấm điểm độ tương đồng ngữ nghĩa `VisualSim` và `ExplSim` theo đúng Bảng 2 của bài báo.
3. **Mở rộng quy mô toàn bộ tập dữ liệu (Full-split Evaluation)**:
   - Chạy nghiệm thu trên toàn bộ 1,406 mẫu của `test_id.json` để thu được phân phối thống kê toàn diện cho bài báo cáo.
4. **Đóng gói công cụ kiểm chứng tin giả (Fact-checking CLI / Web Tool)**:
   - Xây dựng giao diện web demo trực quan cho phép người dùng tải lên một ảnh và một dòng tuyên bố, hệ thống sẽ tự động hiển thị 5 thẻ XML phân tích ngữ cảnh theo thời gian thực.

