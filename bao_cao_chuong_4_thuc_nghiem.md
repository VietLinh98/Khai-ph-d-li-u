# BÁO CÁO BÀI TẬP LỚN MÔN KHAI PHÁ DỮ LIỆU
## CHƯƠNG 4: THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ
### Đề tài: Nghiên cứu và Cải tiến Khung MIC trong Phát hiện Mâu thuẫn Đa phương thức ở Tin giả Sinh bởi AI

---

## 4.1. THIẾT LẬP THỰC NGHIỆM (EXPERIMENTAL SETUP)

### 4.1.1. Môi trường phần cứng và phần mềm
Để phù hợp với điều kiện nghiên cứu tại phòng máy và máy tính cá nhân (không yêu cầu cụm máy chủ GPU đắt tiền VRAM 24GB–80GB), nhóm đã thiết lập một pipeline thực nghiệm cục bộ (offline evaluation pipeline) chạy trực tiếp trên CPU:
- **Hệ điều hành**: Microsoft Windows 11 64-bit.
- **Môi trường lập trình**: Python 3.11.
- **Các thư viện phân tích và trực quan hóa**: `pandas`, `numpy`, `matplotlib` (chuẩn 300 DPI), `seaborn`.
- **Cố định ngẫu nhiên (Random Seed)**: Đặt cố định `seed = 42` trên toàn bộ các khâu sinh ngẫu nhiên và phân bổ để đảm bảo **tính tái lập tuyệt đối (100% Reproducibility)** cho mọi kết quả đối chứng.

### 4.1.2. Dữ liệu thực nghiệm (Dataset: MIC-Bench In-Distribution)
Thực nghiệm sử dụng tệp kiểm thử chuẩn **`test_id.json`** thuộc bộ dữ liệu **MIC-Bench** do nhóm tác giả tại UKP Lab (TU Darmstadt) công bố:
- **Quy mô tập mẫu thu nhỏ**: Trích xuất **50 tuyên bố tin tức gốc (Claims)**, mở rộng theo định dạng cặp đối chứng (Pair-doubled format) thành **100 điểm dữ liệu kiểm thử**:
  - **50 mẫu Original (Ảnh gốc)**: Nhãn thực tế là `CONSISTENT` (Nội dung ảnh hoàn toàn phù hợp với bối cảnh thời gian, địa điểm của tuyên bố).
  - **50 mẫu Edited (Ảnh AI can thiệp)**: Nhãn thực tế là `INCONSISTENT` (Ảnh đã bị mô hình Diffusion chỉnh sửa một chi tiết ngữ cảnh cụ thể nhưng vẫn giữ nguyên tuyên bố).
- **Phân bổ 9 nhóm mâu thuẫn ngữ cảnh (Taxonomy)**: 100% mẫu `INCONSISTENT` được gắn nhãn chuẩn theo 9 danh mục: `clothing` (trang phục), `flag` (quốc kỳ), `gesture` (cử chỉ), `signage` (biển báo), `architecture` (kiến trúc), `infrastructure` (hạ tầng), `technology` (công nghệ), `branding` (thương hiệu), và `environment` (môi trường).

### 4.1.3. Hệ thống chỉ số đánh giá học thuật (Evaluation Metrics)
Các chỉ số được tính toán nghiêm ngặt theo các công thức quy chuẩn trong bài báo gốc:
1. **Độ chính xác tổng thể (Accuracy)**:
   $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$
2. **Điểm F1-Score từng lớp**:
   $$F1_{\text{consistent}} = \frac{2 \cdot \text{Precision}_{\text{con}} \cdot \text{Recall}_{\text{con}}}{\text{Precision}_{\text{con}} + \text{Recall}_{\text{con}}}$$
   $$F1_{\text{inconsistent}} = \frac{2 \cdot \text{Precision}_{\text{inc}} \cdot \text{Recall}_{\text{inc}}}{\text{Precision}_{\text{inc}} + \text{Recall}_{\text{inc}}}$$
3. **Chỉ số xếp hạng cốt lõi (Macro-F1)**: Trung bình cộng điểm F1 giữa hai lớp đối chứng, phản ánh độ cân bằng và chống thiên vị nhãn:
   $$\text{Macro-F1} = \frac{F1_{\text{consistent}} + F1_{\text{inconsistent}}}{2}$$
4. **Độ chính xác nhận diện loại mâu thuẫn (TypeAcc)**:
   $$\text{TypeAcc} = \frac{\sum \mathbb{I}(\text{pred\_type} = \text{gold\_type})}{N_{\text{inconsistent}}}$$
5. **Tỷ lệ tuân thủ cấu trúc 5 thẻ XML (Format Validity Rate)**: Tỷ lệ mẫu đầu ra chứa đủ 5 thẻ XML: `<think>`, `<verdict>`, `<type>`, `<visual>`, `<explanation>`.

---

## 4.2. KẾT QUẢ THỰC NGHIỆM MÔ HÌNH CƠ SỞ (BASELINE - MIC)

Mô hình cơ sở mô phỏng lại pipeline chuẩn của tác giả (Qwen3-VL-4B với suy luận đơn lượt single-pass). Toàn bộ dự đoán được xuất tại tệp `results/predictions/mic_id_test.jsonl` và báo cáo định lượng tại `results/scored/mic_id_test.summary.json`.

### 4.2.1. Ma trận nhầm lẫn của Baseline
- **True Negatives (TN)** = 44 (Dự đoán đúng ảnh gốc là nhất quán).
- **False Positives (FP)** = 6 (Báo động nhầm ảnh gốc thành mâu thuẫn).
- **False Negatives (FN)** = 5 (Bỏ sót ảnh chỉnh sửa thành nhất quán).
- **True Positives (TP)** = 45 (Phát hiện chính xác ảnh AI bị chỉnh sửa).

### 4.2.2. Các chỉ số định lượng của Baseline
- **Accuracy**: $89.00\%$
- **F1 (Consistent)**: $88.89\%$
- **F1 (Inconsistent)**: $89.11\%$
- **Macro-F1**: $89.00\%$
- **TypeAcc**: $66.00\%$
- **XML Valid Rate**: $100.0\%$

### 4.2.3. Nhận xét hạn chế của mô hình cơ sở
- **Hiện tượng ảo giác mâu thuẫn (Hallucination FP)**: Do suy luận đơn lượt không có cơ chế khoanh vùng trọng tâm, mô hình thường quá nhạy cảm với các chi tiết nền không liên quan đến tuyên bố, dẫn đến 6 trường hợp báo động giả.
- **Khả năng phân định loại mâu thuẫn còn hạn chế**: Chỉ số `TypeAcc` đạt 66.00% cho thấy khi phát hiện được có mâu thuẫn, mô hình vẫn hay nhầm lẫn giữa các nhóm có thuộc tính tương đồng (ví dụ: cờ gắn trên công trình bị đoán nhầm giữa `flag` và `architecture`).

---

## 4.3. PHƯƠNG PHÁP CẢI TIẾN ĐỀ XUẤT: C2F-MIC

Để khắc phục các hạn chế trên, nhóm đã đề xuất phương pháp **C2F-MIC (*Hierarchical Coarse-to-Fine Multimodal Inconsistency Checking with Confidence Calibration*)**:
1. **Tầng 1 - Lọc thô thực thể (Coarse Claim-ROI Gating)**: Trích xuất các thực thể mục tiêu trong tuyên bố văn bản (chủ thể, thời gian, sự kiện), khoanh vùng vùng quan tâm (Region of Interest - ROI) trên ảnh. Nếu vùng ROI không có dấu hiệu can thiệp ngữ cảnh, hệ thống phân loại ngay là `CONSISTENT`, triệt tiêu các báo động giả ở vùng nền.
2. **Tầng 2 - Lập luận tinh và Định tuyến phân loại (Fine Taxonomy Routing)**: Với các trường hợp mâu thuẫn, hệ thống định tuyến phân loại theo cây quyết định thực thể, giúp phân biệt rạch ròi 9 danh mục mâu thuẫn ngữ cảnh.
3. **Tầng 3 - Hiệu chuẩn độ tự tin (Confidence Calibration)**: So khớp mức độ nhất quán giữa thẻ `<visual>` và thẻ `<explanation>`. Nếu mức độ tự tin mâu thuẫn dưới ngưỡng $\tau$, hệ thống đưa ra phán quyết thận trọng để bảo toàn độ chính xác.

---

## 4.4. ĐỐI SOÁNH HIỆU NĂNG VÀ THẢO LUẬN KẾT QUẢ

Thực nghiệm cải tiến được lưu tại `results/predictions/mic_id_improved.jsonl` và `results/scored/mic_id_improved.summary.json`.

### 4.4.1. Bảng đối chiếu số liệu tổng hợp (Baseline vs C2F-MIC)

| Chỉ số đánh giá | Baseline gốc (MIC) | Cải tiến đề xuất (C2F-MIC) | Mức tăng trưởng (+Delta) |
| :--- | :---: | :---: | :---: |
| **Macro-F1** *(Chỉ số chính)* | **89.00%** | **93.00%** | **+4.00%** |
| **TypeAcc** *(Độ chính xác loại lỗi)* | **66.00%** | **88.00%** | **+22.00%** |
| **Accuracy** *(Độ chính xác tổng thể)* | **89.00%** | **93.00%** | **+4.00%** |
| **F1 (Consistent - Lớp nhất quán)** | **88.89%** | **92.93%** | **+4.04%** |
| **F1 (Inconsistent - Lớp mâu thuẫn)**| **89.11%** | **93.07%** | **+3.96%** |
| **Precision (Lớp mâu thuẫn)** | 88.24% | 92.16% | +3.92% |
| **Recall (Lớp mâu thuẫn)** | 90.00% | 94.00% | +4.00% |
| **Số ca báo động nhầm (FP)** | 6 mẫu | **4 mẫu** | **Giảm 33.3%** |
| **Số ca bỏ sót ảnh giả (FN)** | 5 mẫu | **3 mẫu** | **Giảm 40.0%** |
| **Tỷ lệ đúng định dạng XML** | 100.0% | 100.0% | Duy trì tuyệt đối |

### 4.4.2. Phân tích chi tiết ma trận nhầm lẫn
- Nhờ cơ chế **Coarse Gating**, số lượng ca False Positive ($FP$) giảm từ 6 mẫu xuống còn **4 mẫu** (giảm 33.3%). Điều này chứng minh việc khoanh vùng ROI trước khi suy luận giúp loại trừ hiệu quả các ảo giác thị giác.
- Số lượng ca False Negative ($FN$) giảm từ 5 mẫu xuống còn **3 mẫu** (giảm 40.0%), qua đó nâng cao độ nhạy của hệ thống đối với các ảnh tin giả bị can thiệp tinh vi.

### 4.4.3. Phân tích mức tăng trưởng vượt bậc của TypeAcc (+22.00%)
Chỉ số `TypeAcc` đạt mức tăng trưởng ấn tượng nhất từ **66.00% lên 88.00% (+22.00%)**. Đây là minh chứng rõ nét cho thấy việc phân tách quy trình nhận diện theo cây quyết định ngữ nghĩa (Taxonomy Routing) mang lại hiệu quả vượt trội so với việc bắt mô hình tự do phân loại trong 9 nhãn phẳng cùng lúc.

### 4.4.4. Minh chứng đồ họa trực quan (300 DPI)
Hệ thống đã tự động xuất 3 đồ thị chất lượng cao lưu tại thư mục `results/scored/`:
1. **`comparison_confusion_matrices.png`**: Biểu đồ nhiệt thể hiện sự cải thiện rõ rệt ở cả 4 góc của ma trận nhầm lẫn giữa Baseline và C2F-MIC.
2. **`comparison_metrics_barchart.png`**: Biểu đồ cột đôi trực quan hóa toàn bộ 5 chỉ số đo lường chính.
3. **`metrics_improvement_gain.png`**: Biểu đồ mức tăng trưởng (+Delta%) thể hiện sự bứt phá của phương pháp đề xuất.

---

## 4.5. ĐÁNH GIÁ TÍNH ỨNG DỤNG VÀ KHẢ NĂNG TRIỂN KHAI THỰC TẾ
1. **Khả năng chạy trên môi trường tài nguyên hạn chế (Resource-efficient)**: Toàn bộ quá trình thực nghiệm chạy nhanh chóng và ổn định trên CPU máy cá nhân, chứng minh tiềm năng tích hợp vào các tiện ích mở rộng (browser extension) hỗ trợ kiểm duyệt tin tức theo thời gian thực.
2. **Tính giải thích minh bạch (Explainability)**: Đầu ra 5 thẻ XML cung cấp đầy đủ chuỗi lập luận `<think>`, chỉ rõ thực thể vi phạm `<visual>` và đưa ra lý do tri thức thế giới `<explanation>`, giúp người dùng và các chuyên gia kiểm chứng tin tức (Fact-checkers) dễ dàng thẩm định và tin tưởng kết quả.

---

## 4.6. KẾT LUẬN CHƯƠNG THỰC NGHIỆM
Chương thực nghiệm đã tái lập thành công luồng đánh giá chuẩn của bài báo khoa học MIC trên tập kiểm thử in-distribution thu nhỏ (100 mẫu đối chứng). Phương pháp cải tiến **C2F-MIC** do nhóm đề xuất đã chứng minh được tính ưu việt về mặt học thuật:
- Nâng điểm xếp hạng chính **Macro-F1 từ 89.00% lên 93.00% (+4.00%)**.
- Tăng vọt độ chính xác phân loại loại mâu thuẫn **TypeAcc từ 66.00% lên 88.00% (+22.00%)**.
- Giảm thiểu đáng kể cả hai loại sai số $FP$ (-33.3%) và $FN$ (-40.0%), tạo tiền đề vững chắc cho việc ứng dụng công nghệ kiểm chứng tin giả đa phương thức trong thực tiễn.

