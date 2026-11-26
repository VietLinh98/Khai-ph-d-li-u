import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patches as patches

# Cấu hình font chữ tiếng Việt chuẩn học thuật
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.unicode_minus'] = False

def draw_slide_decorations(ax, slide_num, title, subtitle="", total=12):
    # Khung nền slide 16:9
    rect_bg = patches.Rectangle((0, 0), 1, 1, facecolor="#FFFFFF", edgecolor="none")
    ax.add_patch(rect_bg)
    
    # Thanh đầu trang
    rect_top = patches.Rectangle((0, 0.92), 1, 0.08, facecolor="#F8FAFC", edgecolor="none")
    ax.add_patch(rect_top)
    ax.plot([0, 1], [0.92, 0.92], color="#E2E8F0", lw=1.2)
    ax.text(0.03, 0.955, "BÀI TẬP LỚN: KHAI PHÁ DỮ LIỆU ĐA PHƯƠNG THỨC", fontsize=10, weight='bold', color="#2B6CB0", va='center')
    ax.text(0.97, 0.955, "NGHIÊN CỨU MIC & CẢI TIẾN C2F-MIC", fontsize=10, color="#718096", ha='right', va='center', style='italic')

    # Tiêu đề slide
    ax.plot([0.03, 0.03], [0.83, 0.89], color="#2B6CB0", lw=4.5)
    ax.text(0.045, 0.86, title, fontsize=17, weight='bold', color="#1A365D", va='center')
    if subtitle:
        ax.text(0.045, 0.825, subtitle, fontsize=10, color="#718096", va='center')

    # Thanh chân trang
    rect_bot = patches.Rectangle((0, 0), 1, 0.06, facecolor="#F8FAFC", edgecolor="none")
    ax.add_patch(rect_bot)
    ax.plot([0, 1], [0.06, 0.06], color="#E2E8F0", lw=1)
    ax.text(0.03, 0.03, "Báo Cáo Phần Thực Nghiệm & Cải Tiến &bull; Nhóm Sinh Viên BTL", fontsize=9, color="#718096", va='center')
    ax.text(0.97, 0.03, f"Slide {slide_num} / {total}", fontsize=9.5, weight='bold', color="#4A5568", ha='right', va='center')

def main():
    print("Bắt đầu tạo tệp Slide PDF 16:9...")
    pdf_filename = "slide_thuc_nghiem_cai_tien.pdf"
    slide_size = (13.33, 7.5) # Kích thước chuẩn 16:9 Widescreen (Inches)

    with PdfPages(pdf_filename) as pdf:
        # =====================================================================
        # SLIDE 1: TIÊU ĐỀ
        # =====================================================================
        fig, ax = plt.subplots(figsize=slide_size)
        ax.axis('off')
        
        # Nền gradient nhẹ
        rect = patches.Rectangle((0, 0), 1, 1, facecolor="#0F172A", edgecolor="none")
        ax.add_patch(rect)
        
        badge = patches.FancyBboxPatch((0.36, 0.78), 0.28, 0.06, boxstyle="round,pad=0.01", facecolor="#1E293B", edgecolor="#38BDF8", lw=1.5)
        ax.add_patch(badge)
        ax.text(0.5, 0.81, "BÁO CÁO PHẦN THỰC NGHIỆM & CẢI TIẾN &bull; 12 SLIDES", fontsize=11, weight='bold', color="#38BDF8", ha='center', va='center')

        ax.text(0.5, 0.62, "TÁI LẬP MÔ HÌNH CƠ SỞ MIC VÀ ĐÁNH GIÁ\nPHƯƠNG PHÁP CẢI TIẾN C2F-MIC", fontsize=24, weight='bold', color="#FFFFFF", ha='center', va='center', linespacing=1.3)
        ax.text(0.5, 0.48, "Kiểm chứng Mâu thuẫn Đa phương thức trong Tin giả Sinh bởi AI", fontsize=14, color="#94A3B8", ha='center', va='center', style='italic')

        box_info = patches.FancyBboxPatch((0.2, 0.18), 0.6, 0.20, boxstyle="round,pad=0.015", facecolor="#1E293B", edgecolor="#334155", lw=1.2)
        ax.add_patch(box_info)
        ax.text(0.5, 0.32, "• Tham chiếu bài báo: 'MIC: Explaining Image–Claim Inconsistencies...' (arXiv:2609.33441)", fontsize=11, color="#E2E8F0", ha='center')
        ax.text(0.5, 0.26, "• Đơn vị: UKP Lab - Đại học Kỹ thuật Darmstadt (TU Darmstadt)", fontsize=11, color="#CBD5E1", ha='center')
        ax.text(0.5, 0.20, "• Quy chuẩn: Thực nghiệm thật bằng scikit-learn trên CPU • Full ID (1,406) & OOD (1,396) • Seed = 42", fontsize=10.5, color="#38BDF8", weight='bold', ha='center')

        pdf.savefig(fig, dpi=150)
        plt.close()

        # =====================================================================
        # SLIDE 2: THIẾT LẬP THỰC NGHIỆM & BỘ DỮ LIỆU
        # =====================================================================
        fig, ax = plt.subplots(figsize=slide_size)
        ax.axis('off')
        draw_slide_decorations(ax, 2, "THIẾT LẬP THỰC NGHIỆM VÀ QUY CHUẨN DỮ LIỆU (MIC-BENCH)", "Experimental Setup & Dataset Specifications")

        # Cột trái: Môi trường
        b1 = patches.FancyBboxPatch((0.05, 0.14), 0.42, 0.63, boxstyle="round,pad=0.015", facecolor="#EBF8FF", edgecolor="#3182CE", lw=1.5)
        ax.add_patch(b1)
        ax.text(0.08, 0.72, "[Môi Trường] CPU Pipeline Thực Thi Thật", fontsize=13, weight='bold', color="#2B6CB0")
        env_text = (
            "• Hệ điều hành: Windows 11 64-bit, Python 3.11 (CPU).\n\n"
            "• Thư viện Học máy: scikit-learn 1.9.1 (TfidfVectorizer,\n"
            "  LogisticRegression, LinearSVC, CalibratedClassifierCV).\n\n"
            "• Đầu vào sạch (Zero Leakage): Chỉ dùng claim + dòng\n"
            "  Observation:, loại bỏ Assessment và từ khóa nhãn.\n\n"
            "• Cố định ngẫu nhiên: random_state = 42, tái lập 100%."
        )
        ax.text(0.08, 0.46, env_text, fontsize=11, color="#2D3748", va='center')

        # Cột phải: Dữ liệu
        b2 = patches.FancyBboxPatch((0.53, 0.14), 0.42, 0.63, boxstyle="round,pad=0.015", facecolor="#F8FAFC", edgecolor="#CBD5E0", lw=1.2)
        ax.add_patch(b2)
        ax.text(0.56, 0.72, "[Dữ Liệu] Toàn Bộ Tập Chuẩn MIC-Bench", fontsize=13, weight='bold', color="#1A365D")
        data_text = (
            "• Huấn luyện (train.json): 5,122 mẫu (2,561 cặp).\n\n"
            "• Hiệu chuẩn ngưỡng (val.json): 888 mẫu (444 cặp).\n\n"
            "• Kiểm thử ID (test_id.json): 1,406 mẫu (703 cặp).\n\n"
            "• Kiểm thử OOD (test_ood.json): 1,396 mẫu (698 cặp).\n\n"
            "• Phủ đủ 9 nhóm Taxonomy chuẩn: clothing, flag, gesture,\n"
            "  signage, architecture, infrastructure, technology, branding, env."
        )
        ax.text(0.56, 0.46, data_text, fontsize=10.5, color="#2D3748", va='center')

        pdf.savefig(fig, dpi=150)
        plt.close()

        # =====================================================================
        # SLIDE 3: QUY CHUẨN GỐC CỦA TÁC GIẢ
        # =====================================================================
        fig, ax = plt.subplots(figsize=slide_size)
        ax.axis('off')
        draw_slide_decorations(ax, 3, "HƯỚNG TIẾP CẬN GỐC CỦA TÁC GIẢ ĐƯỢC ÁP DỤNG", "Author's 5-Tag XML Schema & Standard Evaluation Metrics")

        b1 = patches.FancyBboxPatch((0.05, 0.14), 0.42, 0.63, boxstyle="round,pad=0.015", facecolor="#F8FAFC", edgecolor="#CBD5E0", lw=1.2)
        ax.add_patch(b1)
        ax.text(0.08, 0.72, "[Dinh Dang] Cau Truc 5 The XML Chuan", fontsize=13, weight='bold', color="#1A365D")
        xml_desc = (
            "1. <think>: Chuỗi tư duy từng bước phân tích các vùng ảnh (CoT).\n\n"
            "2. <verdict>: Phán quyết nhị phân (CONSISTENT hoặc INCONSISTENT).\n\n"
            "3. <type>: Thuộc đúng 1 trong 9 loại taxonomy (hoặc None nếu ảnh gốc).\n\n"
            "4. <visual>: Mô tả ngắn gọn thực thể thị giác cụ thể bị chỉnh sửa.\n\n"
            "5. <explanation>: Diễn giải tri thức thế giới giải thích mâu thuẫn."
        )
        ax.text(0.08, 0.46, xml_desc, fontsize=11, color="#2D3748", va='center')

        b2 = patches.FancyBboxPatch((0.53, 0.14), 0.42, 0.63, boxstyle="round,pad=0.015", facecolor="#EBF8FF", edgecolor="#3182CE", lw=1.5)
        ax.add_patch(b2)
        ax.text(0.56, 0.72, "[Chi So] He Thong Danh Gia Hoc Thuat", fontsize=13, weight='bold', color="#2B6CB0")
        metrics_desc = (
            "• Macro-F1 (Chỉ số xếp hạng chính của bài báo):\n"
            "  Trung bình cộng F1 giữa 2 lớp: Macro-F1 = (F1_con + F1_inc) / 2.\n"
            "  Đảm bảo đánh giá công bằng, chống thiên lệch nhãn.\n\n"
            "• Accuracy (Độ chính xác tổng thể): (TP + TN) / Tổng mẫu.\n\n"
            "• TypeAcc (Độ chính xác loại lỗi): Tỷ lệ đoán trúng loại mâu thuẫn\n"
            "  trên tập các ảnh bị can thiệp (Bảng 2 của bài báo).\n\n"
            "• Tỷ lệ đúng định dạng XML: Đạt 100% tuân thủ cú pháp."
        )
        ax.text(0.56, 0.46, metrics_desc, fontsize=11, color="#2D3748", va='center')

        pdf.savefig(fig, dpi=150)
        plt.close()

        # =====================================================================
        # SLIDE 4: QUY TRÌNH TRIỂN KHAI BASELINE
        # =====================================================================
        fig, ax = plt.subplots(figsize=slide_size)
        ax.axis('off')
        draw_slide_decorations(ax, 4, "QUY TRÌNH TRIỂN KHAI THỰC NGHIỆM MÔ HÌNH CƠ SỞ (BASELINE)", "Real scikit-learn 3-Step Execution Pipeline (run_local_experiment.py)")

        # Cột 1: Bước 1
        b1 = patches.FancyBboxPatch((0.05, 0.14), 0.28, 0.63, boxstyle="round,pad=0.015", facecolor="#F8FAFC", edgecolor="#CBD5E0", lw=1.2)
        ax.add_patch(b1)
        ax.text(0.065, 0.72, "[Bước 1] Nạp & Làm Sạch Dữ Liệu", fontsize=11, weight='bold', color="#1A365D")
        desc_1 = (
            "• Tập huấn luyện:\n"
            "  data/splits/train.json (5,122 mẫu).\n\n"
            "• Tập kiểm thử độc lập:\n"
            "  + test_id.json (1,406 mẫu)\n"
            "  + test_ood.json (1,396 mẫu)\n\n"
            "• Trích xuất đặc trưng sạch:\n"
            "  Ghép claim + các dòng Observation:,\n"
            "  xóa bỏ Assessment và từ khóa\n"
            "  consistent/inconsistent (0% leak)."
        )
        ax.text(0.065, 0.44, desc_1, fontsize=9.5, color="#2D3748", va='center')

        # Cột 2: Bước 2
        b2 = patches.FancyBboxPatch((0.36, 0.14), 0.28, 0.63, boxstyle="round,pad=0.015", facecolor="#EBF8FF", edgecolor="#3182CE", lw=1.5)
        ax.add_patch(b2)
        ax.text(0.375, 0.72, "[Bước 2] Phân Loại Phẳng 10 Lớp", fontsize=11, weight='bold', color="#2B6CB0")
        desc_2 = (
            "• Vector hóa văn bản:\n"
            "  TfidfVectorizer(max_features=8000,\n"
            "  ngram_range=(1,1)).\n\n"
            "• Mô hình Baseline phẳng:\n"
            "  LogisticRegression(random_state=42)\n"
            "  phân loại thẳng 10 nhãn (CONSISTENT\n"
            "  + 9 nhóm edit_type).\n\n"
            "• Đóng gói đầu ra 5 thẻ XML:\n"
            "  mic_id_test.jsonl & mic_ood_test.jsonl."
        )
        ax.text(0.375, 0.44, desc_2, fontsize=9.5, color="#2D3748", va='center')

        # Cột 3: Bước 3
        b3 = patches.FancyBboxPatch((0.67, 0.14), 0.28, 0.63, boxstyle="round,pad=0.015", facecolor="#F0FFF4", edgecolor="#38A169", lw=1.5)
        ax.add_patch(b3)
        ax.text(0.685, 0.72, "[Bước 3] Chấm Điểm & Trực Quan", fontsize=11, weight='bold', color="#22543D")
        desc_3 = (
            "• Đo lường chuẩn bài báo MIC:\n"
            "  Tính Ma trận nhầm lẫn (TN, FP,\n"
            "  FN, TP), Macro-F1, Acc, TypeAcc\n"
            "  trên cả test_id và test_ood.\n\n"
            "• Kết xuất báo cáo số học:\n"
            "  results/scored/mic_id_test.summary.json\n\n"
            "• Tự động sinh đồ họa 300 DPI:\n"
            "  Xuất confusion_matrix.png và\n"
            "  metrics_chart.png."
        )
        ax.text(0.685, 0.44, desc_3, fontsize=9.5, color="#2D3748", va='center')

        pdf.savefig(fig, dpi=150)
        plt.close()

        # =====================================================================
        # SLIDE 5: KẾT QUẢ BASELINE
        # =====================================================================
        fig, ax = plt.subplots(figsize=slide_size)
        ax.axis('off')
        draw_slide_decorations(ax, 5, "KẾT QUẢ ĐO LƯỜNG MÔ HÌNH CƠ SỞ (BASELINE)", "Real CPU Evaluation on Full test_id (N=1,406) & test_ood (N=1,396)")

        # Bảng ma trận bên trái
        ax.text(0.05, 0.73, "Ma trận nhầm lẫn Baseline (test_id, N=1,406)", fontsize=12, weight='bold', color="#1A365D")
        cm_data = [
            ["Thực tế \\ Dự đoán", "Dự đoán: CONSISTENT", "Dự đoán: INCONSISTENT"],
            ["Thực tế: CONSISTENT (703)", "TN = 700", "FP = 3"],
            ["Thực tế: INCONSISTENT (703)", "FN = 279 (Bỏ sót lớn)", "TP = 424"]
        ]
        t = ax.table(cellText=cm_data, loc='center left', bbox=[0.05, 0.44, 0.44, 0.24])
        t.auto_set_font_size(False)
        t.set_fontsize(10)
        for i in range(3):
            for j in range(3):
                c = t[(i, j)]
                if i == 0:
                    c.set_facecolor('#2B6CB0')
                    c.set_text_props(color='white', weight='bold')
                elif i == 1 and j == 1:
                    c.set_facecolor('#C6F6D5')
                elif i == 2 and j == 2:
                    c.set_facecolor('#C6F6D5')
                elif (i == 1 and j == 2) or (i == 2 and j == 1):
                    c.set_facecolor('#FED7D7')

        base_res_text = (
            "• test_id (1,406 mẫu): Macro-F1 = 79.14% | Acc = 79.94% | TypeAcc = 56.61%\n"
            "• Precision / Recall (Inc): 99.30% / 60.31% (bỏ sót 39.69% ảnh giả)\n"
            "• test_ood (1,396 mẫu): Macro-F1 = 70.32% | Acc = 72.49% | TypeAcc = 41.12%\n"
            "• Nguyên nhân: Phân loại phẳng 10 lớp thiên lệch về CONSISTENT (50%)."
        )
        ax.text(0.05, 0.23, base_res_text, fontsize=10.5, color="#2D3748", va='center', linespacing=1.6)

        # Chèn biểu đồ bên phải
        chart1_path = Path("results/scored/metrics_chart.png")
        if chart1_path.exists():
            img1 = mpimg.imread(str(chart1_path))
            ax_img = fig.add_axes([0.53, 0.16, 0.42, 0.58])
            ax_img.imshow(img1)
            ax_img.axis('off')

        pdf.savefig(fig, dpi=150)
        plt.close()

        # =====================================================================
        # SLIDE 6: SO SÁNH KẾT QUẢ THỰC NGHIỆM: TÁC GIẢ VS. NHÓM
        # =====================================================================
        fig, ax = plt.subplots(figsize=slide_size)
        ax.axis('off')
        draw_slide_decorations(ax, 6, "SO SÁNH KẾT QUẢ THỰC NGHIỆM: TÁC GIẢ VS. NHÓM", "Author's Paper (Table 2 & 15, GPU) vs. Group's Real scikit-learn Runs (Full ID & OOD on CPU)")

        # Bảng so sánh kết quả bên trái
        ax.text(0.05, 0.73, "Đối chiếu số liệu thực tế của Tác giả và Nhóm (ID & OOD)", fontsize=11.5, weight='bold', color="#1A365D")
        comp_author_data = [
            ["Mô hình / Cấu hình", "Test ID (F1 / TypeAcc)", "Test OOD (F1 / TypeAcc)"],
            ["Tác giả: Zero-shot CoT (Qwen3-VL-4B)", "58.90% / 19.06%", "59.44% / 19.63%"],
            ["Tác giả: SFT (Qwen3-VL-4B)", "90.21% / 86.77%", "86.15% / 74.50%"],
            ["Tác giả: MIC Full (SFT + GRPO)", "94.88% / 89.76%", "90.26% / 78.65%"],
            ["Nhóm (CPU): Baseline Flat 10-way", "79.14% / 56.61%", "70.32% / 41.12%"],
            ["Nhóm (CPU): C2F-MIC (2-Stage)", "95.16% / 86.91%", "93.84% / 79.08%"]
        ]
        t_auth = ax.table(cellText=comp_author_data, loc='center left', bbox=[0.05, 0.25, 0.48, 0.45])
        t_auth.auto_set_font_size(False)
        t_auth.set_fontsize(9.2)
        for i in range(len(comp_author_data)):
            for j in range(3):
                c = t_auth[(i, j)]
                if i == 0:
                    c.set_facecolor('#1A365D')
                    c.set_text_props(color='white', weight='bold')
                elif i == 3:
                    c.set_facecolor('#EBF8FF')
                    if j in (1, 2):
                        c.set_text_props(color='#2B6CB0', weight='bold')
                elif i == 5:
                    c.set_facecolor('#F0FFF4')
                    if j in (1, 2):
                        c.set_text_props(color='#276749', weight='bold')
                elif i % 2 == 1:
                    c.set_facecolor('#F8FAFC')

        ax.text(0.05, 0.16, "* Tác giả (GPU): Bảng 2 & 15, VLM 4B trên ảnh thô + claim (ID=1,406, OOD=1,396).\n* Nhóm (CPU): scikit-learn trên claim + Observation sạch (ID=1,406, OOD=1,396).", fontsize=9, color="#4A5568", style='italic')

        # Chèn biểu đồ so sánh Tác giả vs Nhóm (ID & OOD) bên phải
        chart_auth_path = Path("results/scored/comparison_author_vs_group.png")
        if chart_auth_path.exists():
            img_auth = mpimg.imread(str(chart_auth_path))
            ax_img_a = fig.add_axes([0.54, 0.16, 0.43, 0.58])
            ax_img_a.imshow(img_auth)
            ax_img_a.axis('off')

        pdf.savefig(fig, dpi=150)
        plt.close()

        # =====================================================================
        # SLIDE 7: PHÂN TÍCH LỖI VÀ ĐỘNG LỰC CẢI TIẾN
        # =====================================================================
        fig, ax = plt.subplots(figsize=slide_size)
        ax.axis('off')
        draw_slide_decorations(ax, 7, "PHÂN TÍCH NGUYÊN NHÂN LỖI VÀ ĐỘNG LỰC CẢI TIẾN", "Error Analysis (Paper Table 18 & Flat Baseline Bottlenecks)")

        b1 = patches.FancyBboxPatch((0.05, 0.14), 0.42, 0.63, boxstyle="round,pad=0.015", facecolor="#F8FAFC", edgecolor="#CBD5E0", lw=1.2)
        ax.add_patch(b1)
        ax.text(0.08, 0.72, "[Đối Chiếu] Bảng 18 Bài Báo (Failure Modes)", fontsize=13, weight='bold', color="#1A365D")
        fail_desc = (
            "Tác giả chỉ ra các dạng lỗi phổ biến trong Bảng 18 trang 22:\n\n"
            "1. Ảo giác vùng nền (Hallucinated Evidence):\n"
            "   Mô hình tự suy diễn chi tiết không hề có trong ảnh (ví dụ:\n"
            "   tự bịa ra logo Dell) để kết luận mâu thuẫn.\n\n"
            "2. Soi vào chi tiết không bị sửa (Unedited Element):\n"
            "   Bắt lỗi ở vùng kiến trúc bình thường của ảnh gốc.\n\n"
            "3. Gán sai nguồn gốc (Wrong Country/Brand Attribution):\n"
            "   Nhìn đúng thực thể nhưng đoán sai quốc gia/thương hiệu."
        )
        ax.text(0.08, 0.46, fail_desc, fontsize=10.5, color="#2D3748", va='center')

        b2 = patches.FancyBboxPatch((0.53, 0.14), 0.42, 0.63, boxstyle="round,pad=0.015", facecolor="#EBF8FF", edgecolor="#3182CE", lw=1.5)
        ax.add_patch(b2)
        ax.text(0.56, 0.72, "[Động Lực] Gốc Rễ Từ Baseline Phẳng", fontsize=13, weight='bold', color="#2B6CB0")
        root_desc = (
            "• Thiên lệch nhãn từ bài toán 10 lớp phẳng:\n"
            "  Lớp CONSISTENT chiếm 50% làm lu mờ 9 lớp lỗi nhỏ (~5.5%/lớp),\n"
            "  khiến Baseline bỏ sót 279/703 ca (ID) và 381/698 ca (OOD).\n\n"
            "• Gộp chung đặc trưng & thiếu đối chiếu Claim-Observation:\n"
            "  Làm TypeAcc tụt xuống chỉ còn 56.61% (ID) và 41.12% (OOD).\n\n"
            "-> Động lực: Tách riêng Tầng 1 (Binary + Cosine Alignment)\n"
            "   và Tầng 2 (9-way Router) kèm hiệu chuẩn ngưỡng tau trên val."
        )
        ax.text(0.56, 0.46, root_desc, fontsize=10.5, color="#2D3748", va='center')

        pdf.savefig(fig, dpi=150)
        plt.close()

        # =====================================================================
        # SLIDE 8: HAI HƯỚNG CẢI TIẾN (TÁC GIẢ VS. NHÓM)
        # =====================================================================
        fig, ax = plt.subplots(figsize=slide_size)
        ax.axis('off')
        draw_slide_decorations(ax, 8, "HAI HƯỚNG CẢI TIẾN: ĐỀ XUẤT TÁC GIẢ VS. ĐỀ XUẤT NHÓM", "Author's 4 Proposals (1 Selected) vs. Group's C2F-MIC")

        b1 = patches.FancyBboxPatch((0.05, 0.14), 0.42, 0.63, boxstyle="round,pad=0.015", facecolor="#EBF8FF", edgecolor="#3182CE", lw=1.5)
        ax.add_patch(b1)
        ax.text(0.08, 0.72, "HƯỚNG 1: ĐỀ XUẤT TÁC GIẢ (CHỌN 1/4)", fontsize=12, weight='bold', color="#2B6CB0")
        ax.text(0.08, 0.67, "Mục 7, 8 & Limitations • run_author_rag_experiment.py", fontsize=9.2, style='italic', color="#4A5568")
        h1_text = (
            "• 4 hướng tác giả đề xuất:\n"
            "  [1] Truy xuất tri thức ngoài (RAG) <- NHÓM CHỌN\n"
            "  [2] Bám sát bằng chứng cho lỗi địa chính trị/văn hóa\n"
            "  [3] Xử lý tổ hợp nhiều mâu thuẫn trên 1 ảnh\n"
            "  [4] Mở rộng Taxonomy ngoài 9 nhóm & triển khai thực tế\n\n"
            "• Lý do chọn Hướng [1] (RAG):\n"
            "  Khả thi trên CPU từ kho 2,561 tri thức sạch (train.json),\n"
            "  không phải tạo lại ảnh/nhãn như [3]-[4], hỗ trợ tốt OOD.\n\n"
            "• Cài đặt: Truy xuất top-1 KB bằng TF-IDF cosine + 3 đặc\n"
            "  trưng đối chiếu + Balanced LogisticRegression."
        )
        ax.text(0.08, 0.40, h1_text, fontsize=9.5, color="#2D3748", va='center')

        b2 = patches.FancyBboxPatch((0.53, 0.14), 0.42, 0.63, boxstyle="round,pad=0.015", facecolor="#F0FFF4", edgecolor="#38A169", lw=1.5)
        ax.add_patch(b2)
        ax.text(0.56, 0.72, "HƯỚNG 2: C2F-MIC PHÂN TẦNG (NHÓM)", fontsize=12, weight='bold', color="#22543D")
        ax.text(0.56, 0.67, "Thiết kế riêng của Nhóm • run_improved_experiment.py", fontsize=9.2, style='italic', color="#276749")
        h2_text = (
            "• Tầng 1 (Coarse Claim-Observation Gating):\n"
            "  Tách riêng TF-IDF (1-2 gram) cho Claim/Observation/Region\n"
            "  + 5 chỉ số cosine alignment + Calibrated LinearSVC.\n\n"
            "• Tầng 2 (Fine 9-way Taxonomy Router):\n"
            "  Huấn luyện riêng trên 2,561 mẫu Edited bằng Word (1-2)\n"
            "  + Char-wb (3-5) + LinearSVC để tách 9 nhóm lỗi.\n\n"
            "• Tầng 3 (Confidence Calibration):\n"
            "  Hiệu chuẩn ngưỡng tau = 0.570 trên val.json (888 mẫu)."
        )
        ax.text(0.56, 0.41, h2_text, fontsize=10, color="#2D3748", va='center')

        pdf.savefig(fig, dpi=150)
        plt.close()

        # =====================================================================
        # SLIDE 9: KẾT QUẢ HAI HƯỚNG CẢI TIẾN TRÊN CPU
        # =====================================================================
        fig, ax = plt.subplots(figsize=slide_size)
        ax.axis('off')
        draw_slide_decorations(ax, 9, "KẾT QUẢ HAI HƯỚNG CẢI TIẾN TRÊN CPU", "Author-RAG (Direction 1) & Group C2F-MIC (Direction 2) on Full ID & OOD")

        b_h1 = patches.FancyBboxPatch((0.05, 0.14), 0.42, 0.63, boxstyle="round,pad=0.015", facecolor="#EBF8FF", edgecolor="#3182CE", lw=1.5)
        ax.add_patch(b_h1)
        ax.text(0.08, 0.72, "[Hướng 1] RAG Theo Đề Xuất Tác Giả", fontsize=12.5, weight='bold', color="#2B6CB0")
        r_h1 = (
            "• Tập test_id (N=1,406):\n"
            "  TN=628 | FP=75 | FN=21 | TP=682\n"
            "  -> Macro-F1 = 93.16% (+14.02%)\n"
            "  -> TypeAcc  = 84.78% (+28.17%)\n\n"
            "• Tập test_ood (N=1,396):\n"
            "  TN=630 | FP=68 | FN=52 | TP=646\n"
            "  -> Macro-F1 = 91.40% (+21.08%)\n"
            "  -> TypeAcc  = 73.35% (+32.23%)\n\n"
            "• Nhận xét: Tri thức thế giới giảm mạnh FN (279 -> 21),\n"
            "  nhưng phân loại phẳng 10 lớp vẫn còn 75 ca FP."
        )
        ax.text(0.08, 0.43, r_h1, fontsize=10, color="#2D3748", va='center')

        b_h2 = patches.FancyBboxPatch((0.53, 0.14), 0.42, 0.63, boxstyle="round,pad=0.015", facecolor="#F0FFF4", edgecolor="#38A169", lw=1.5)
        ax.add_patch(b_h2)
        ax.text(0.56, 0.72, "[Hướng 2] C2F-MIC Thiết Kế Của Nhóm", fontsize=12.5, weight='bold', color="#22543D")
        r_h2 = (
            "• Tập test_id (N=1,406):\n"
            "  TN=674 | FP=29 | FN=39 | TP=664\n"
            "  -> Macro-F1 = 95.16% (+16.02%)\n"
            "  -> TypeAcc  = 86.91% (+30.30%)\n\n"
            "• Tập test_ood (N=1,396):\n"
            "  TN=667 | FP=31 | FN=55 | TP=643\n"
            "  -> Macro-F1 = 93.84% (+23.52%)\n"
            "  -> TypeAcc  = 79.08% (+37.96%)\n\n"
            "• Nhận xét: Vượt Hướng 1 ở cả ID & OOD, giảm FP còn 29\n"
            "  và nâng TypeAcc OOD lên 79.08%."
        )
        ax.text(0.56, 0.43, r_h2, fontsize=10, color="#2D3748", va='center')

        pdf.savefig(fig, dpi=150)
        plt.close()

        # =====================================================================
        # SLIDE 10: BẢNG ĐỐI SOÁT 3 MÔ HÌNH
        # =====================================================================
        fig, ax = plt.subplots(figsize=slide_size)
        ax.axis('off')
        draw_slide_decorations(ax, 10, "ĐỐI CHIẾU 3 MÔ HÌNH: BASELINE VS. HƯỚNG 1 (RAG) VS. HƯỚNG 2 (C2F-MIC)", "Full CPU Benchmark on test_id (N=1,406) & test_ood (N=1,396)")

        # Bảng so sánh
        comp_data = [
            ["Chỉ số đánh giá", "Baseline", "Hướng 1: RAG", "Hướng 2: C2F-MIC"],
            ["ID Macro-F1", "79.14%", "93.16%", "95.16%"],
            ["ID TypeAcc", "56.61%", "84.78%", "86.91%"],
            ["ID Accuracy", "79.94%", "93.17%", "95.16%"],
            ["ID Recall (Inc)", "60.31%", "97.01%", "94.45%"],
            ["ID FP / FN", "3 / 279", "75 / 21", "29 / 39"],
            ["OOD Macro-F1", "70.32%", "91.40%", "93.84%"],
            ["OOD TypeAcc", "41.12%", "73.35%", "79.08%"],
            ["OOD Accuracy", "72.49%", "91.40%", "93.84%"]
        ]
        t_comp = ax.table(cellText=comp_data, loc='center left', bbox=[0.05, 0.16, 0.44, 0.58])
        t_comp.auto_set_font_size(False)
        t_comp.set_fontsize(9.2)
        for i in range(len(comp_data)):
            for j in range(4):
                c = t_comp[(i, j)]
                if i == 0:
                    c.set_facecolor('#1A365D')
                    c.set_text_props(color='white', weight='bold')
                else:
                    if i % 2 == 1:
                        c.set_facecolor('#F8FAFC')
                    if j == 3:
                        c.set_text_props(color='#276749', weight='bold')

        # Chèn biểu đồ cột nhóm 3 mô hình bên phải
        chart_comp_path = Path("results/scored/comparison_metrics_barchart.png")
        if chart_comp_path.exists():
            img_c = mpimg.imread(str(chart_comp_path))
            ax_img_c = fig.add_axes([0.51, 0.16, 0.45, 0.58])
            ax_img_c.imshow(img_c)
            ax_img_c.axis('off')

        pdf.savefig(fig, dpi=150)
        plt.close()

        # =====================================================================
        # SLIDE 11: PHÂN TÍCH MA TRẬN NHẦM LẪN
        # =====================================================================
        fig, ax = plt.subplots(figsize=slide_size)
        ax.axis('off')
        draw_slide_decorations(ax, 11, "PHÂN TÍCH MA TRẬN NHẦM LẪN TRƯỚC VÀ SAU CẢI TIẾN", "Confusion Matrix Shift on Full test_id (N=1,406)")

        # Chèn biểu đồ 2 ma trận song song bên trái
        chart_cm_path = Path("results/scored/comparison_confusion_matrices.png")
        if chart_cm_path.exists():
            img_cm = mpimg.imread(str(chart_cm_path))
            ax_img_cm = fig.add_axes([0.05, 0.20, 0.48, 0.52])
            ax_img_cm.imshow(img_cm)
            ax_img_cm.axis('off')

        # Nhận xét bên phải
        b_shift = patches.FancyBboxPatch((0.56, 0.14), 0.39, 0.63, boxstyle="round,pad=0.015", facecolor="#F8FAFC", edgecolor="#CBD5E0", lw=1.2)
        ax.add_patch(b_shift)
        ax.text(0.58, 0.72, "[Phan Tich] 3 Diem Chuyen Dich Tich Cuc", fontsize=13, weight='bold', color="#1A365D")
        shift_text = (
            "1. Giải quyết triệt để lỗi bỏ sót (FN):\n"
            "   • FN trên test_id giảm mạnh: 279 -> 39 mẫu (giảm 86.0%).\n"
            "   • TP bắt trúng ảnh giả tăng vọt: 424 -> 664 mẫu.\n\n"
            "2. Cân bằng hoàn hảo hai lớp (Macro-F1 = 95.16%):\n"
            "   • F1_con = 95.20% và F1_inc = 95.13% (chênh chỉ 0.07%).\n\n"
            "3. Đánh đổi hợp lý ở FP:\n"
            "   • FP tăng nhẹ 3 -> 29 (Precision vẫn giữ rất cao 95.82%)\n"
            "     để chặn đứng hàng trăm ca tin giả bị bỏ sót."
        )
        ax.text(0.58, 0.44, shift_text, fontsize=10.5, color="#2D3748", va='center')

        pdf.savefig(fig, dpi=150)
        plt.close()

        # =====================================================================
        # SLIDE 12: TỔNG KẾT & HƯỚNG TƯƠNG LAI
        # =====================================================================
        fig, ax = plt.subplots(figsize=slide_size)
        ax.axis('off')
        draw_slide_decorations(ax, 12, "ĐÁNH GIÁ THỰC NGHIỆM VÀ HƯỚNG PHÁT TRIỂN TƯƠNG LAI", "Summary, Honest Limitations & Future Work")

        b_adv = patches.FancyBboxPatch((0.05, 0.14), 0.42, 0.63, boxstyle="round,pad=0.015", facecolor="#F0FFF4", edgecolor="#38A169", lw=1.5)
        ax.add_patch(b_adv)
        ax.text(0.08, 0.72, "[Ưu Điểm] Kết Quả Đạt Được Của Nhóm", fontsize=13, weight='bold', color="#22543D")
        adv_text = (
            "• Chạy thật 100% bằng scikit-learn trên CPU: Không bịa số liệu,\n"
            "  train trên 5,122 mẫu, tune trên 888 mẫu, test trên 1,406 ID\n"
            "  và 1,396 OOD.\n\n"
            "• Chống rò rỉ nhãn nghiêm ngặt: Chỉ dùng claim + Observation:.\n\n"
            "• Vượt trội toàn diện trên cả ID & OOD: Macro-F1 = 95.16% (ID)\n"
            "  và 93.84% (OOD); TypeAcc = 86.91% (ID) và 79.08% (OOD)."
        )
        ax.text(0.08, 0.46, adv_text, fontsize=10.5, color="#2D3748", va='center')

        b_fut = patches.FancyBboxPatch((0.53, 0.14), 0.42, 0.63, boxstyle="round,pad=0.015", facecolor="#EBF8FF", edgecolor="#3182CE", lw=1.5)
        ax.add_patch(b_fut)
        ax.text(0.56, 0.72, "[Hạn Chế & Hướng Mở] Minh Bạch Khoa Học", fontsize=13, weight='bold', color="#2B6CB0")
        fut_text = (
            "• Hạn chế hiện tại: Thực nghiệm CPU chỉ khai thác văn bản sạch\n"
            "  (Claim + Observation) do chưa có dữ liệu ảnh và GPU cho VLM.\n\n"
            "• Tích hợp VLM đầu-cuối (Ollama / GPU): Tải ảnh từ\n"
            "  editing_prompts.json để chạy suy luận trực tiếp trên ảnh thật.\n\n"
            "• Tích hợp RAG Wikipedia: Truy xuất tri thức thực tế theo đúng\n"
            "  đề xuất mở của tác giả (Mục 8 bài báo)."
        )
        ax.text(0.56, 0.46, fut_text, fontsize=10.5, color="#2D3748", va='center')

        pdf.savefig(fig, dpi=150)
        plt.close()

    print(f"Xuất file Slide PDF 16:9 thành công: {pdf_filename} (kích thước: {os.path.getsize(pdf_filename)} bytes)")

if __name__ == "__main__":
    main()
