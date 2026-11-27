import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patches as patches

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False

TOTAL_SLIDES = 13


def new_slide(slide_size=(13.33, 7.5)):
    fig = plt.figure(figsize=slide_size)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def draw_slide_decorations(ax, slide_num: int, title: str, subtitle: str = ""):
    ax.add_patch(patches.Rectangle((0, 0), 1, 1, facecolor="#FFFFFF", edgecolor="none"))

    # Thanh đầu trang
    ax.add_patch(patches.Rectangle((0, 0.93), 1, 0.07, facecolor="#F8FAFC", edgecolor="none"))
    ax.plot([0, 1], [0.93, 0.93], color="#CBD5E1", lw=1.2)
    ax.text(0.03, 0.965, "BÀI TẬP LỚN: KHAI PHÁ DỮ LIỆU ĐA PHƯƠNG THỨC", fontsize=9.5, weight="bold", color="#2B6CB0", va="center")
    ax.text(0.97, 0.965, "MIC-Bench (arXiv: 2609.33441) • Phân loại văn bản C2F-MIC (CPU)", fontsize=9.5, color="#64748B", ha="right", va="center", style="italic")

    # Tiêu đề slide
    ax.plot([0.03, 0.03], [0.835, 0.905], color="#2B6CB0", lw=4.5)
    ax.text(0.043, 0.882, title, fontsize=15.0, weight="bold", color="#1A365D", va="center")
    if subtitle:
        ax.text(0.043, 0.843, subtitle, fontsize=9.2, color="#64748B", va="center")

    # Thanh chân trang
    ax.add_patch(patches.Rectangle((0, 0), 1, 0.055, facecolor="#F8FAFC", edgecolor="none"))
    ax.plot([0, 1], [0.055, 0.055], color="#CBD5E1", lw=1)
    ax.text(0.03, 0.027, "Thực nghiệm phân loại văn bản C2F-MIC trên MIC-Bench (CPU)", fontsize=8.8, color="#64748B", va="center")
    ax.text(0.97, 0.027, f"Slide {slide_num} / {TOTAL_SLIDES}", fontsize=9.2, weight="bold", color="#334155", ha="right", va="center")


def draw_box(ax, x, y, w, h, title, body, facecolor="#F8FAFC", edgecolor="#CBD5E1", title_color="#1A365D", fontsize=9.0, linespacing=1.38):
    box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", facecolor=facecolor, edgecolor=edgecolor, lw=1.3)
    ax.add_patch(box)
    ax.text(x + 0.015, y + h - 0.024, title, fontsize=11.0, weight="bold", color=title_color, va="top")
    ax.text(x + 0.015, y + h - 0.062, body, fontsize=fontsize, color="#1E293B", va="top", linespacing=linespacing)


def draw_table(ax, rows, bbox, col_widths, header_bg="#1A365D", fontsize=8.4, highlight_rows=None, highlight_cells=None):
    x0, y0, total_w, total_h = bbox
    n_rows = len(rows)
    row_h = total_h / n_rows
    w_sum = sum(col_widths)
    norm_widths = [w / w_sum * total_w for w in col_widths]
    highlight_rows = highlight_rows or {}
    highlight_cells = highlight_cells or {}

    for r_idx, row in enumerate(rows):
        cy = y0 + total_h - (r_idx + 1) * row_h
        cx = x0
        for c_idx, val in enumerate(row):
            cw = norm_widths[c_idx]
            if r_idx == 0:
                bg, fg, weight = header_bg, "#FFFFFF", "bold"
            elif (r_idx, c_idx) in highlight_cells:
                bg, fg = highlight_cells[(r_idx, c_idx)]
                weight = "bold"
            elif r_idx in highlight_rows:
                bg, fg, weight = highlight_rows[r_idx], "#1E293B", "bold"
            elif r_idx % 2 == 0:
                bg, fg, weight = "#F8FAFC", "#1E293B", "normal"
            else:
                bg, fg, weight = "#FFFFFF", "#1E293B", "normal"

            rect = patches.Rectangle((cx, cy), cw, row_h, facecolor=bg, edgecolor="#CBD5E1", lw=0.8, zorder=3)
            ax.add_patch(rect)
            ax.text(
                cx + 0.007, cy + row_h / 2, str(val),
                fontsize=fontsize, color=fg, weight=weight, va="center", ha="left", zorder=4
            )
            cx += cw


def main():
    print("Bắt đầu tạo tệp Slide PDF 16:9 (13 slides)...")
    pdf_filename = "slide_thuc_nghiem_cai_tien.pdf"

    with PdfPages(pdf_filename) as pdf:
        # SLIDE 1
        fig, ax = new_slide()
        ax.add_patch(patches.Rectangle((0, 0), 1, 1, facecolor="#0F172A", edgecolor="none"))
        ax.add_patch(patches.FancyBboxPatch((0.25, 0.80), 0.50, 0.055, boxstyle="round,pad=0.01", facecolor="#1E293B", edgecolor="#38BDF8", lw=1.5))
        ax.text(0.5, 0.828, "BÁO CÁO THỰC NGHIỆM • 13 SLIDES • TEXT-ONLY CPU STUDY", fontsize=10.5, weight="bold", color="#38BDF8", ha="center", va="center")
        ax.text(0.5, 0.66, "TÁI LẬP MỘT PHẦN QUY TRÌNH ĐÁNH GIÁ MIC-BENCH\nVÀ ĐỀ XUẤT PHƯƠNG PHÁP PHÂN LOẠI VĂN BẢN C2F-MIC", fontsize=20, weight="bold", color="#FFFFFF", ha="center", va="center", linespacing=1.35)
        ax.text(0.5, 0.52, "Nghiên cứu cải tiến phân loại mâu thuẫn trên đặc trưng văn bản trong điều kiện giới hạn tài nguyên", fontsize=12.0, color="#93C5FD", ha="center", va="center", style="italic")

        ax.add_patch(patches.FancyBboxPatch((0.08, 0.28), 0.84, 0.17, boxstyle="round,pad=0.012", facecolor="#1E293B", edgecolor="#334155", lw=1.2))
        ax.text(0.10, 0.405, "• Bài báo tham chiếu: MIC: Explaining Image–Claim Inconsistencies... (UKP Lab - TU Darmstadt, arXiv: 2609.33441)", fontsize=9.8, color="#E2E8F0", va="center")
        ax.text(0.10, 0.355, "• Phạm vi thực nghiệm: Đánh giá trên toàn bộ 4 tập chuẩn MIC-Bench (N = 8,812) bằng scikit-learn trên CPU", fontsize=9.8, color="#CBD5E1", va="center")
        ax.text(0.10, 0.305, "  (Baseline phẳng 10 lớp, Retrieval nội bộ train-only, và C2F-MIC kèm Ablation Study & kiểm tra 5 seeds).", fontsize=9.8, color="#CBD5E1", va="center")

        ax.add_patch(patches.FancyBboxPatch((0.08, 0.08), 0.84, 0.14, boxstyle="round,pad=0.012", facecolor="#451A03", edgecolor="#F59E0B", lw=1.3))
        ax.text(0.10, 0.15,
                "Tuyên bố phạm vi khoa học: Do hạn chế tài nguyên tính toán (không có 8×GPU MI210 64GB) và thiếu tập ảnh cục bộ,\n"
                "nhóm KHÔNG tái lập quá trình huấn luyện MLLM (Qwen3-VL-4B với SFT & GRPO) của tác giả. Nhóm xây dựng hướng thực nghiệm\n"
                "thay thế dựa trên đặc trưng văn bản (Claim + Observation) nhằm đánh giá năng lực phân loại mâu thuẫn trên MIC-Bench.",
                fontsize=9.4, color="#FEF3C7", va="center", linespacing=1.42)
        pdf.savefig(fig, dpi=150)
        plt.close()

        # SLIDE 2
        fig, ax = new_slide()
        draw_slide_decorations(ax, 2, "BỘ DỮ LIỆU MIC-BENCH, PHÂN CHIA ID/OOD & MÔI TRƯỜNG CPU", "Dataset Splits (N=8,812), Entity/Temporal OOD Split & CPU Execution Environment")

        ax.add_patch(patches.FancyBboxPatch((0.04, 0.09), 0.45, 0.71, boxstyle="round,pad=0.01", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.3))
        ax.text(0.055, 0.775, "Quy Mô MIC-Bench & Định Nghĩa ID / OOD", fontsize=11.0, weight="bold", color="#1A365D", va="top")
        draw_table(
            ax,
            [
                ["Tập dữ liệu", "Số mẫu", "Số cặp", "Năm (Temporal)"],
                ["train.json", "5,122", "2,561", "2010–2017"],
                ["val.json", "888", "444", "2010–2017"],
                ["test_id.json", "1,406", "703", "2018–2021"],
                ["test_ood.json", "1,396", "698", "2018–2021"],
                ["Tổng cộng", "8,812", "4,406", "year_cut = 2018"],
            ],
            bbox=[0.055, 0.45, 0.42, 0.27],
            col_widths=[0.30, 0.20, 0.18, 0.32],
            fontsize=8.5,
            highlight_rows={5: "#EBF8FF"},
        )
        ax.text(0.055, 0.42,
                "• Cặp đối xứng: Mỗi claim có 1 ảnh gốc (CONSISTENT) và 1 ảnh sửa\n"
                "  (INCONSISTENT) thuộc 9 nhóm: clothing, flag, gesture, signage,\n"
                "  architecture, infrastructure, technology, branding, environment.\n"
                "• In-Distribution (ID): 230 thực thể đã xuất hiện trong train\n"
                "  (0 thực thể lạ), nhưng ở ngữ cảnh ảnh mới (2018–2021).\n"
                "• Out-of-Distribution (OOD): 426 thực thể thay thế duy nhất\n"
                "  bị giữ hoàn toàn ngoài tập train (overlap = 0).",
                fontsize=8.8, color="#1E293B", va="top", linespacing=1.40)

        draw_box(
            ax, 0.52, 0.09, 0.44, 0.71,
            "Môi Trường CPU & Kiểm Chứng Toàn Vẹn Dữ Liệu",
            "• Phần cứng & Thư viện:\n"
            "  Windows 11 64-bit (CPU), Python 3.14.7,\n"
            "  scikit-learn 1.9.1, numpy 2.5.3, pandas 3.0.5, scipy.\n\n"
            "• Kiểm tra giao cắt _id giữa các tập:\n"
            "  Kiểm chứng tự động bằng script: số _id trùng giữa\n"
            "  mọi cặp train / val / test_id / test_ood đều bằng 0.\n\n"
            "• Toàn vẹn cặp Original–Edited:\n"
            "  Ảnh gốc và ảnh chỉnh sửa của cùng một claim luôn\n"
            "  nằm trong cùng một tập (exact_pair_match = True).\n\n"
            "• Kiểm chứng ổn định (không chỉ dựa vào seed=42):\n"
            "  Chạy đối chứng 5 seeds (42, 0, 1, 2, 3), lưu đầy đủ\n"
            "  log, JSON kết quả, thời gian train/inference và mã nguồn.",
            facecolor="#EBF8FF", edgecolor="#63B3ED", title_color="#2B6CB0", fontsize=9.0, linespacing=1.38
        )
        pdf.savefig(fig, dpi=150)
        plt.close()

        # SLIDE 3
        fig, ax = new_slide()
        draw_slide_decorations(ax, 3, "QUY CHUẨN 5 THẺ XML & HỆ THỐNG CHỈ SỐ ĐÁNH GIÁ", "Output Schema (Block 1) & Evaluation Metrics Scope / Limitations (Block 2)")

        draw_box(
            ax, 0.04, 0.09, 0.44, 0.71,
            "Khối 1: Schema Đầu Ra 5 Thẻ XML Chuẩn MIC",
            "1. <think>: Tóm tắt các bước suy luận kiểm chứng\n"
            "   (không chấm điểm trực tiếp trong Bảng 2).\n\n"
            "2. <verdict>: Phán quyết nhị phân CONSISTENT / INCONSISTENT.\n\n"
            "3. <type>: Đúng 1 trong 9 nhãn taxonomy nếu INCONSISTENT\n"
            "   (hoặc None nếu là ảnh gốc).\n\n"
            "4. <visual>: Mô tả ngắn gọn thực thể thị giác mâu thuẫn.\n\n"
            "5. <explanation>: Diễn giải lý do mâu thuẫn với ngữ cảnh.\n\n"
            "• Lưu ý thực nghiệm CPU: Tệp .jsonl đạt 100% đúng cú pháp\n"
            "  5 thẻ, nhưng <visual> và <explanation> hiện ở dạng mẫu\n"
            "  chuẩn hóa theo nhãn, chưa sinh mô tả tự do từ ảnh.",
            facecolor="#F8FAFC", edgecolor="#CBD5E1", title_color="#1A365D", fontsize=8.9, linespacing=1.38
        )
        draw_box(
            ax, 0.51, 0.09, 0.45, 0.71,
            "Khối 2: Hệ Thống Chỉ Số & Phạm Vi Đã Triển Khai",
            "• Macro-F1 (Đã đo): (F1_con + F1_inc) / 2 — chỉ số xếp\n"
            "  hạng chính, phản ánh cân bằng hai lớp.\n\n"
            "• Accuracy, Precision & Recall (Inc) (Đã đo): Đo độ chính\n"
            "  xác nhị phân và đánh đổi bỏ sót (FN) / báo nhầm (FP).\n\n"
            "• TypeAcc (Đã đo, theo src/metrics/type_acc.py): Mẫu số\n"
            "  là toàn bộ tập edited (703 ID / 698 OOD); chỉ tính đúng\n"
            "  khi vừa đoán INCONSISTENT vừa đúng edit_type.\n\n"
            "• VisualSim & ExplSim (CHƯA TRIỂN KHAI): Cosine sim\n"
            "  (Qwen3-Embedding) đối chiếu gt_entity_fine / gt_why.\n"
            "  Chưa đo được vì thiếu ảnh và VLM sinh mô tả.\n\n"
            "• R_fmt: Trọng số phần thưởng định dạng (0.10) khi train\n"
            "  GRPO (reward.py), KHÔNG phải chỉ số đánh giá chính.",
            facecolor="#EBF8FF", edgecolor="#63B3ED", title_color="#2B6CB0", fontsize=8.8, linespacing=1.35
        )
        pdf.savefig(fig, dpi=150)
        plt.close()

        # SLIDE 4
        fig, ax = new_slide()
        draw_slide_decorations(ax, 4, "TIỀN XỬ LÝ, NGUỒN OBSERVATION & KIỂM SOÁT RÒ RỈ NHÃN", "Observation Provenance, Enhanced Sanitization & 100-Record OOD Leakage Audit")

        draw_table(
            ax,
            [
                ["Trường dữ liệu", "Dùng?", "Nguồn gốc & Biện pháp kiểm soát"],
                ["claim", "Có", "Tuyên bố văn bản đầu vào gốc."],
                ["Observation / Region", "Có ĐK", "Trích từ cot_response (Teacher GPT-5.5); lọc từ đánh giá."],
                ["Assessment:", "Không", "Loại bỏ 100% vì chứa kết luận CONSISTENT/INCONSISTENT."],
                ["<verdict>, <type>, edit_type", "Không", "Nhãn đích, loại bỏ hoàn toàn khỏi đặc trưng."],
                ["gt_entity_fine, gt_why_...", "Không", "Đích đánh giá tham chiếu; không dùng cho test."],
            ],
            bbox=[0.04, 0.40, 0.49, 0.39],
            col_widths=[0.29, 0.11, 0.60],
            fontsize=8.2,
            highlight_cells={(1, 1): ("#F0FFF4", "#22543D"), (2, 1): ("#FFFAF0", "#9C4221"),
                             (3, 1): ("#FFF5F5", "#9B2C2C"), (4, 1): ("#FFF5F5", "#9B2C2C"), (5, 1): ("#FFF5F5", "#9B2C2C")},
        )

        draw_box(
            ax, 0.04, 0.09, 0.49, 0.28,
            "Minh Bạch Rủi Ro Rò Rỉ Gián Tiếp (Residual Risk)",
            "• Vì cot_response được tác giả sinh với nhãn tham chiếu (dataset.py),\n"
            "  sau lọc từ đánh giá vẫn còn sai khác cấu trúc gián tiếp trên OOD:\n"
            "  số bước TB (Orig 4.95 vs. Edit 4.43), độ dài sạch (822.5 vs. 633.7).\n"
            "• Kiểm chứng Claim-only: Chỉ dùng claim đạt 33.33% Macro-F1.",
            facecolor="#FFFAF0", edgecolor="#F6AD55", title_color="#9C4221", fontsize=8.6, linespacing=1.38
        )

        draw_box(
            ax, 0.55, 0.09, 0.41, 0.70,
            "Làm Sạch Nâng Cao & Audit 100 Mẫu OOD",
            "• Bộ lọc nâng cao (EVAL_WORDS_RE):\n"
            "  Gỡ ngoặc [...] và xóa toàn bộ từ khóa đánh giá:\n"
            "  consistent, match, fit, align, contradict, conflict,\n"
            "  plausible, claim, discrepancy, anachronism, unaltered...\n\n"
            "• Kiểm toán 100 bản ghi đầu của test_ood:\n"
            "  Số bản ghi dính từ đánh giá giảm từ 60/100 → 0/100.\n\n"
            "• Ví dụ trước/sau tiền xử lý (OOD):\n"
            "  Raw: Observation: [An older man in a dark overcoat...]\n"
            "  Clean: An older man in a dark overcoat... (đã tách\n"
            "  khỏi Assessment và gỡ hoàn toàn từ đánh giá/nhãn).\n\n"
            "• Độc lập tập test: Mọi TfidfVectorizer & Kho tri thức\n"
            "  chỉ fit duy nhất trên train.json.",
            facecolor="#EBF8FF", edgecolor="#63B3ED", title_color="#2B6CB0", fontsize=8.9, linespacing=1.38
        )
        pdf.savefig(fig, dpi=150)
        plt.close()

        # SLIDE 5
        fig, ax = new_slide()
        draw_slide_decorations(ax, 5, "MÔ HÌNH CƠ SỞ (BASELINE): PIPELINE & KẾT QUẢ ID / OOD", "Flat 10-Way Text Baseline (run_local_experiment.py • Train: 4.37s, Infer: 1.48s)")

        draw_box(
            ax, 0.04, 0.34, 0.43, 0.46,
            "Pipeline & Tham Số Baseline Phẳng 10 Lớp",
            "• Đầu vào sạch: claim + Observation sạch\n"
            "  (0 Assessment, 0 thẻ XML, 0 từ khóa đánh giá).\n\n"
            "• Vector hóa: TfidfVectorizer(max_features=8000,\n"
            "  ngram_range=(1,1)), chỉ fit trên train.json (5,122 mẫu).\n\n"
            "• Phân loại phẳng 10 lớp: LogisticRegression(max_iter=1000,\n"
            "  random_state=42) đoán thẳng CONSISTENT + 9 edit_type.\n\n"
            "• Thời gian CPU: Train 4.37s | Infer (ID+OOD) 1.48s.",
            facecolor="#F8FAFC", edgecolor="#CBD5E1", title_color="#1A365D", fontsize=8.9, linespacing=1.36
        )
        draw_box(
            ax, 0.04, 0.09, 0.43, 0.22,
            "Nguyên Nhân Thiên Lệch Nhãn",
            "Lớp CONSISTENT chiếm 50% dữ liệu còn mỗi lớp lỗi chỉ\n"
            "~5.5%, khiến mô hình phẳng ưu tiên đoán CONSISTENT\n"
            "và bỏ sót nặng (280 ca trên test_id, 383 ca trên test_ood).",
            facecolor="#FFF5F5", edgecolor="#FC8181", title_color="#9B2C2C", fontsize=8.8, linespacing=1.38
        )

        ax.text(0.50, 0.78, "Kết Quả Thực Nghiệm Baseline (test_id & test_ood)", fontsize=11.2, weight="bold", color="#1A365D", va="top")
        draw_table(
            ax,
            [
                ["Thực tế \\ Dự đoán (test_id)", "CONSISTENT", "INCONSISTENT"],
                ["CONSISTENT (703)", "TN = 700", "FP = 3"],
                ["INCONSISTENT (703)", "FN = 280 (Bỏ sót)", "TP = 423"],
            ],
            bbox=[0.50, 0.51, 0.46, 0.23],
            col_widths=[0.44, 0.28, 0.28],
            fontsize=8.9,
            highlight_cells={(1, 1): ("#C6F6D5", "#22543D"), (2, 1): ("#FED7D7", "#9B2C2C"), (2, 2): ("#C6F6D5", "#22543D")},
        )
        draw_table(
            ax,
            [
                ["Chỉ số đánh giá", "test_id (N=1,406)", "test_ood (N=1,396)"],
                ["Macro-F1", "79.06%", "70.07%"],
                ["Accuracy", "79.87%", "72.28%"],
                ["Precision / Recall (Inc)", "99.30% / 60.17%", "98.75% / 45.13%"],
                ["TypeAcc (Official)", "56.90%", "40.97%"],
                ["Confusion (TN/FP/FN/TP)", "700 / 3 / 280 / 423", "694 / 4 / 383 / 315"],
            ],
            bbox=[0.50, 0.10, 0.46, 0.37],
            col_widths=[0.38, 0.31, 0.31],
            fontsize=8.6,
        )
        pdf.savefig(fig, dpi=150)
        plt.close()

        # SLIDE 6
        fig, ax = new_slide()
        draw_slide_decorations(ax, 6, "HƯỚNG 1: RETRIEVAL-BASED CLASSIFICATION (KHO TRI THỨC NỘI BỘ)", "Train-Only Internal Knowledge Retrieval (run_author_rag_experiment.py • Top-1 / Top-3 / Top-5)")

        ax.add_patch(patches.FancyBboxPatch((0.04, 0.09), 0.44, 0.71, boxstyle="round,pad=0.01", facecolor="#EBF8FF", edgecolor="#63B3ED", lw=1.3))
        ax.text(0.055, 0.775, "Phân Biệt Kho Nội Bộ vs. Đề Xuất Tác Giả", fontsize=11.0, weight="bold", color="#2B6CB0", va="top")
        draw_table(
            ax,
            [
                ["Tiêu chí", "Mô hình nhóm", "Mục 8 bài báo"],
                ["Nguồn KB", "2,561 mục train.json", "Ngoài (Wikipedia)"],
                ["Truy xuất", "TF-IDF cosine (1–2g)", "External evidence"],
                ["Vai trò", "Tìm ca tương tự", "Tri thức thế giới ngoài"],
            ],
            bbox=[0.055, 0.47, 0.41, 0.25],
            col_widths=[0.22, 0.39, 0.39],
            fontsize=8.3,
        )
        ax.text(0.055, 0.43,
                "• Độc lập tập kiểm thử: Chỉ lập chỉ mục train.json (0% val/test).\n"
                "• Đặc trưng: Nối claim + obs + [KB] retrieved kèm 4 đặc trưng\n"
                "  cosine + LogisticRegression(C=2.0, class_weight='balanced').\n"
                "• Cosine trung bình: Claim–KB = 0.2051 (ID) / 0.2004 (OOD);\n"
                "  Obs–KB = 0.0524 (ID) / 0.0560 (OOD).",
                fontsize=8.7, color="#1E293B", va="top", linespacing=1.42)

        ax.add_patch(patches.FancyBboxPatch((0.505, 0.09), 0.455, 0.71, boxstyle="round,pad=0.01", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.3))
        ax.text(0.52, 0.775, "Thử Nghiệm Top-k (k = 1, 3, 5) & Đánh Đổi", fontsize=11.0, weight="bold", color="#1A365D", va="top")
        draw_table(
            ax,
            [
                ["Top-k", "ID F1/Rec/TA", "ID FP/FN", "OOD F1/Rec/TA", "OOD FP/FN"],
                ["Top-1", "92.7/96.4/84.5", "78 / 25", "90.9/92.4/72.8", "74 / 53"],
                ["Top-3", "90.2/96.2/78.2", "110 / 27", "88.9/93.7/66.9", "111 / 44"],
                ["Top-5", "89.1/96.4/73.7", "128 / 25", "86.8/93.4/61.2", "138 / 46"],
            ],
            bbox=[0.52, 0.46, 0.425, 0.26],
            col_widths=[0.13, 0.28, 0.15, 0.29, 0.15],
            fontsize=7.9,
            highlight_rows={1: "#F0FFF4"},
        )
        ax.text(0.52, 0.42,
                "• Top-1 tối ưu: Giảm mạnh bỏ sót FN so với Baseline (ID: 280→25,\n"
                "  Recall vọt lên 96.44%; OOD: 383→53, Recall 92.41%).\n\n"
                "• Khi tăng k = 3, 5: Nối thêm mô tả KB kém liên quan gây nhiễu\n"
                "  bộ phân loại phẳng, làm báo nhầm FP tăng vọt (ID: 78→128;\n"
                "  OOD: 74→138) và kéo TypeAcc giảm mạnh.",
                fontsize=8.8, color="#1E293B", va="top", linespacing=1.42)
        pdf.savefig(fig, dpi=150)
        plt.close()

        # SLIDE 7
        fig, ax = new_slide()
        draw_slide_decorations(ax, 7, "HƯỚNG 2: KIẾN TRÚC PHÂN LOẠI VĂN BẢN C2F-MIC", "Two-Stage Coarse-to-Fine Text Classification + Validation Threshold Calibration")

        draw_box(
            ax, 0.04, 0.22, 0.29, 0.58,
            "1. Coarse Binary (Stage 1)",
            "• TF-IDF tách 3 kênh (1–2g):\n"
            "  Claim (12k), Obs (20k),\n"
            "  Region (5k) — đều là text CoT,\n"
            "  không phải tọa độ ROI ảnh.\n\n"
            "• 5 đặc trưng Cosine Alignment:\n"
            "  1) cos(Claim, Obs_concat)\n"
            "  2–5) min, mean, max, std của\n"
            "       cos(Claim, Obs_i) từng bước.\n\n"
            "• LinearSVC(C=0.5, balanced).",
            facecolor="#EBF8FF", edgecolor="#63B3ED", title_color="#2B6CB0", fontsize=8.6, linespacing=1.34
        )
        draw_box(
            ax, 0.355, 0.22, 0.29, 0.58,
            "2. Hiệu Chuẩn Ngưỡng (τ)",
            "• Platt Scaling (Sigmoid):\n"
            "  CalibratedClassifierCV với\n"
            "  StratifiedKFold(3, shuffle=True)\n"
            "  và method='sigmoid' trên train.\n\n"
            "• Quét lưới trên val.json (N=888):\n"
            "  31 mốc τ ∈ [0.35, 0.65] (0.01)\n"
            "  tối ưu Macro-F1.\n\n"
            "• Chọn τ = 0.570 (val F1 = 95.04%).\n"
            "  test_id/ood không dùng tuning.",
            facecolor="#FFFAF0", edgecolor="#F6AD55", title_color="#9C4221", fontsize=8.6, linespacing=1.34
        )
        draw_box(
            ax, 0.67, 0.22, 0.29, 0.58,
            "3. Fine 9-Way Router (Stage 2)",
            "• Tách khỏi lớp CONSISTENT:\n"
            "  Huấn luyện riêng trên 2,561 mẫu\n"
            "  Edited của train.json.\n\n"
            "• Đặc trưng (Obs + Region):\n"
            "  Word TF-IDF (1–2g, 20k) +\n"
            "  Char-wb TF-IDF (3–5g, 20k)\n"
            "  bắt tên riêng & chữ ngoại lai.\n\n"
            "• LinearSVC(C=0.8, balanced)\n"
            "  cân bằng 9 lớp taxonomy.",
            facecolor="#F0FFF4", edgecolor="#68D391", title_color="#22543D", fontsize=8.6, linespacing=1.34
        )
        ax.add_patch(patches.FancyBboxPatch((0.04, 0.09), 0.92, 0.09, boxstyle="round,pad=0.01", facecolor="#FEF3C7", edgecolor="#F59E0B", lw=1.2))
        ax.text(0.055, 0.135,
                "Quy trình suy luận: Nếu P(INCONSISTENT) < 0.570 → CONSISTENT; nếu ≥ 0.570 → chuyển sang Fine 9-Way Router định tuyến 1/9 edit_type.\n"
                "Thời gian thực thi CPU (seed=42): Train 68.02s | Inference (ID + OOD, N=2,802) 33.45s.",
                fontsize=9.0, color="#78350F", va="center", linespacing=1.35)
        pdf.savefig(fig, dpi=150)
        plt.close()

        # SLIDE 8
        fig, ax = new_slide()
        draw_slide_decorations(ax, 8, "ABLATION STUDY & KIỂM TRA ỔN ĐỊNH ĐA SEED (5 SEEDS)", "Component-wise Contribution (Model A → B → C → D) & Multi-Seed Stability Check")

        draw_table(
            ax,
            [
                ["Phiên bản", "ID F1/Rec/FP/FN", "OOD F1/Rec/FP/FN", "TypeAcc (ID/OOD)"],
                ["A: Binary (τ=0.50)", "95.59 / 96.02 / 34/28", "94.56 / 94.13 / 35/41", "—"],
                ["B: +5 Cosine (τ=0.50)", "95.52 / 96.02 / 35/28", "94.41 / 94.13 / 37/41", "—"],
                ["C: +Calib (τ=0.57)", "95.31 / 94.74 / 29/37", "94.13 / 92.84 / 32/50", "—"],
                ["D: Full C2F-MIC", "95.31 / 94.74 / 29/37", "94.13 / 92.84 / 32/50", "87.06% / 79.80%"],
            ],
            bbox=[0.04, 0.52, 0.50, 0.28],
            col_widths=[0.27, 0.27, 0.27, 0.19],
            fontsize=7.6,
            highlight_rows={4: "#F0FFF4"},
        )
        draw_box(
            ax, 0.04, 0.21, 0.50, 0.28,
            "Phát Hiện Thực Nghiệm Trung Thực Từ Ablation",
            "• Đóng góp chính (A & D): Tách nhị phân (A) nâng F1 79.06% → 95.59%\n"
            "  (ID) và 70.07% → 94.56% (OOD); 9-way Router đạt TypeAcc 87.06%/79.80%.\n"
            "• 5 Cosine TF-IDF (B) không cải thiện (-0.07% đến -0.15%): cosine từ\n"
            "  vựng chưa đo được đối chiếu ngữ nghĩa sâu Claim–Observation.\n"
            "• Calib τ=0.57 (C) giảm FP (35→29 ID, 37→32 OOD) nhưng tăng nhẹ FN\n"
            "  do lệch phân bố thời gian val (2010–17) → test (2018–21).",
            facecolor="#EBF8FF", edgecolor="#63B3ED", title_color="#2B6CB0", fontsize=8.2, linespacing=1.34
        )
        ax.add_patch(patches.FancyBboxPatch((0.04, 0.09), 0.50, 0.09, boxstyle="round,pad=0.01", facecolor="#F0FFF4", edgecolor="#68D391", lw=1.2))
        ax.text(0.055, 0.135,
                "Kiểm chứng 5 seeds (42, 0, 1, 2, 3): ID Macro-F1 = 95.23 ± 0.08% (TypeAcc 86.86 ± 0.25%)\n"
                "OOD Macro-F1 = 94.00 ± 0.20% (TypeAcc 79.40 ± 0.51%) — dao động nhỏ, ổn định.",
                fontsize=8.2, color="#22543D", weight="bold", va="center", linespacing=1.35)

        p_abl = Path("results/scored/ablation_c2f_mic.png")
        if p_abl.exists():
            ax_img = fig.add_axes([0.555, 0.12, 0.42, 0.67])
            ax_img.imshow(mpimg.imread(str(p_abl)))
            ax_img.axis("off")
        pdf.savefig(fig, dpi=150)
        plt.close()

        # SLIDE 9
        fig, ax = new_slide()
        draw_slide_decorations(ax, 9, "TỔNG HỢP SO SÁNH 3 MÔ HÌNH TRÊN CPU (ID & OOD)", "Baseline vs. Retrieval (Train-only KB) vs. C2F-MIC on Full test_id & test_ood")

        draw_table(
            ax,
            [
                ["Chỉ số (ID & OOD)", "Baseline", "Retrieval (Top-1)", "C2F-MIC"],
                ["ID Macro-F1", "79.06%", "92.66%", "95.31%"],
                ["ID TypeAcc", "56.90%", "84.50%", "87.06%"],
                ["ID Accuracy", "79.87%", "92.67%", "95.31%"],
                ["ID Recall (Inc)", "60.17%", "96.44%", "94.74%"],
                ["ID FP / FN", "3 / 280", "78 / 25", "29 / 37"],
                ["OOD Macro-F1", "70.07%", "90.90%", "94.13%"],
                ["OOD TypeAcc", "40.97%", "72.78%", "79.80%"],
                ["OOD Accuracy", "72.28%", "90.90%", "94.13%"],
                ["OOD Recall (Inc)", "45.13%", "92.41%", "92.84%"],
                ["OOD FP / FN", "4 / 383", "74 / 53", "32 / 50"],
            ],
            bbox=[0.04, 0.29, 0.47, 0.51],
            col_widths=[0.33, 0.20, 0.26, 0.21],
            fontsize=8.3,
            highlight_cells={
                (1, 3): ("#F0FFF4", "#22543D"), (2, 3): ("#F0FFF4", "#22543D"), (3, 3): ("#F0FFF4", "#22543D"),
                (4, 2): ("#EBF8FF", "#2B6CB0"), (6, 3): ("#F0FFF4", "#22543D"), (7, 3): ("#F0FFF4", "#22543D"),
                (8, 3): ("#F0FFF4", "#22543D"), (9, 3): ("#F0FFF4", "#22543D"),
            },
        )
        draw_box(
            ax, 0.04, 0.09, 0.47, 0.18,
            "Kết Luận Đánh Đổi Retrieval vs. C2F-MIC",
            "Không nói C2F-MIC tốt hơn Retrieval ở mọi chỉ số: C2F-MIC dẫn đầu\n"
            "Macro-F1, TypeAcc, OOD Recall và ít báo nhầm (FP: 29 vs. 78 ID);\n"
            "Retrieval giữ lợi thế Recall ID cao hơn (96.44%) và FN ID thấp hơn (25).",
            facecolor="#EBF8FF", edgecolor="#63B3ED", title_color="#2B6CB0", fontsize=8.3, linespacing=1.35
        )
        p_bar = Path("results/scored/comparison_metrics_barchart.png")
        if p_bar.exists():
            ax_img = fig.add_axes([0.525, 0.12, 0.45, 0.68])
            ax_img.imshow(mpimg.imread(str(p_bar)))
            ax_img.axis("off")
        pdf.savefig(fig, dpi=150)
        plt.close()

        # SLIDE 10
        fig, ax = new_slide()
        draw_slide_decorations(ax, 10, "ĐỐI CHIẾU THAM CHIẾU VỚI MIC GỐC (KHÁC ĐẦU VÀO & KIẾN TRÚC)", "Reference Comparison: Multimodal VLM (Image + Claim, GPU) vs. Text-Only Proxy (CPU)")

        draw_table(
            ax,
            [
                ["Hệ thống / Cấu hình", "Đầu vào", "ID F1 / TypeAcc", "OOD F1 / TypeAcc"],
                ["Tác giả: Zero-shot CoT (4B)", "Ảnh + Claim", "58.90% / 19.06%", "59.44% / 19.63%"],
                ["Tác giả: SFT (Qwen3-VL-4B)", "Ảnh + Claim", "90.21% / 86.77%", "86.15% / 74.50%"],
                ["Tác giả: MIC Full (SFT+GRPO)", "Ảnh + Claim", "94.88% / 89.76%", "90.26% / 78.65%"],
                ["Nhóm (CPU): Baseline 10-way", "Text Proxy", "79.06% / 56.90%", "70.07% / 40.97%"],
                ["Nhóm (CPU): Retrieval Top-1", "Text+Train KB", "92.66% / 84.50%", "90.90% / 72.78%"],
                ["Nhóm (CPU): C2F-MIC", "Text Proxy", "95.31% / 87.06%", "94.13% / 79.80%"],
            ],
            bbox=[0.04, 0.36, 0.48, 0.43],
            col_widths=[0.37, 0.17, 0.23, 0.23],
            fontsize=8.0,
            highlight_rows={3: "#EBF8FF", 6: "#F0FFF4"},
        )
        draw_box(
            ax, 0.04, 0.09, 0.48, 0.24,
            "Nguyên Tắc Đối Chiếu Khoa Học (Sửa Theo Góp Ý)",
            "Số liệu bài báo (Bảng 2 & 15) là mốc tham chiếu đa phương thức.\n"
            "KHÔNG khẳng định C2F-MIC 'vượt' MIC gốc, vì VLM của tác giả\n"
            "suy luận trực tiếp trên ảnh thô (chịu nhiễu thị giác), còn mô hình\n"
            "CPU sử dụng văn bản Observation trích từ cot_response.",
            facecolor="#FEF3C7", edgecolor="#F59E0B", title_color="#92400E", fontsize=8.6, linespacing=1.38
        )
        p_auth = Path("results/scored/comparison_author_vs_group.png")
        if p_auth.exists():
            ax_img = fig.add_axes([0.535, 0.12, 0.44, 0.68])
            ax_img.imshow(mpimg.imread(str(p_auth)))
            ax_img.axis("off")
        pdf.savefig(fig, dpi=150)
        plt.close()

        # SLIDE 11
        fig, ax = new_slide()
        draw_slide_decorations(ax, 11, "CHUYỂN DỊCH MA TRẬN NHẦM LẪN 2×2 (BASELINE VS. C2F-MIC)", "Binary Verdict Trade-off Analysis on Full test_id (N=1,406) & test_ood (N=1,396)")

        p_cm = Path("results/scored/comparison_confusion_matrices.png")
        if p_cm.exists():
            ax_img = fig.add_axes([0.03, 0.09, 0.50, 0.70])
            ax_img.imshow(mpimg.imread(str(p_cm)))
            ax_img.axis("off")

        draw_box(
            ax, 0.55, 0.09, 0.41, 0.71,
            "Phân Tích Chuyển Dịch & Đánh Đổi FP / FN",
            "1. Giảm mạnh số mâu thuẫn bị bỏ sót (FN):\n"
            "   • test_id: FN giảm 280 → 37 (-86.8%); TP tăng\n"
            "     423 → 666 (Recall: 60.17% → 94.74%).\n"
            "   • test_ood: FN giảm 383 → 50 (-86.9%); TP tăng\n"
            "     315 → 648 (Recall: 45.13% → 92.84%).\n\n"
            "2. Chấp nhận tăng cảnh báo nhầm (FP) có kiểm soát:\n"
            "   • Trên test_id, FP tăng 3 → 29 (+26 ca): tỷ lệ sai\n"
            "     trong nhóm CONSISTENT tăng 0.43% → 4.13%,\n"
            "     Specificity giảm từ 99.57% → 95.87%.\n"
            "   • Trên test_ood, FP tăng 4 → 32 (Spec: 99.43% → 95.42%).\n\n"
            "3. Cân bằng tương đối tốt giữa hai lớp:\n"
            "   • test_id: F1_con = 95.33%, F1_inc = 95.28% (F1 = 95.31%).\n"
            "   • test_ood: F1_con = 94.20%, F1_inc = 94.05% (F1 = 94.13%).",
            facecolor="#F8FAFC", edgecolor="#CBD5E1", title_color="#1A365D", fontsize=8.6, linespacing=1.35
        )
        pdf.savefig(fig, dpi=150)
        plt.close()

        # SLIDE 12
        fig, ax = new_slide()
        draw_slide_decorations(ax, 12, "MA TRẬN 9×9 & PHÂN TÍCH LỖI ĐỊNH TÍNH CỦA C2F-MIC", "9-Class Confusion Matrix, Per-Class F1/Recall & Real Text-Only Qualitative Cases")

        p_9x9 = Path("results/scored/confusion_matrix_9x9.png")
        if p_9x9.exists():
            ax_img = fig.add_axes([0.04, 0.41, 0.92, 0.39])
            ax_img.imshow(mpimg.imread(str(p_9x9)))
            ax_img.axis("off")

        draw_box(
            ax, 0.04, 0.08, 0.44, 0.31,
            "Hiệu Năng 9 Lớp & Cặp Hay Nhầm Lẫn",
            "• Mạnh nhất (Router F1): gesture (98.09% ID / 94.12% OOD),\n"
            "  architecture (97.56% / 92.50%), environment (96.93% / 91.82%).\n"
            "• Yếu nhất: technology (76.36% / 71.83%), signage (85.54% / 71.86%).\n"
            "• Cặp nhầm nhiều trên OOD: signage ↔ branding (14 ca: 8+6),\n"
            "  signage → flag (6), signage → infra (6), technology → signage (5).\n"
            "• Trên ID: technology → clothing (8 ca).",
            facecolor="#F8FAFC", edgecolor="#CBD5E1", title_color="#1A365D", fontsize=8.2, linespacing=1.34
        )
        draw_box(
            ax, 0.50, 0.08, 0.46, 0.31,
            "4 Ví Dụ Thực Tế Của C2F-MIC (Phân Tích Văn Bản)",
            "• [TP Đúng - OOD] a66d94b3__edited: Claim lễ nhậm chức NYC vs.\n"
            "  Obs 'heads bowed, palms pressed' → đúng INCONSISTENT (gesture).\n"
            "• [FN Bỏ sót - OOD] 746e1337__edited (flag): Obs chỉ mô tả bục\n"
            "  phát biểu & chữ Hungary, thiếu từ khóa cờ → đoán CONSISTENT.\n"
            "• [FP Nhầm - OOD] 5acbeb71__original: Obs mô tả dày đặc quân phục\n"
            "  ('ribbons, badges, insignia') → đoán nhầm INCONSISTENT (clothing).\n"
            "• [Nhầm loại - OOD] f1d994ea__edited (technology → branding):\n"
            "  Obs có bảng chữ 'CANADA EGYPT BUSINESS COUNCIL' kéo về branding.",
            facecolor="#EBF8FF", edgecolor="#63B3ED", title_color="#2B6CB0", fontsize=8.0, linespacing=1.32
        )
        pdf.savefig(fig, dpi=150)
        plt.close()

        # SLIDE 13
        fig, ax = new_slide()
        draw_slide_decorations(ax, 13, "KẾT LUẬN, GIỚI HẠN, CHỨNG CỨ TÁI LẬP & HƯỚNG PHÁT TRIỂN", "Validated Findings, Honest Limitations, Reproducibility Artifacts & Future Roadmap")

        draw_box(
            ax, 0.04, 0.09, 0.44, 0.71,
            "Kết Quả Đạt Được & Chứng Cứ Tái Lập",
            "• Thực nghiệm hoàn chỉnh trên CPU:\n"
            "  Đánh giá trên toàn bộ 4 tập (N = 8,812), đảm bảo toàn\n"
            "  vẹn cặp và tách rạch ròi train/val (2010–17) với test\n"
            "  (2018–21, 426 thực thể OOD mới hoàn toàn).\n\n"
            "• Hiệu quả phân loại văn bản:\n"
            "  C2F-MIC đạt Macro-F1 = 95.31%, TypeAcc = 87.06% (ID)\n"
            "  và 94.13% / 79.80% (OOD), giải thích qua Ablation A→D.\n\n"
            "• Chứng cứ kiểm chứng (không chỉ dựa vào seed=42):\n"
            "  Lưu đầy đủ mã nguồn (run_*.py), 5-seed summary\n"
            "  (std ≤ 0.20% Macro-F1), leakage_audit.json, ma trận\n"
            "  9×9 và các tệp dự đoán .jsonl.",
            facecolor="#F0FFF4", edgecolor="#68D391", title_color="#22543D", fontsize=8.9, linespacing=1.36
        )
        draw_box(
            ax, 0.52, 0.09, 0.44, 0.71,
            "Giới Hạn Minh Bạch & Hướng Phát Triển",
            "• Chưa xử lý ảnh & VLM:\n"
            "  Hệ thống là text-only proxy dùng Observation trích từ\n"
            "  cot_response (còn thiên lệch chọn chi tiết từ teacher),\n"
            "  chưa tái lập năng lực nhìn ảnh của Qwen3-VL-4B.\n\n"
            "• Chưa đánh giá đầu ra thị giác & giải thích:\n"
            "  Chưa đo được VisualSim và ExplSim; thẻ <visual> và\n"
            "  <explanation> mới ở dạng mẫu quy tắc.\n\n"
            "• Hướng tiếp theo khi có ảnh & GPU:\n"
            "  1) Tải ảnh từ editing_prompts.json, dùng VLM trích xuất\n"
            "     bằng chứng thị giác độc lập;\n"
            "  2) Tích hợp RAG tri thức ngoài (Wikipedia, Mục 8);\n"
            "  3) Đánh giá đủ Macro-F1, TypeAcc, VisualSim, ExplSim.",
            facecolor="#FFFAF0", edgecolor="#F6AD55", title_color="#9C4221", fontsize=8.9, linespacing=1.36
        )
        pdf.savefig(fig, dpi=150)
        plt.close()

    print(f"Xuất file Slide PDF 16:9 thành công: {pdf_filename} ({os.path.getsize(pdf_filename)} bytes)")


if __name__ == "__main__":
    main()
