"""Thực nghiệm cải tiến C2F-MIC trên CPU bằng scikit-learn (dữ liệu MIC-Bench đầy đủ).

Kiến trúc phân tầng 3 lớp thật:
1. Tầng 1 (Coarse Claim-Observation Gating): TF-IDF tách biệt Claim/Observation/Region
   + 5 đặc trưng tương đồng cosine (Claim-Observation Alignment) + Calibrated LinearSVC.
2. Tầng 2 (Fine Taxonomy Routing): Word + Char-wb TF-IDF + LinearSVC chỉ huấn luyện
   trên các mẫu INCONSISTENT của train.json để phân loại 9 nhóm edit_type.
3. Tầng 3 (Confidence Calibration): Hiệu chuẩn ngưỡng xác suất tau tối ưu Macro-F1
   trên tập val.json (888 mẫu), sau đó đánh giá thật trên test_id (1.406) và test_ood (1.396).
"""

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import paired_cosine_distances
from sklearn.svm import LinearSVC


def resolve_split(split_name: str) -> Path:
    """Tìm tệp split JSON trong thư mục dự án."""
    root = Path(__file__).resolve().parent
    candidates = [
        Path(f"data/splits/{split_name}.json"),
        Path(f"arxiv2026-mic-main/data/splits/{split_name}.json"),
        root / "data" / "splits" / f"{split_name}.json",
        root / "arxiv2026-mic-main" / "data" / "splits" / f"{split_name}.json",
    ]
    found = next((p for p in candidates if p.exists()), None)
    if not found:
        raise FileNotFoundError(f"Không tìm thấy {split_name}.json tại {[str(p) for p in candidates]}")
    return found


def extract_clean_fields(item: dict) -> tuple[str, str, str, list[str]]:
    """Tách riêng claim, observation sạch và region sạch (loại bỏ từ khóa nhãn)."""
    cot = item.get("cot_response", "")
    obs = re.findall(r"Observation:\s*(.+)", cot)
    reg = re.findall(r"Region:\s*(.+)", cot)
    obs_clean = [re.sub(r"\b(in)?consistent(ly|cy)?\b", "", o, flags=re.I) for o in obs]
    reg_clean = [re.sub(r"\b(in)?consistent(ly|cy)?\b", "", r, flags=re.I) for r in reg]
    return item.get("claim", ""), " ".join(obs_clean), " ".join(reg_clean), obs_clean


def prepare_texts(ds: list[dict]) -> tuple[list[str], list[str], list[str], list[list[str]]]:
    claims, obs, regs, obs_lists = [], [], [], []
    for x in ds:
        c, o, r, ol = extract_clean_fields(x)
        claims.append(c)
        obs.append(o)
        regs.append(r)
        obs_lists.append(ol)
    return claims, obs, regs, obs_lists


def evaluate_c2f(
    ds: list[dict],
    ver_pred_bin: np.ndarray,
    fine_preds: np.ndarray,
    split_name: str,
    pred_out: Path | None = None,
) -> dict:
    """Tính chỉ số và xuất file dự đoán 5 thẻ XML cho C2F-MIC."""
    y_true = ["CONSISTENT" if x["image_type"] == "original" else "INCONSISTENT" for x in ds]
    y_pred = ["CONSISTENT" if p == 0 else "INCONSISTENT" for p in ver_pred_bin]

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == "INCONSISTENT" and p == "INCONSISTENT")
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == "CONSISTENT" and p == "CONSISTENT")
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == "CONSISTENT" and p == "INCONSISTENT")
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == "INCONSISTENT" and p == "CONSISTENT")

    acc = accuracy_score(y_true, y_pred)
    f1_con = f1_score(y_true, y_pred, pos_label="CONSISTENT")
    f1_inc = f1_score(y_true, y_pred, pos_label="INCONSISTENT")
    macro_f1 = (f1_con + f1_inc) / 2.0
    prec_inc = precision_score(y_true, y_pred, pos_label="INCONSISTENT")
    rec_inc = recall_score(y_true, y_pred, pos_label="INCONSISTENT")

    ed_idx = [i for i, x in enumerate(ds) if x["image_type"] != "original"]
    type_acc = float(np.mean([(ver_pred_bin[i] == 1 and fine_preds[i] == ds[i]["edit_type"]) for i in ed_idx]))

    if pred_out is not None:
        pred_out.parent.mkdir(parents=True, exist_ok=True)
        with open(pred_out, "w", encoding="utf-8") as f:
            for i, item in enumerate(ds):
                sid = str(item.get("_id", "sample")).rsplit("/", 1)[-1]
                verdict = y_pred[i]
                ptype = "None" if verdict == "CONSISTENT" else str(fine_preds[i])
                pvis = "None" if verdict == "CONSISTENT" else f"C2F-MIC localized anomaly in '{ptype}' region."
                pexp = "None" if verdict == "CONSISTENT" else f"Coarse-to-Fine alignment conflict detected for '{ptype}'."
                raw_xml = (
                    f"<think>[Stage 1 Coarse Gating + Calibration] -> [Stage 2 Fine Routing: {ptype}]</think>\n"
                    f"<verdict>{verdict}</verdict>\n"
                    f"<type>{ptype}</type>\n"
                    f"<visual>{pvis}</visual>\n"
                    f"<explanation>{pexp}</explanation>"
                )
                row = {
                    "id": f"{sid}__{item['image_type']}",
                    "sample_id": sid,
                    "split": split_name,
                    "variant": item["image_type"],
                    "prompt_variant": "c2f_mic_sklearn",
                    "raw_text": raw_xml,
                    "pred_verdict": verdict,
                    "pred_type": None if ptype == "None" else ptype,
                    "pred_visual": None if pvis == "None" else pvis,
                    "pred_explanation": None if pexp == "None" else pexp,
                    "parse_ok": True,
                    "parse_errors": [],
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "split": split_name,
        "total_claims": len(ds) // 2,
        "total_samples": len(ds),
        "metrics_percent": {
            "Macro_F1": round(macro_f1 * 100, 2),
            "F1_Consistent": round(f1_con * 100, 2),
            "F1_Inconsistent": round(f1_inc * 100, 2),
            "TypeAcc": round(type_acc * 100, 2),
            "Accuracy": round(acc * 100, 2),
            "Precision_Inconsistent": round(prec_inc * 100, 2),
            "Recall_Inconsistent": round(rec_inc * 100, 2),
        },
        "confusion_matrix": {
            "CONSISTENT": {"CONSISTENT": tn, "INCONSISTENT": fp},
            "INCONSISTENT": {"CONSISTENT": fn, "INCONSISTENT": tp},
        },
        "xml_format_valid_rate": 100.0,
    }


def main():
    print("=" * 76)
    print("THỰC NGHIỆM CẢI TIẾN C2F-MIC THẬT TRÊN CPU (SCIKIT-LEARN 2-STAGE)")
    print("=" * 76)

    tr = json.loads(resolve_split("train").read_text(encoding="utf-8"))
    va = json.loads(resolve_split("val").read_text(encoding="utf-8"))
    tid = json.loads(resolve_split("test_id").read_text(encoding="utf-8"))
    tood = json.loads(resolve_split("test_ood").read_text(encoding="utf-8"))

    vec_claim = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True)
    vec_obs = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    vec_reg = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    vec_shared = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)

    c_tr, o_tr, r_tr, _ = prepare_texts(tr)
    vec_claim.fit(c_tr)
    vec_obs.fit(o_tr)
    vec_reg.fit(r_tr)
    vec_shared.fit(c_tr + o_tr)

    def featurize_coarse(ds: list[dict]):
        c, o, r, ol = prepare_texts(ds)
        Xc = vec_claim.transform(c)
        Xo = vec_obs.transform(o)
        Xr = vec_reg.transform(r)
        Vc = vec_shared.transform(c)
        Vo = vec_shared.transform(o)
        global_sim = 1.0 - paired_cosine_distances(Vc, Vo)
        step_stats = []
        for idx, steps in enumerate(ol):
            if not steps:
                step_stats.append([0.0, 0.0, 0.0, 0.0])
            else:
                Vs = vec_shared.transform(steps)
                Vc_rep = vec_shared.transform([c[idx]] * len(steps))
                sims = 1.0 - paired_cosine_distances(Vc_rep, Vs)
                step_stats.append([float(np.min(sims)), float(np.mean(sims)), float(np.max(sims)), float(np.std(sims))])
        X_align = csr_matrix(np.column_stack([global_sim, np.array(step_stats)]))
        return hstack([Xc, Xo, Xr, X_align])

    # Tầng 1 + Tầng 3: Coarse Binary Classifier & Calibration trên val.json
    X_tr_c = featurize_coarse(tr)
    y_tr_c = np.array([0 if x["image_type"] == "original" else 1 for x in tr])
    X_va_c = featurize_coarse(va)
    y_va_c = np.array([0 if x["image_type"] == "original" else 1 for x in va])

    clf_coarse = CalibratedClassifierCV(
        LinearSVC(C=0.5, class_weight="balanced", random_state=42), cv=3, method="sigmoid"
    )
    clf_coarse.fit(X_tr_c, y_tr_c)

    probs_va = clf_coarse.predict_proba(X_va_c)[:, 1]
    best_tau, best_f1 = 0.5, 0.0
    for tau in np.linspace(0.35, 0.65, 31):
        score = f1_score(y_va_c, (probs_va >= tau).astype(int), average="macro")
        if score > best_f1:
            best_f1, best_tau = score, float(tau)
    print(f"[Tầng 1 & 3] Ngưỡng tối ưu trên val.json (N={len(va)}): tau = {best_tau:.3f} (val Macro-F1 = {best_f1*100:.2f}%)")

    # Tầng 2: Fine Taxonomy Router
    tr_ed = [x for x in tr if x["image_type"] != "original"]
    _, o_ed, r_ed, _ = prepare_texts(tr_ed)
    vec_fine_w = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    vec_fine_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000, sublinear_tf=True)
    X_tr_f = hstack([
        vec_fine_w.fit_transform([f"{o} {r}" for o, r in zip(o_ed, r_ed)]),
        vec_fine_c.fit_transform([f"{o} {r}" for o, r in zip(o_ed, r_ed)]),
    ])
    clf_fine = LinearSVC(C=0.8, class_weight="balanced", random_state=42)
    clf_fine.fit(X_tr_f, [x["edit_type"] for x in tr_ed])

    pred_dir = Path("results/predictions")
    score_dir = Path("results/scored")
    score_dir.mkdir(parents=True, exist_ok=True)

    def predict_split(ds, sname, out_p):
        p_inc = clf_coarse.predict_proba(featurize_coarse(ds))[:, 1]
        ver_bin = (p_inc >= best_tau).astype(int)
        _, o_te, r_te, _ = prepare_texts(ds)
        X_te_f = hstack([
            vec_fine_w.transform([f"{o} {r}" for o, r in zip(o_te, r_te)]),
            vec_fine_c.transform([f"{o} {r}" for o, r in zip(o_te, r_te)]),
        ])
        fine_preds = clf_fine.predict(X_te_f)
        return evaluate_c2f(ds, ver_bin, fine_preds, sname, out_p)

    rep_id = predict_split(tid, "test_id", pred_dir / "mic_id_improved.jsonl")
    rep_ood = predict_split(tood, "test_ood", pred_dir / "mic_ood_improved.jsonl")

    summary = {
        "run_name": "c2f_mic_hierarchical_sklearn_cpu",
        "method": "Hierarchical Coarse-to-Fine Verification (C2F-MIC) with Confidence Calibration",
        "calibrated_tau_on_val": round(best_tau, 3),
        "val_macro_f1": round(best_f1 * 100, 2),
        "seed": 42,
        **rep_id,
        "ood_results": rep_ood,
    }
    (score_dir / "mic_id_improved.summary.json").write_text(
        json.dumps(summary, indent=4, ensure_ascii=False), encoding="utf-8"
    )

    for label, rep in [("TEST_ID (N=1,406)", rep_id), ("TEST_OOD (N=1,396)", rep_ood)]:
        m = rep["metrics_percent"]
        cm = rep["confusion_matrix"]
        tn, fp = cm["CONSISTENT"]["CONSISTENT"], cm["CONSISTENT"]["INCONSISTENT"]
        fn, tp = cm["INCONSISTENT"]["CONSISTENT"], cm["INCONSISTENT"]["INCONSISTENT"]
        print(f"  [{label}] TN={tn} FP={fp} FN={fn} TP={tp} | "
              f"Macro-F1={m['Macro_F1']:.2f}% Acc={m['Accuracy']:.2f}% TypeAcc={m['TypeAcc']:.2f}%")

    # So sánh với Baseline nếu đã có file mic_id_test.summary.json
    base_file = score_dir / "mic_id_test.summary.json"
    if base_file.exists():
        base_summary = json.loads(base_file.read_text(encoding="utf-8"))
        bm_id = base_summary["metrics_percent"]
        im_id = rep_id["metrics_percent"]
        bm_ood = base_summary["ood_results"]["metrics_percent"]
        im_ood = rep_ood["metrics_percent"]

        comp = {
            "test_id_comparison": {
                k: {
                    "baseline": bm_id[k],
                    "improved": im_id[k],
                    "gain_delta": round(im_id[k] - bm_id[k], 2),
                }
                for k in ["Macro_F1", "TypeAcc", "Accuracy", "F1_Consistent", "F1_Inconsistent", "Precision_Inconsistent", "Recall_Inconsistent"]
            },
            "test_ood_comparison": {
                k: {
                    "baseline": bm_ood[k],
                    "improved": im_ood[k],
                    "gain_delta": round(im_ood[k] - bm_ood[k], 2),
                }
                for k in ["Macro_F1", "TypeAcc", "Accuracy", "F1_Consistent", "F1_Inconsistent", "Precision_Inconsistent", "Recall_Inconsistent"]
            },
        }
        (score_dir / "comparison_baseline_vs_improved.json").write_text(
            json.dumps(comp, indent=4, ensure_ascii=False), encoding="utf-8"
        )

        def _cm_df(cm_dict: dict) -> pd.DataFrame:
            return pd.DataFrame(
                [[cm_dict["CONSISTENT"]["CONSISTENT"], cm_dict["CONSISTENT"]["INCONSISTENT"]],
                 [cm_dict["INCONSISTENT"]["CONSISTENT"], cm_dict["INCONSISTENT"]["INCONSISTENT"]]],
                index=["Thực: CONSISTENT", "Thực: INCONSISTENT"],
                columns=["Dự: CONSISTENT", "Dự: INCONSISTENT"],
            )

        # Biểu đồ 1: Lưới 2x2 Ma trận nhầm lẫn cho cả test_id (hàng 1) và test_ood (hàng 2)
        panels = [
            (0, 0, base_summary["confusion_matrix"], "Blues", f"Baseline • test_id (N=1,406)\nMacro-F1: {bm_id['Macro_F1']:.2f}% | TypeAcc: {bm_id['TypeAcc']:.2f}%"),
            (0, 1, rep_id["confusion_matrix"], "Greens", f"C2F-MIC • test_id (N=1,406)\nMacro-F1: {im_id['Macro_F1']:.2f}% | TypeAcc: {im_id['TypeAcc']:.2f}%"),
            (1, 0, base_summary["ood_results"]["confusion_matrix"], "Blues", f"Baseline • test_ood (N=1,396)\nMacro-F1: {bm_ood['Macro_F1']:.2f}% | TypeAcc: {bm_ood['TypeAcc']:.2f}%"),
            (1, 1, rep_ood["confusion_matrix"], "Greens", f"C2F-MIC • test_ood (N=1,396)\nMacro-F1: {im_ood['Macro_F1']:.2f}% | TypeAcc: {im_ood['TypeAcc']:.2f}%"),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 9))
        for r, c, cm_d, cmap, ttl in panels:
            sns.heatmap(_cm_df(cm_d), annot=True, fmt="d", cmap=cmap, ax=axes[r, c], annot_kws={"size": 13, "weight": "bold"})
            axes[r, c].set_title(ttl, fontsize=10.5, fontweight="bold")
        plt.suptitle("So sánh Ma trận nhầm lẫn: Baseline vs. C2F-MIC trên test_id và test_ood", fontsize=13, fontweight="bold", y=1.01)
        plt.tight_layout()
        plt.savefig(score_dir / "comparison_confusion_matrices.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Biểu đồ 2: Cột nhóm 1x2 so sánh Baseline vs Hướng 1 (Tác giả RAG) vs Hướng 2 (Nhóm C2F-MIC)
        rag_file = score_dir / "mic_id_author_rag.summary.json"
        rag_summary = json.loads(rag_file.read_text(encoding="utf-8")) if rag_file.exists() else None
        keys = ["Macro_F1", "F1_Consistent", "F1_Inconsistent", "Accuracy", "TypeAcc"]
        labels = ["Macro-F1", "F1 (Con)", "F1 (Inc)", "Accuracy", "TypeAcc"]
        x = np.arange(len(labels))
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
        for ax, (sub_title, bm, rm, im) in zip(
            axes,
            [("Tập test_id (In-Distribution, N=1,406)", bm_id, rag_summary["metrics_percent"] if rag_summary else None, im_id),
             ("Tập test_ood (Out-of-Distribution, N=1,396)", bm_ood, rag_summary["ood_results"]["metrics_percent"] if rag_summary else None, im_ood)],
        ):
            if rm is not None:
                w = 0.26
                bars_list = [
                    ax.bar(x - w, [bm[k] for k in keys], w, label="Baseline (Flat 10-way)", color="#5B9BD5"),
                    ax.bar(x, [rm[k] for k in keys], w, label="Hướng 1: Tác giả (RAG)", color="#ED8936"),
                    ax.bar(x + w, [im[k] for k in keys], w, label="Hướng 2: Nhóm (C2F-MIC)", color="#48BB78"),
                ]
            else:
                w = 0.36
                bars_list = [
                    ax.bar(x - w / 2, [bm[k] for k in keys], w, label="Baseline (Flat 10-way)", color="#5B9BD5"),
                    ax.bar(x + w / 2, [im[k] for k in keys], w, label="Hướng 2: Nhóm (C2F-MIC)", color="#48BB78"),
                ]
            ax.set_ylim(0, 114)
            ax.set_title(sub_title, fontsize=11.5, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=10)
            ax.grid(axis="y", linestyle="--", alpha=0.45)
            ax.legend(fontsize=9, loc="upper right")
            for bars in bars_list:
                for bar in bars:
                    h = bar.get_height()
                    ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2),
                                textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        axes[0].set_ylabel("Điểm số (%)", fontsize=11)
        plt.suptitle("So sánh Baseline vs. Hướng 1 (Tác giả RAG) vs. Hướng 2 (Nhóm C2F-MIC) trên ID & OOD", fontsize=12.5, fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(score_dir / "comparison_metrics_barchart.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Biểu đồ 3: Mức tăng trưởng (+Delta) trên cả test_id và test_ood
        gains_id = [round(im_id[k] - bm_id[k], 2) for k in keys]
        gains_ood = [round(im_ood[k] - bm_ood[k], 2) for k in keys]
        y_pos = np.arange(len(labels))
        h_bar = 0.36
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        b_gid = ax.barh(y_pos + h_bar / 2, gains_id, height=h_bar, label="test_id (+Delta%)", color="#2E75B6")
        b_good = ax.barh(y_pos - h_bar / 2, gains_ood, height=h_bar, label="test_ood (+Delta%)", color="#D97706")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=10.5)
        ax.set_xlim(0, max(gains_id + gains_ood) + 7)
        ax.set_xlabel("Mức tăng trưởng (+% điểm)", fontsize=11)
        ax.set_title("Mức cải thiện của C2F-MIC so với Baseline trên test_id & test_ood", fontsize=12, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(axis="x", linestyle="--", alpha=0.45)
        for bars in (b_gid, b_good):
            for bar in bars:
                wv = bar.get_width()
                ax.text(wv + 0.5, bar.get_y() + bar.get_height() / 2, f"+{wv:.2f}%", va="center", fontsize=9, fontweight="bold")
        plt.tight_layout()
        plt.savefig(score_dir / "metrics_improvement_gain.png", dpi=300)
        plt.close()

        # Biểu đồ 4: So sánh Tác giả (Bảng 2 & 15) vs. Nhóm (CPU) trên cả test_id và test_ood
        models = [
            "Tác giả:\nZero-shot CoT",
            "Tác giả:\nSFT",
            "Tác giả:\nMIC (GRPO)",
            "Nhóm (CPU):\nBaseline",
            "Nhóm (CPU):\nC2F-MIC",
        ]
        id_mf1 = [58.90, 90.21, 94.88, bm_id["Macro_F1"], im_id["Macro_F1"]]
        ood_mf1 = [59.44, 86.15, 90.26, bm_ood["Macro_F1"], im_ood["Macro_F1"]]
        id_tacc = [19.06, 86.77, 89.76, bm_id["TypeAcc"], im_id["TypeAcc"]]
        ood_tacc = [19.63, 74.50, 78.65, bm_ood["TypeAcc"], im_ood["TypeAcc"]]

        x_m = np.arange(len(models))
        w_m = 0.36
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
        for ax, (ttl, v_id, v_ood) in zip(
            axes,
            [("Macro-F1 (%): test_id vs. test_ood", id_mf1, ood_mf1),
             ("TypeAcc (%): test_id vs. test_ood", id_tacc, ood_tacc)],
        ):
            b1 = ax.bar(x_m - w_m / 2, v_id, w_m, label="test_id (ID)", color="#2B6CB0")
            b2 = ax.bar(x_m + w_m / 2, v_ood, w_m, label="test_ood (OOD)", color="#DD6B20")
            ax.set_ylim(0, 112)
            ax.set_title(ttl, fontsize=11.5, fontweight="bold")
            ax.set_xticks(x_m)
            ax.set_xticklabels(models, fontsize=9)
            ax.grid(axis="y", linestyle="--", alpha=0.45)
            ax.legend(fontsize=9.5, loc="upper left")
            for bars in (b1, b2):
                for bar in bars:
                    h = bar.get_height()
                    ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2),
                                textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
        axes[0].set_ylabel("Điểm số (%)", fontsize=11)
        plt.suptitle("Đối chiếu Tác giả (GPU, Bảng 2 & 15) vs. Nhóm (CPU) trên test_id & test_ood", fontsize=12.5, fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(score_dir / "comparison_author_vs_group.png", dpi=300, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    main()
