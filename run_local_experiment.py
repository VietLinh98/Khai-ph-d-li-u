"""Thực nghiệm Baseline trên CPU bằng scikit-learn (dữ liệu MIC-Bench đầy đủ).

Huấn luyện mô hình phân loại phẳng 10 lớp (CONSISTENT + 9 nhóm edit_type)
bằng TF-IDF Unigram + LogisticRegression trên train.json (5.122 mẫu),
đánh giá thật trên toàn bộ test_id.json (1.406 mẫu) và test_ood.json (1.396 mẫu).
"""

import json
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

TAXONOMY_TYPES = [
    "clothing", "flag", "gesture", "signage", "architecture",
    "infrastructure", "technology", "branding", "environment",
]

EVAL_WORDS_RE = re.compile(
    r"\b(in)?consistent(ly|cy)?\b|\b(mis)?match(es|ed|ing)?\b|\bfit(s|ted|ting)?\b|"
    r"\balign(s|ed|ing|ment)?\b|\bcontradict(s|ed|ing|ion)?\b|\bconflict(s|ed|ing)?\b|"
    r"\bplausibl[ey]\b|\bimplausibl[ey]\b|\bclaim(s|ed|ing)?\b|\bdiscrepanc(y|ies)\b|"
    r"\banachronis(m|tic)\b|\bunaltered\b|\bunedited\b|\bmanipulat(e|ed|ing|ion)\b|"
    r"\bcorrect(ly)?\b|\bincorrect(ly)?\b",
    re.I,
)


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


def sanitize_observation_line(text: str) -> str:
    """Loại bỏ dấu ngoặc và từ khóa đánh giá/nhãn khỏi mô tả Observation/Region."""
    cleaned = text.strip().strip("[]")
    cleaned = EVAL_WORDS_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_clean_fields(item: dict) -> tuple[str, str, str, list[str]]:
    """Tách riêng claim, Observation sạch và Region sạch từ cot_response."""
    cot = item.get("cot_response", "")
    obs = re.findall(r"Observation:\s*(.+)", cot)
    reg = re.findall(r"Region:\s*(.+)", cot)
    obs_clean = [sanitize_observation_line(o) for o in obs]
    obs_clean = [o for o in obs_clean if o]
    reg_clean = [sanitize_observation_line(r) for r in reg]
    reg_clean = [r for r in reg_clean if r]
    return item.get("claim", ""), " ".join(obs_clean), " ".join(reg_clean), obs_clean


def extract_clean_text(item: dict) -> str:
    """Trích xuất claim và các dòng Observation sạch (loại bỏ Assessment/nhãn/từ đánh giá)."""
    claim, obs_txt, _, _ = extract_clean_fields(item)
    return f"{claim} {obs_txt}".strip()


def evaluate_split(ds: list[dict], preds: np.ndarray, split_name: str, pred_out: Path | None = None) -> dict:
    """Tính đầy đủ các chỉ số chuẩn MIC và xuất file dự đoán 5 thẻ XML nếu cần."""
    y_true = ["CONSISTENT" if x["image_type"] == "original" else "INCONSISTENT" for x in ds]
    y_pred = ["CONSISTENT" if p == "CONSISTENT" else "INCONSISTENT" for p in preds]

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
    type_acc = float(np.mean([preds[i] == ds[i]["edit_type"] for i in ed_idx]))

    if pred_out is not None:
        pred_out.parent.mkdir(parents=True, exist_ok=True)
        with open(pred_out, "w", encoding="utf-8") as f:
            for item, p in zip(ds, preds):
                sid = str(item.get("_id", "sample")).rsplit("/", 1)[-1]
                verdict = "CONSISTENT" if p == "CONSISTENT" else "INCONSISTENT"
                ptype = "None" if verdict == "CONSISTENT" else str(p)
                pvis = "None" if verdict == "CONSISTENT" else f"Flat TF-IDF evidence mapped to '{ptype}'."
                pexp = "None" if verdict == "CONSISTENT" else f"Predicted mismatch in '{ptype}' category."
                raw_xml = (
                    f"<think>Flat 10-way TF-IDF classification on claim + visual observations.</think>\n"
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
                    "prompt_variant": "baseline_flat_tfidf",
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
    print("=" * 72)
    print("THỰC NGHIỆM BASELINE THẬT TRÊN CPU (SCIKIT-LEARN FLAT 10-WAY)")
    print("=" * 72)

    t0 = time.perf_counter()
    train_data = json.loads(resolve_split("train").read_text(encoding="utf-8"))
    test_id_data = json.loads(resolve_split("test_id").read_text(encoding="utf-8"))
    test_ood_data = json.loads(resolve_split("test_ood").read_text(encoding="utf-8"))

    X_train_txt = [extract_clean_text(x) for x in train_data]
    y_train = ["CONSISTENT" if x["image_type"] == "original" else x["edit_type"] for x in train_data]

    vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 1))
    X_train = vectorizer.fit_transform(X_train_txt)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)
    train_sec = time.perf_counter() - t0
    print(f"[Train] Đã huấn luyện xong Flat 10-way LogisticRegression trên {len(train_data)} mẫu ({train_sec:.2f}s).")

    t_inf = time.perf_counter()
    preds_id = clf.predict(vectorizer.transform([extract_clean_text(x) for x in test_id_data]))
    preds_ood = clf.predict(vectorizer.transform([extract_clean_text(x) for x in test_ood_data]))
    infer_sec = time.perf_counter() - t_inf

    pred_dir = Path("results/predictions")
    score_dir = Path("results/scored")
    score_dir.mkdir(parents=True, exist_ok=True)

    rep_id = evaluate_split(test_id_data, preds_id, "test_id", pred_dir / "mic_id_test.jsonl")
    rep_ood = evaluate_split(test_ood_data, preds_ood, "test_ood", pred_dir / "mic_ood_test.jsonl")

    summary = {
        "run_name": "baseline_flat_tfidf_logreg_cpu",
        "model": "TfidfVectorizer(unigram, 8k) + Flat 10-way LogisticRegression (strict sanitization)",
        "seed": 42,
        "train_time_sec": round(train_sec, 3),
        "infer_time_sec": round(infer_sec, 3),
        **rep_id,
        "ood_results": rep_ood,
    }
    (score_dir / "mic_id_test.summary.json").write_text(
        json.dumps(summary, indent=4, ensure_ascii=False), encoding="utf-8"
    )

    for label, rep in [("TEST_ID (N=1,406)", rep_id), ("TEST_OOD (N=1,396)", rep_ood)]:
        m = rep["metrics_percent"]
        cm = rep["confusion_matrix"]
        tn, fp = cm["CONSISTENT"]["CONSISTENT"], cm["CONSISTENT"]["INCONSISTENT"]
        fn, tp = cm["INCONSISTENT"]["CONSISTENT"], cm["INCONSISTENT"]["INCONSISTENT"]
        print(f"  [{label}] TN={tn} FP={fp} FN={fn} TP={tp} | "
              f"Macro-F1={m['Macro_F1']:.2f}% Acc={m['Accuracy']:.2f}% TypeAcc={m['TypeAcc']:.2f}%")

    # Vẽ biểu đồ Confusion Matrix (1x2: test_id & test_ood)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (title, rep, cmap) in zip(
        axes,
        [
            (f"Baseline trên test_id (N=1,406)\nMacro-F1: {rep_id['metrics_percent']['Macro_F1']:.2f}% | TypeAcc: {rep_id['metrics_percent']['TypeAcc']:.2f}%", rep_id, "Blues"),
            (f"Baseline trên test_ood (N=1,396)\nMacro-F1: {rep_ood['metrics_percent']['Macro_F1']:.2f}% | TypeAcc: {rep_ood['metrics_percent']['TypeAcc']:.2f}%", rep_ood, "Oranges"),
        ],
    ):
        cm = rep["confusion_matrix"]
        df_cm = pd.DataFrame(
            [[cm["CONSISTENT"]["CONSISTENT"], cm["CONSISTENT"]["INCONSISTENT"]],
             [cm["INCONSISTENT"]["CONSISTENT"], cm["INCONSISTENT"]["INCONSISTENT"]]],
            index=["Thực: CONSISTENT", "Thực: INCONSISTENT"],
            columns=["Dự: CONSISTENT", "Dự: INCONSISTENT"],
        )
        sns.heatmap(df_cm, annot=True, fmt="d", cmap=cmap, ax=ax, annot_kws={"size": 14, "weight": "bold"})
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    plt.suptitle("Ma trận nhầm lẫn Baseline trên cả test_id và test_ood", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(score_dir / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Vẽ biểu đồ cột đôi so sánh test_id vs test_ood của Baseline
    m_id = rep_id["metrics_percent"]
    m_ood = rep_ood["metrics_percent"]
    keys = ["Macro_F1", "F1_Consistent", "F1_Inconsistent", "Accuracy", "TypeAcc"]
    names = ["Macro-F1", "F1 (Con)", "F1 (Inc)", "Accuracy", "TypeAcc"]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 5.2))
    b_id = ax.bar(x - w / 2, [m_id[k] for k in keys], w, label="test_id (N=1,406)", color="#2B6CB0")
    b_ood = ax.bar(x + w / 2, [m_ood[k] for k in keys], w, label="test_ood (N=1,396)", color="#DD6B20")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Điểm số (%)", fontsize=11)
    ax.set_title("Hiệu năng Baseline (Flat 10-way LogisticRegression): test_id vs. test_ood", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10.5)
    ax.legend(fontsize=10.5)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    for bars in (b_id, b_ood):
        for bar in bars:
            yv = bar.get_height()
            ax.annotate(f"{yv:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, yv), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(score_dir / "metrics_chart.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()
