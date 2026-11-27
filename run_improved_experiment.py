"""Thực nghiệm cải tiến C2F-MIC (Phân loại văn bản Coarse-to-Fine trên CPU bằng scikit-learn).

Lưu ý phạm vi:
- Mô hình hoạt động trên đầu vào văn bản (Claim + Observation/Region đã lọc sạch từ cot_response),
  không trực tiếp xử lý ảnh hay suy luận đa phương thức như Qwen3-VL-4B của tác giả.
- Thực hiện đầy đủ: C2F-MIC (seed=42), Ablation Study (Model A -> B -> C -> D),
  kiểm tra ổn định đa seed (5 seeds), ma trận nhầm lẫn 9x9 + F1/Recall từng lớp,
  kiểm toán rò rỉ dữ liệu, và trích xuất ví dụ phân tích lỗi định tính.
"""

import json
import platform
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import paired_cosine_distances
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from run_local_experiment import (
    EVAL_WORDS_RE,
    TAXONOMY_TYPES,
    extract_clean_fields,
    resolve_split,
)

# Cấu hình font chữ rõ nét cho slide
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False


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
    """Tính chỉ số chuẩn MIC và xuất file dự đoán 5 thẻ XML cho C2F-MIC."""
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
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    ed_idx = [i for i, x in enumerate(ds) if x["image_type"] != "original"]
    # TypeAcc chính thức (tính trên toàn bộ N_edited, kể cả các mẫu verdict bị đoán nhầm CONSISTENT)
    type_acc = float(np.mean([(ver_pred_bin[i] == 1 and fine_preds[i] == ds[i]["edit_type"]) for i in ed_idx]))
    # Conditional TypeAcc (chỉ trên các mẫu TP đã dự đoán đúng INCONSISTENT)
    tp_ed_idx = [i for i in ed_idx if ver_pred_bin[i] == 1]
    cond_type_acc = float(np.mean([fine_preds[i] == ds[i]["edit_type"] for i in tp_ed_idx])) if tp_ed_idx else 0.0

    if pred_out is not None:
        pred_out.parent.mkdir(parents=True, exist_ok=True)
        with open(pred_out, "w", encoding="utf-8") as f:
            for i, item in enumerate(ds):
                sid = str(item.get("_id", "sample")).rsplit("/", 1)[-1]
                verdict = y_pred[i]
                ptype = "None" if verdict == "CONSISTENT" else str(fine_preds[i])
                pvis = "None" if verdict == "CONSISTENT" else f"Text-proxy anomaly cue mapped to '{ptype}'."
                pexp = "None" if verdict == "CONSISTENT" else f"Coarse-to-fine text conflict detected for '{ptype}'."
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
                    "prompt_variant": "c2f_mic_text_proxy_sklearn",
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
            "Conditional_TypeAcc_on_TP": round(cond_type_acc * 100, 2),
            "Accuracy": round(acc * 100, 2),
            "Precision_Inconsistent": round(prec_inc * 100, 2),
            "Recall_Inconsistent": round(rec_inc * 100, 2),
            "Specificity_Consistent": round(specificity * 100, 2),
        },
        "confusion_matrix": {
            "CONSISTENT": {"CONSISTENT": tn, "INCONSISTENT": fp},
            "INCONSISTENT": {"CONSISTENT": fn, "INCONSISTENT": tp},
        },
        "xml_format_valid_rate": 100.0,
    }


def run_c2f_pipeline(tr: list[dict], va: list[dict], tid: list[dict], tood: list[dict], seed: int = 42):
    """Chạy toàn bộ pipeline C2F-MIC và trả về kết quả + mô hình + biến trung gian."""
    t_train_start = time.perf_counter()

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
        return hstack([Xc, Xo, Xr]), hstack([Xc, Xo, Xr, X_align])

    X_tr_noalign, X_tr_align = featurize_coarse(tr)
    y_tr_c = np.array([0 if x["image_type"] == "original" else 1 for x in tr])
    X_va_noalign, X_va_align = featurize_coarse(va)
    y_va_c = np.array([0 if x["image_type"] == "original" else 1 for x in va])

    cv_splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    clf_noalign = CalibratedClassifierCV(
        LinearSVC(C=0.5, class_weight="balanced", random_state=seed), cv=cv_splitter, method="sigmoid"
    ).fit(X_tr_noalign, y_tr_c)

    clf_coarse = CalibratedClassifierCV(
        LinearSVC(C=0.5, class_weight="balanced", random_state=seed), cv=cv_splitter, method="sigmoid"
    ).fit(X_tr_align, y_tr_c)

    probs_va = clf_coarse.predict_proba(X_va_align)[:, 1]
    best_tau, best_f1 = 0.5, 0.0
    for tau in np.linspace(0.35, 0.65, 31):
        score = f1_score(y_va_c, (probs_va >= tau).astype(int), average="macro")
        if score > best_f1:
            best_f1, best_tau = score, float(tau)

    # Tầng 2: Fine 9-way Taxonomy Router
    tr_ed = [x for x in tr if x["image_type"] != "original"]
    _, o_ed, r_ed, _ = prepare_texts(tr_ed)
    vec_fine_w = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    vec_fine_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000, sublinear_tf=True)
    X_tr_f = hstack([
        vec_fine_w.fit_transform([f"{o} {r}" for o, r in zip(o_ed, r_ed)]),
        vec_fine_c.fit_transform([f"{o} {r}" for o, r in zip(o_ed, r_ed)]),
    ])
    clf_fine = LinearSVC(C=0.8, class_weight="balanced", random_state=seed).fit(
        X_tr_f, [x["edit_type"] for x in tr_ed]
    )
    train_sec = time.perf_counter() - t_train_start

    t_inf_start = time.perf_counter()
    X_id_noalign, X_id_align = featurize_coarse(tid)
    X_ood_noalign, X_ood_align = featurize_coarse(tood)

    def fine_predict(ds):
        _, o_te, r_te, _ = prepare_texts(ds)
        X_te_f = hstack([
            vec_fine_w.transform([f"{o} {r}" for o, r in zip(o_te, r_te)]),
            vec_fine_c.transform([f"{o} {r}" for o, r in zip(o_te, r_te)]),
        ])
        return clf_fine.predict(X_te_f)

    fine_id = fine_predict(tid)
    fine_ood = fine_predict(tood)
    p_id_noalign = clf_noalign.predict_proba(X_id_noalign)[:, 1]
    p_ood_noalign = clf_noalign.predict_proba(X_ood_noalign)[:, 1]
    p_id_align = clf_coarse.predict_proba(X_id_align)[:, 1]
    p_ood_align = clf_coarse.predict_proba(X_ood_align)[:, 1]
    infer_sec = time.perf_counter() - t_inf_start

    return {
        "best_tau": best_tau,
        "val_macro_f1": best_f1,
        "train_sec": train_sec,
        "infer_sec": infer_sec,
        "p_id_noalign": p_id_noalign,
        "p_ood_noalign": p_ood_noalign,
        "p_id_align": p_id_align,
        "p_ood_align": p_ood_align,
        "fine_id": fine_id,
        "fine_ood": fine_ood,
    }


def compute_leakage_audit(splits: dict[str, list[dict]]) -> dict:
    """Kiểm toán tính toàn vẹn chia tập và rò rỉ từ khóa trong Observation."""
    overlaps = {}
    names = list(splits.keys())
    id_sets = {n: {x["_id"] for x in ds} for n, ds in splits.items()}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlaps[f"{a}_vs_{b}"] = len(id_sets[a] & id_sets[b])

    tr_ent = {x.get("gt_entity_canonical") for x in splits["train"] if x.get("gt_entity_canonical")}
    id_ent = {x.get("gt_entity_canonical") for x in splits["test_id"] if x.get("gt_entity_canonical")}
    ood_ent = {x.get("gt_entity_canonical") for x in splits["test_ood"] if x.get("gt_entity_canonical")}

    # Kiểm tra 100 bản ghi đầu tiên của test_ood trước/sau làm sạch nâng cao
    sample_100 = splits["test_ood"][:100]
    raw_hits = 0
    clean_hits = 0
    for x in sample_100:
        raw_obs = " ".join(re.findall(r"Observation:\s*(.+)", x.get("cot_response", "")))
        if EVAL_WORDS_RE.search(raw_obs):
            raw_hits += 1
        _, clean_obs, _, _ = extract_clean_fields(x)
        if EVAL_WORDS_RE.search(clean_obs):
            clean_hits += 1

    # Thống kê cấu trúc trên test_ood
    orig_ood = [x for x in splits["test_ood"] if x["image_type"] == "original"]
    edit_ood = [x for x in splits["test_ood"] if x["image_type"] == "edited"]
    orig_steps = float(np.mean([len(re.findall(r"Observation:\s*(.+)", x["cot_response"])) for x in orig_ood]))
    edit_steps = float(np.mean([len(re.findall(r"Observation:\s*(.+)", x["cot_response"])) for x in edit_ood]))
    orig_len = float(np.mean([len(extract_clean_fields(x)[1]) for x in orig_ood]))
    edit_len = float(np.mean([len(extract_clean_fields(x)[1]) for x in edit_ood]))

    # Lấy 1 ví dụ trước/sau làm sạch
    ex = splits["test_ood"][1]
    ex_raw_obs = re.findall(r"Observation:\s*(.+)", ex["cot_response"])[0]
    _, ex_clean_obs, _, ex_steps = extract_clean_fields(ex)

    return {
        "pair_id_overlaps": overlaps,
        "unique_entities": {
            "train": len(tr_ent),
            "test_id": len(id_ent),
            "test_ood": len(ood_ent),
            "ood_overlap_with_train": len(ood_ent & tr_ent),
            "id_not_in_train": len(id_ent - tr_ent),
        },
        "ood_100_record_audit": {
            "inspected_count": len(sample_100),
            "eval_keyword_hits_before_sanitization": raw_hits,
            "eval_keyword_hits_after_sanitization": clean_hits,
        },
        "residual_structural_stats_ood": {
            "avg_steps_original": round(orig_steps, 2),
            "avg_steps_edited": round(edit_steps, 2),
            "avg_clean_obs_chars_original": round(orig_len, 1),
            "avg_clean_obs_chars_edited": round(edit_len, 1),
        },
        "preprocessing_example": {
            "id": ex["_id"],
            "claim": ex["claim"],
            "raw_observation_step1": ex_raw_obs,
            "clean_observation_step1": ex_steps[0] if ex_steps else "",
        },
    }


def extract_qualitative_cases(ds: list[dict], ver_bin: np.ndarray, fine_preds: np.ndarray) -> dict:
    """Trích xuất các ví dụ dự đoán thực tế (TP, FN, FP, nhầm edit_type) để phân tích lỗi."""
    cases = {}
    for i, item in enumerate(ds):
        gold_v = "CONSISTENT" if item["image_type"] == "original" else "INCONSISTENT"
        pred_v = "CONSISTENT" if ver_bin[i] == 0 else "INCONSISTENT"
        gold_t = item["edit_type"] if gold_v == "INCONSISTENT" else "None"
        pred_t = str(fine_preds[i]) if pred_v == "INCONSISTENT" else "None"
        _, clean_obs, _, _ = extract_clean_fields(item)
        entry = {
            "id": f"{item['_id'].rsplit('/', 1)[-1]}__{item['image_type']}",
            "claim": item["claim"][:160],
            "clean_obs_snippet": clean_obs[:220],
            "gold_verdict": gold_v,
            "pred_verdict": pred_v,
            "gold_type": gold_t,
            "pred_type": pred_t,
        }
        if gold_v == "INCONSISTENT" and pred_v == "INCONSISTENT" and gold_t == pred_t and "tp_exact" not in cases:
            cases["tp_exact"] = entry
        elif gold_v == "INCONSISTENT" and pred_v == "CONSISTENT" and "fn_missed" not in cases:
            cases["fn_missed"] = entry
        elif gold_v == "CONSISTENT" and pred_v == "INCONSISTENT" and "fp_false_alarm" not in cases:
            cases["fp_false_alarm"] = entry
        elif (
            gold_v == "INCONSISTENT"
            and pred_v == "INCONSISTENT"
            and gold_t != pred_t
            and {gold_t, pred_t} & {"signage", "branding"}
            and "type_conf_sign_brand" not in cases
        ):
            cases["type_conf_sign_brand"] = entry
        elif (
            gold_v == "INCONSISTENT"
            and pred_v == "INCONSISTENT"
            and gold_t != pred_t
            and {gold_t, pred_t} & {"technology", "infrastructure", "architecture"}
            and "type_conf_tech_infra" not in cases
        ):
            cases["type_conf_tech_infra"] = entry
        if len(cases) == 5:
            break
    return cases


def main():
    print("=" * 78)
    print("THỰC NGHIỆM CẢI TIẾN C2F-MIC + ABLATION + 9x9 + ĐA SEED + KIỂM TOÁN LEAKAGE")
    print("=" * 78)

    tr = json.loads(resolve_split("train").read_text(encoding="utf-8"))
    va = json.loads(resolve_split("val").read_text(encoding="utf-8"))
    tid = json.loads(resolve_split("test_id").read_text(encoding="utf-8"))
    tood = json.loads(resolve_split("test_ood").read_text(encoding="utf-8"))

    pred_dir = Path("results/predictions")
    score_dir = Path("results/scored")
    score_dir.mkdir(parents=True, exist_ok=True)

    # 1. Chạy chính C2F-MIC với seed = 42
    res42 = run_c2f_pipeline(tr, va, tid, tood, seed=42)
    tau42 = res42["best_tau"]

    vb_id = (res42["p_id_align"] >= tau42).astype(int)
    vb_ood = (res42["p_ood_align"] >= tau42).astype(int)
    rep_id = evaluate_c2f(tid, vb_id, res42["fine_id"], "test_id", pred_dir / "mic_id_improved.jsonl")
    rep_ood = evaluate_c2f(tood, vb_ood, res42["fine_ood"], "test_ood", pred_dir / "mic_ood_improved.jsonl")

    summary = {
        "run_name": "c2f_mic_text_proxy_sklearn_cpu",
        "method": "Two-Stage Coarse-to-Fine Text Classification (C2F-MIC) + Validation Calibration",
        "input_modality": "Text-only proxy (Claim + Sanitized Observation & Region from cot_response)",
        "calibrated_tau_on_val": round(tau42, 3),
        "val_macro_f1": round(res42["val_macro_f1"] * 100, 2),
        "seed": 42,
        "train_time_sec": round(res42["train_sec"], 3),
        "infer_time_sec": round(res42["infer_sec"], 3),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        **rep_id,
        "ood_results": rep_ood,
    }
    (score_dir / "mic_id_improved.summary.json").write_text(
        json.dumps(summary, indent=4, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Seed 42 | tau={tau42:.3f}] ID Macro-F1={rep_id['metrics_percent']['Macro_F1']:.2f}% TypeAcc={rep_id['metrics_percent']['TypeAcc']:.2f}% | "
          f"OOD Macro-F1={rep_ood['metrics_percent']['Macro_F1']:.2f}% TypeAcc={rep_ood['metrics_percent']['TypeAcc']:.2f}%")

    # 2. Ablation Study (Model A -> B -> C -> D)
    ablation_configs = [
        ("Model A: Binary TF-IDF (tau=0.50)", (res42["p_id_noalign"] >= 0.5).astype(int), (res42["p_ood_noalign"] >= 0.5).astype(int), False),
        ("Model B: + 5 Cosine Alignment (tau=0.50)", (res42["p_id_align"] >= 0.5).astype(int), (res42["p_ood_align"] >= 0.5).astype(int), False),
        (f"Model C: + Val Calibration (tau={tau42:.2f})", vb_id, vb_ood, False),
        ("Model D: Full C2F-MIC (+ 9-way Router)", vb_id, vb_ood, True),
    ]
    ablation_records = []
    for name, b_id, b_ood, has_router in ablation_configs:
        r_i = evaluate_c2f(tid, b_id, res42["fine_id"], "test_id", None)
        r_o = evaluate_c2f(tood, b_ood, res42["fine_ood"], "test_ood", None)
        rec = {
            "variant": name,
            "has_fine_router": has_router,
            "test_id": {
                "Macro_F1": r_i["metrics_percent"]["Macro_F1"],
                "Recall_Inc": r_i["metrics_percent"]["Recall_Inconsistent"],
                "FP": r_i["confusion_matrix"]["CONSISTENT"]["INCONSISTENT"],
                "FN": r_i["confusion_matrix"]["INCONSISTENT"]["CONSISTENT"],
                "TypeAcc": r_i["metrics_percent"]["TypeAcc"] if has_router else None,
            },
            "test_ood": {
                "Macro_F1": r_o["metrics_percent"]["Macro_F1"],
                "Recall_Inc": r_o["metrics_percent"]["Recall_Inconsistent"],
                "FP": r_o["confusion_matrix"]["CONSISTENT"]["INCONSISTENT"],
                "FN": r_o["confusion_matrix"]["INCONSISTENT"]["CONSISTENT"],
                "TypeAcc": r_o["metrics_percent"]["TypeAcc"] if has_router else None,
            },
        }
        ablation_records.append(rec)
    (score_dir / "ablation_c2f_mic.json").write_text(
        json.dumps(ablation_records, indent=4, ensure_ascii=False), encoding="utf-8"
    )

    # 3. Kiểm tra ổn định đa seed (5 seeds)
    seeds = [42, 0, 1, 2, 3]
    seed_runs = []
    for sd in seeds:
        r_s = res42 if sd == 42 else run_c2f_pipeline(tr, va, tid, tood, seed=sd)
        t_s = r_s["best_tau"]
        ri = evaluate_c2f(tid, (r_s["p_id_align"] >= t_s).astype(int), r_s["fine_id"], "test_id", None)
        ro = evaluate_c2f(tood, (r_s["p_ood_align"] >= t_s).astype(int), r_s["fine_ood"], "test_ood", None)
        seed_runs.append({
            "seed": sd,
            "tau": round(t_s, 3),
            "id_macro_f1": ri["metrics_percent"]["Macro_F1"],
            "id_type_acc": ri["metrics_percent"]["TypeAcc"],
            "ood_macro_f1": ro["metrics_percent"]["Macro_F1"],
            "ood_type_acc": ro["metrics_percent"]["TypeAcc"],
            "train_sec": round(r_s["train_sec"], 2),
        })
    multiseed_summary = {
        "seeds": seeds,
        "runs": seed_runs,
        "stats": {
            k: {
                "mean": round(float(np.mean([r[k] for r in seed_runs])), 2),
                "std": round(float(np.std([r[k] for r in seed_runs])), 2),
            }
            for k in ["id_macro_f1", "id_type_acc", "ood_macro_f1", "ood_type_acc"]
        },
    }
    (score_dir / "multiseed_stability.json").write_text(
        json.dumps(multiseed_summary, indent=4, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Multi-seed 5 seeds] ID Macro-F1 = {multiseed_summary['stats']['id_macro_f1']['mean']:.2f}±{multiseed_summary['stats']['id_macro_f1']['std']:.2f}% | "
          f"OOD Macro-F1 = {multiseed_summary['stats']['ood_macro_f1']['mean']:.2f}±{multiseed_summary['stats']['ood_macro_f1']['std']:.2f}%")

    # 4. Ma trận 9x9 và chỉ số Precision/Recall/F1 từng lớp
    per_class_report = {}
    cm_9x9_mats = {}
    for sname, ds, fine_p, vb in [("test_id", tid, res42["fine_id"], vb_id), ("test_ood", tood, res42["fine_ood"], vb_ood)]:
        ed_idx = [i for i, x in enumerate(ds) if x["image_type"] != "original"]
        y_true_t = [ds[i]["edit_type"] for i in ed_idx]
        # Dự đoán loại lỗi từ Stage 2 trên các mẫu Edited (độc lập để đánh giá năng lực 9-way Router)
        y_pred_router = [str(fine_p[i]) for i in ed_idx]
        p_arr, r_arr, f1_arr, sup_arr = precision_recall_fscore_support(
            y_true_t, y_pred_router, labels=TAXONOMY_TYPES, zero_division=0
        )
        # End-to-end TypeAcc từng lớp (đoán đúng cả verdict=INCONSISTENT và edit_type)
        e2e_rec = {}
        for cls_name in TAXONOMY_TYPES:
            cls_idx = [i for i in ed_idx if ds[i]["edit_type"] == cls_name]
            e2e_rec[cls_name] = round(
                float(np.mean([vb[i] == 1 and fine_p[i] == cls_name for i in cls_idx])) * 100, 2
            )
        per_class_report[sname] = {
            cls_name: {
                "support": int(sup_arr[k]),
                "router_precision": round(float(p_arr[k]) * 100, 2),
                "router_recall": round(float(r_arr[k]) * 100, 2),
                "router_f1": round(float(f1_arr[k]) * 100, 2),
                "e2e_type_acc": e2e_rec[cls_name],
            }
            for k, cls_name in enumerate(TAXONOMY_TYPES)
        }
        cm_9x9_mats[sname] = confusion_matrix(y_true_t, y_pred_router, labels=TAXONOMY_TYPES)

    (score_dir / "per_class_metrics.json").write_text(
        json.dumps(per_class_report, indent=4, ensure_ascii=False), encoding="utf-8"
    )

    # 5. Kiểm toán leakage & ví dụ phân tích lỗi định tính
    audit = compute_leakage_audit({"train": tr, "val": va, "test_id": tid, "test_ood": tood})
    (score_dir / "leakage_audit.json").write_text(
        json.dumps(audit, indent=4, ensure_ascii=False), encoding="utf-8"
    )
    qual_cases = {
        "test_id": extract_qualitative_cases(tid, vb_id, res42["fine_id"]),
        "test_ood": extract_qualitative_cases(tood, vb_ood, res42["fine_ood"]),
    }
    (score_dir / "qualitative_examples.json").write_text(
        json.dumps(qual_cases, indent=4, ensure_ascii=False), encoding="utf-8"
    )

    # 6. Sinh toàn bộ biểu đồ 300 DPI cỡ chữ lớn, dễ đọc trên Slide
    base_file = score_dir / "mic_id_test.summary.json"
    rag_file = score_dir / "mic_id_author_rag.summary.json"
    if base_file.exists():
        base_summary = json.loads(base_file.read_text(encoding="utf-8"))
        rag_summary = json.loads(rag_file.read_text(encoding="utf-8")) if rag_file.exists() else None
        bm_id = base_summary["metrics_percent"]
        bm_ood = base_summary["ood_results"]["metrics_percent"]
        im_id = rep_id["metrics_percent"]
        im_ood = rep_ood["metrics_percent"]

        # Biểu đồ 1: Ma trận nhầm lẫn 2x2 (Baseline vs C2F-MIC trên ID & OOD)
        def _cm_df(cm_dict: dict) -> pd.DataFrame:
            return pd.DataFrame(
                [[cm_dict["CONSISTENT"]["CONSISTENT"], cm_dict["CONSISTENT"]["INCONSISTENT"]],
                 [cm_dict["INCONSISTENT"]["CONSISTENT"], cm_dict["INCONSISTENT"]["INCONSISTENT"]]],
                index=["Thực: CONSISTENT", "Thực: INCONSISTENT"],
                columns=["Dự: CONSISTENT", "Dự: INCONSISTENT"],
            )

        panels = [
            (0, 0, base_summary["confusion_matrix"], "Blues",
             f"Baseline • test_id (N=1,406)\nMacro-F1: {bm_id['Macro_F1']:.2f}% | Recall: {bm_id['Recall_Inconsistent']:.2f}%"),
            (0, 1, rep_id["confusion_matrix"], "Greens",
             f"C2F-MIC • test_id (N=1,406)\nMacro-F1: {im_id['Macro_F1']:.2f}% | Recall: {im_id['Recall_Inconsistent']:.2f}%"),
            (1, 0, base_summary["ood_results"]["confusion_matrix"], "Blues",
             f"Baseline • test_ood (N=1,396)\nMacro-F1: {bm_ood['Macro_F1']:.2f}% | Recall: {bm_ood['Recall_Inconsistent']:.2f}%"),
            (1, 1, rep_ood["confusion_matrix"], "Greens",
             f"C2F-MIC • test_ood (N=1,396)\nMacro-F1: {im_ood['Macro_F1']:.2f}% | Recall: {im_ood['Recall_Inconsistent']:.2f}%"),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.8))
        for r, c, cm_d, cmap, ttl in panels:
            sns.heatmap(
                _cm_df(cm_d), annot=True, fmt="d", cmap=cmap, ax=axes[r, c],
                cbar=False, annot_kws={"size": 16, "weight": "bold"}
            )
            axes[r, c].set_title(ttl, fontsize=12, fontweight="bold", pad=8)
            axes[r, c].tick_params(labelsize=11)
        plt.suptitle("Ma trận nhầm lẫn: Baseline vs. C2F-MIC trên test_id & test_ood", fontsize=14, fontweight="bold", y=1.01)
        plt.tight_layout()
        plt.savefig(score_dir / "comparison_confusion_matrices.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Biểu đồ 2: Ma trận nhầm lẫn 9x9 cho 9 nhóm edit_type (test_id & test_ood)
        short_lbl = ["cloth", "flag", "gest", "sign", "arch", "infra", "tech", "brand", "env"]
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
        for ax, sname, ttl in [
            (axes[0], "test_id", f"9-way Router trên test_id (N=703 edited | End-to-End TypeAcc: {im_id['TypeAcc']:.2f}%)"),
            (axes[1], "test_ood", f"9-way Router trên test_ood (N=698 edited | End-to-End TypeAcc: {im_ood['TypeAcc']:.2f}%)"),
        ]:
            sns.heatmap(
                cm_9x9_mats[sname], annot=True, fmt="d", cmap="YlGnBu", ax=ax,
                xticklabels=short_lbl, yticklabels=short_lbl, cbar=False,
                annot_kws={"size": 10.5, "weight": "bold"}
            )
            ax.set_title(ttl, fontsize=11.5, fontweight="bold", pad=8)
            ax.set_xlabel("Dự đoán (Predicted Type)", fontsize=10.5)
            ax.set_ylabel("Thực tế (Ground Truth Type)", fontsize=10.5)
            ax.tick_params(labelsize=10)
        plt.tight_layout()
        plt.savefig(score_dir / "confusion_matrix_9x9.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Biểu đồ 3: Ablation Study A -> B -> C -> D
        abl_labels = ["A: Binary\nTF-IDF", "B: +5 Cosine\nAlignment", f"C: +Val Calib\n(tau={tau42:.2f})", "D: Full\nC2F-MIC"]
        id_f1s = [r["test_id"]["Macro_F1"] for r in ablation_records]
        ood_f1s = [r["test_ood"]["Macro_F1"] for r in ablation_records]
        id_recs = [r["test_id"]["Recall_Inc"] for r in ablation_records]
        ood_recs = [r["test_ood"]["Recall_Inc"] for r in ablation_records]
        x_a = np.arange(len(abl_labels))
        w_a = 0.2
        fig, ax = plt.subplots(figsize=(11, 5.2))
        bars_a = [
            ax.bar(x_a - 1.5 * w_a, id_f1s, w_a, label="ID Macro-F1", color="#2B6CB0"),
            ax.bar(x_a - 0.5 * w_a, id_recs, w_a, label="ID Recall (Inc)", color="#63B3ED"),
            ax.bar(x_a + 0.5 * w_a, ood_f1s, w_a, label="OOD Macro-F1", color="#2F855A"),
            ax.bar(x_a + 1.5 * w_a, ood_recs, w_a, label="OOD Recall (Inc)", color="#68D391"),
        ]
        ax.set_ylim(85, 100.5)
        ax.set_xticks(x_a)
        ax.set_xticklabels(abl_labels, fontsize=11, fontweight="bold")
        ax.set_ylabel("Điểm số (%)", fontsize=11.5)
        ax.set_title("Ablation Study: Đóng góp từng thành phần C2F-MIC (Baseline phẳng: ID 79.06% / OOD 70.07%)", fontsize=12, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.legend(ncol=4, fontsize=10, loc="upper right")
        for bset in bars_a:
            for b in bset:
                h = b.get_height()
                ax.annotate(f"{h:.1f}", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        plt.tight_layout()
        plt.savefig(score_dir / "ablation_c2f_mic.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Biểu đồ 4: So sánh 3 mô hình trên CPU (ID & OOD) cỡ chữ lớn
        keys = ["Macro_F1", "Recall_Inconsistent", "Accuracy", "TypeAcc"]
        labels = ["Macro-F1", "Recall (Inc)", "Accuracy", "TypeAcc"]
        x = np.arange(len(labels))
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), sharey=True)
        for ax, (sub_title, bm, rm, im) in zip(
            axes,
            [("Tập test_id (N=1,406)", bm_id, rag_summary["metrics_percent"] if rag_summary else None, im_id),
             ("Tập test_ood (N=1,396)", bm_ood, rag_summary["ood_results"]["metrics_percent"] if rag_summary else None, im_ood)],
        ):
            w = 0.26
            bars_list = [
                ax.bar(x - w, [bm[k] for k in keys], w, label="Baseline (Flat 10-way)", color="#4299E1"),
                ax.bar(x, [rm[k] for k in keys], w, label="Retrieval (Train-only KB)", color="#ED8936"),
                ax.bar(x + w, [im[k] for k in keys], w, label="C2F-MIC (Text Proxy)", color="#38A169"),
            ]
            ax.set_ylim(0, 112)
            ax.set_title(sub_title, fontsize=12.5, fontweight="bold", pad=8)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=11.5, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.45)
            for bars in bars_list:
                for bar in bars:
                    h = bar.get_height()
                    ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                                textcoords="offset points", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        axes[0].set_ylabel("Điểm số (%)", fontsize=12)
        handles, leg_labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, fontsize=10.5, frameon=True)
        plt.suptitle("So sánh 3 mô hình văn bản trên CPU (Baseline vs. Retrieval vs. C2F-MIC)", fontsize=13.5, fontweight="bold", y=1.01)
        plt.tight_layout(rect=[0, 0, 1, 0.90])
        plt.savefig(score_dir / "comparison_metrics_barchart.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Biểu đồ 5: Đối chiếu tham chiếu (Không gộp ngang hàng làm kết luận vượt trội)
        models = [
            "VLM\nZero-shot\n(Ảnh+Claim)",
            "VLM\nSFT 4B\n(Ảnh+Claim)",
            "VLM\nMIC GRPO\n(Ảnh+Claim)",
            "CPU\nBaseline\n(Text Proxy)",
            "CPU\nRetrieval\n(Text Proxy)",
            "CPU\nC2F-MIC\n(Text Proxy)",
        ]
        rm_id = rag_summary["metrics_percent"] if rag_summary else {"Macro_F1": 0, "TypeAcc": 0}
        rm_ood = rag_summary["ood_results"]["metrics_percent"] if rag_summary else {"Macro_F1": 0, "TypeAcc": 0}
        id_mf1 = [58.90, 90.21, 94.88, bm_id["Macro_F1"], rm_id["Macro_F1"], im_id["Macro_F1"]]
        ood_mf1 = [59.44, 86.15, 90.26, bm_ood["Macro_F1"], rm_ood["Macro_F1"], im_ood["Macro_F1"]]
        id_tacc = [19.06, 86.77, 89.76, bm_id["TypeAcc"], rm_id["TypeAcc"], im_id["TypeAcc"]]
        ood_tacc = [19.63, 74.50, 78.65, bm_ood["TypeAcc"], rm_ood["TypeAcc"], im_ood["TypeAcc"]]

        x_m = np.arange(len(models))
        w_m = 0.36
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
        for ax, (ttl, v_id, v_ood) in zip(
            axes,
            [("Macro-F1 (%): test_id vs. test_ood", id_mf1, ood_mf1),
             ("TypeAcc (%): test_id vs. test_ood", id_tacc, ood_tacc)],
        ):
            b1 = ax.bar(x_m - w_m / 2, v_id, w_m, label="test_id (ID)", color="#2B6CB0")
            b2 = ax.bar(x_m + w_m / 2, v_ood, w_m, label="test_ood (OOD)", color="#DD6B20")
            ax.axvline(2.5, color="#718096", linestyle="--", linewidth=1.6)
            ax.set_ylim(0, 114)
            ax.set_title(ttl, fontsize=12.5, fontweight="bold")
            ax.set_xticks(x_m)
            ax.set_xticklabels(models, fontsize=9.5, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.45)
            ax.legend(fontsize=10, loc="upper left")
            for bars in (b1, b2):
                for bar in bars:
                    h = bar.get_height()
                    ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2),
                                textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
        axes[0].set_ylabel("Điểm số (%)", fontsize=12)
        plt.suptitle("Đối chiếu số liệu tham chiếu VLM (Ảnh+Claim) vs. Mô hình văn bản CPU (Khác đầu vào & kiến trúc)",
                     fontsize=13, fontweight="bold", y=1.01)
        plt.tight_layout()
        plt.savefig(score_dir / "comparison_author_vs_group.png", dpi=300, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    main()
