"""Thực nghiệm Retrieval-based Classification trên Kho tri thức nội bộ MIC-Bench (train-only).

Lưu ý phạm vi: Hướng này xây dựng kho tri thức từ trường gt_world_knowledge của tập train.json
(2.561 bản ghi, tuyệt đối không dùng val/test) và truy xuất bằng TF-IDF cosine similarity.
Khác với đề xuất mở của tác giả (truy xuất tri thức bên ngoài như Wikipedia), đây là phiên bản
Retrieval nội bộ dựa trên các trường hợp đã biết trên CPU.
"""

import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity, paired_cosine_distances

from run_local_experiment import (
    EVAL_WORDS_RE,
    evaluate_split,
    extract_clean_fields,
    resolve_split,
)


def main():
    print("=" * 76)
    print("THỰC NGHIỆM RETRIEVAL-BASED CLASSIFICATION (KHO TRI THỨC TRAIN-ONLY)")
    print("=" * 76)

    t0 = time.perf_counter()
    tr = json.loads(resolve_split("train").read_text(encoding="utf-8"))
    tid = json.loads(resolve_split("test_id").read_text(encoding="utf-8"))
    tood = json.loads(resolve_split("test_ood").read_text(encoding="utf-8"))

    # Xây dựng Kho tri thức nội bộ chỉ từ train.json (0% val/test leakage)
    kb_docs = []
    for x in tr:
        wk = x.get("gt_world_knowledge", "")
        if wk and wk != "None":
            wk_clean = EVAL_WORDS_RE.sub("", wk).strip()
            if wk_clean:
                kb_docs.append(wk_clean)
    kb_docs = list(dict.fromkeys(kb_docs))
    print(f"[KB Index] Đã lập chỉ mục {len(kb_docs)} tri thức từ train.json.")

    vec_kb = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True)
    X_kb = vec_kb.fit_transform(kb_docs)

    def retrieve_and_featurize(ds: list[dict], top_k: int = 1):
        claims, obs_only = [], []
        for x in ds:
            c, o, _, _ = extract_clean_fields(x)
            claims.append(c)
            obs_only.append(o)
        Qc = vec_kb.transform(claims)
        Qo = vec_kb.transform(obs_only)
        sims_c = cosine_similarity(Qc, X_kb)
        top_indices = np.argsort(-sims_c, axis=1)[:, :top_k]
        aug_texts, kb_feats, sim_c_top1_list, sim_o_top1_list, top1_idx_list = [], [], [], [], []
        for i in range(len(ds)):
            idxs = top_indices[i]
            top1 = int(idxs[0])
            top1_idx_list.append(top1)
            kb_join = " ".join(kb_docs[j] for j in idxs)
            aug_texts.append(f"{claims[i]} {obs_only[i]} [KB] {kb_join}")
            sc1 = float(sims_c[i, top1])
            so1 = float(1.0 - paired_cosine_distances(Qo[i], X_kb[top1])[0])
            sc_mean = float(np.mean(sims_c[i, idxs]))
            sim_c_top1_list.append(sc1)
            sim_o_top1_list.append(so1)
            kb_feats.append([sc1, so1, sc1 - so1, sc_mean])
        return aug_texts, csr_matrix(np.array(kb_feats)), sim_c_top1_list, sim_o_top1_list, top1_idx_list

    y_tr = ["CONSISTENT" if x["image_type"] == "original" else x["edit_type"] for x in tr]

    # Thử nghiệm top-k (k = 1, 3, 5)
    top_k_results = {}
    best_artifacts = None
    for k in (1, 3, 5):
        t_k = time.perf_counter()
        aug_tr, kb_tr, _, _, _ = retrieve_and_featurize(tr, top_k=k)
        vec_rag = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True)
        X_tr = hstack([vec_rag.fit_transform(aug_tr), kb_tr])
        clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=42)
        clf.fit(X_tr, y_tr)

        aug_id, kb_id, sc_id, so_id, idx_id = retrieve_and_featurize(tid, top_k=k)
        aug_ood, kb_ood, sc_ood, so_ood, idx_ood = retrieve_and_featurize(tood, top_k=k)
        preds_id = clf.predict(hstack([vec_rag.transform(aug_id), kb_id]))
        preds_ood = clf.predict(hstack([vec_rag.transform(aug_ood), kb_ood]))

        pred_dir = Path("results/predictions")
        rep_id = evaluate_split(tid, preds_id, "test_id", pred_dir / "mic_id_author_rag.jsonl" if k == 1 else None)
        rep_ood = evaluate_split(tood, preds_ood, "test_ood", pred_dir / "mic_ood_author_rag.jsonl" if k == 1 else None)

        top_k_results[f"top_{k}"] = {
            "top_k": k,
            "runtime_sec": round(time.perf_counter() - t_k, 3),
            "test_id": rep_id["metrics_percent"],
            "test_id_cm": rep_id["confusion_matrix"],
            "test_ood": rep_ood["metrics_percent"],
            "test_ood_cm": rep_ood["confusion_matrix"],
        }
        print(
            f"  [top-{k}] ID: Macro-F1={rep_id['metrics_percent']['Macro_F1']:.2f}% TypeAcc={rep_id['metrics_percent']['TypeAcc']:.2f}% | "
            f"OOD: Macro-F1={rep_ood['metrics_percent']['Macro_F1']:.2f}% TypeAcc={rep_ood['metrics_percent']['TypeAcc']:.2f}%"
        )
        if k == 1:
            best_artifacts = (rep_id, rep_ood, sc_id, so_id, sc_ood, so_ood)

    rep_id, rep_ood, sc_id, so_id, sc_ood, so_ood = best_artifacts
    score_dir = Path("results/scored")
    score_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "run_name": "internal_retrieval_mic_bench_cpu",
        "method": "Internal Retrieval-based Classification (Train-only KB, Top-1 TF-IDF Cosine + Balanced LogisticRegression)",
        "kb_size_train_only": len(kb_docs),
        "seed": 42,
        "total_runtime_sec": round(time.perf_counter() - t0, 3),
        "cosine_stats": {
            "test_id_claim_kb_mean": round(float(np.mean(sc_id)), 4),
            "test_id_obs_kb_mean": round(float(np.mean(so_id)), 4),
            "test_ood_claim_kb_mean": round(float(np.mean(sc_ood)), 4),
            "test_ood_obs_kb_mean": round(float(np.mean(so_ood)), 4),
        },
        "top_k_ablation": top_k_results,
        **rep_id,
        "ood_results": rep_ood,
    }
    (score_dir / "mic_id_author_rag.summary.json").write_text(
        json.dumps(summary, indent=4, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
