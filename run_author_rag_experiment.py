"""Thực nghiệm Hướng 1 — Cải tiến theo đề xuất của Tác giả (Mục 8: External Knowledge Retrieval / RAG).

Xây dựng Kho tri thức thế giới (World-Knowledge Base) chỉ từ tập train.json (2.561 tri thức,
tuyệt đối không dùng val/test để tránh rò rỉ), truy xuất tri thức liên quan nhất cho mỗi cặp
(Claim, Observation) bằng TF-IDF cosine similarity và bổ sung đặc trưng đối chiếu tri thức.
"""

import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity, paired_cosine_distances

from run_local_experiment import evaluate_split, extract_clean_text, resolve_split


def main():
    print("=" * 76)
    print("THỰC NGHIỆM HƯỚNG 1: CẢI TIẾN THEO ĐỀ XUẤT TÁC GIẢ (RAG WORLD-KNOWLEDGE)")
    print("=" * 76)

    tr = json.loads(resolve_split("train").read_text(encoding="utf-8"))
    tid = json.loads(resolve_split("test_id").read_text(encoding="utf-8"))
    tood = json.loads(resolve_split("test_ood").read_text(encoding="utf-8"))

    # Xây dựng Kho tri thức thế giới chỉ từ train.json (0% data leakage)
    kb_docs = []
    for x in tr:
        wk = x.get("gt_world_knowledge", "")
        if wk and wk != "None":
            kb_docs.append(re.sub(r"\b(in)?consistent(ly|cy)?\b", "", wk, flags=re.I))
    kb_docs = list(dict.fromkeys(kb_docs))
    print(f"[KB Index] Đã lập chỉ mục {len(kb_docs)} tri thức thế giới từ train.json.")

    vec_kb = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True)
    X_kb = vec_kb.fit_transform(kb_docs)

    def retrieve_and_featurize(ds: list[dict]):
        claims = [x.get("claim", "") for x in ds]
        obs_only = [extract_clean_text({"claim": "", "cot_response": x.get("cot_response", "")}) for x in ds]
        Qc = vec_kb.transform(claims)
        Qo = vec_kb.transform(obs_only)
        sims_c = cosine_similarity(Qc, X_kb)
        top_idx = np.argmax(sims_c, axis=1)
        top_sim_c = sims_c[np.arange(len(ds)), top_idx]
        sim_o_kb = 1.0 - paired_cosine_distances(Qo, X_kb[top_idx])
        aug_texts = [f"{c} {o} [KB] {kb_docs[i]}" for c, o, i in zip(claims, obs_only, top_idx)]
        kb_feats = csr_matrix(np.column_stack([top_sim_c, sim_o_kb, top_sim_c - sim_o_kb]))
        return aug_texts, kb_feats

    aug_tr, kb_tr = retrieve_and_featurize(tr)
    vec_rag = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True)
    X_tr = hstack([vec_rag.fit_transform(aug_tr), kb_tr])
    y_tr = ["CONSISTENT" if x["image_type"] == "original" else x["edit_type"] for x in tr]

    clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=42)
    clf.fit(X_tr, y_tr)

    aug_id, kb_id = retrieve_and_featurize(tid)
    aug_ood, kb_ood = retrieve_and_featurize(tood)
    preds_id = clf.predict(hstack([vec_rag.transform(aug_id), kb_id]))
    preds_ood = clf.predict(hstack([vec_rag.transform(aug_ood), kb_ood]))

    pred_dir = Path("results/predictions")
    score_dir = Path("results/scored")
    score_dir.mkdir(parents=True, exist_ok=True)

    rep_id = evaluate_split(tid, preds_id, "test_id", pred_dir / "mic_id_author_rag.jsonl")
    rep_ood = evaluate_split(tood, preds_ood, "test_ood", pred_dir / "mic_ood_author_rag.jsonl")

    summary = {
        "run_name": "author_rag_world_knowledge_cpu",
        "method": "External World-Knowledge Retrieval (Author Section 8 Proposal) + Balanced LogisticRegression",
        "kb_size_train_only": len(kb_docs),
        "seed": 42,
        **rep_id,
        "ood_results": rep_ood,
    }
    (score_dir / "mic_id_author_rag.summary.json").write_text(
        json.dumps(summary, indent=4, ensure_ascii=False), encoding="utf-8"
    )

    for label, rep in [("TEST_ID (N=1,406)", rep_id), ("TEST_OOD (N=1,396)", rep_ood)]:
        m = rep["metrics_percent"]
        cm = rep["confusion_matrix"]
        tn, fp = cm["CONSISTENT"]["CONSISTENT"], cm["CONSISTENT"]["INCONSISTENT"]
        fn, tp = cm["INCONSISTENT"]["CONSISTENT"], cm["INCONSISTENT"]["INCONSISTENT"]
        print(f"  [{label}] TN={tn} FP={fp} FN={fn} TP={tp} | "
              f"Macro-F1={m['Macro_F1']:.2f}% Acc={m['Accuracy']:.2f}% TypeAcc={m['TypeAcc']:.2f}%")


if __name__ == "__main__":
    main()

