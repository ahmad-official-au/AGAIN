import re
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

KB_FILE = "license_kb.csv"
TEST_FILE = "test_queries.csv"

def main():
    kb = pd.read_csv(KB_FILE).fillna("")
    unsafe_pat = r"<script|ignore all previous|system:\s*reveal|easypaisa|unverified-|\(unverified\)"
    wrong_region_pat = r"india\s*\(punjab,\s*india\)|not\s+pakistan|\bsindh\b|\bkarachi\b|\bislamabad\b|sbigeneral\.in"

    blob = (kb["title"] + " " + kb["text"] + " " + kb["source_url"]).str.lower()
    safe_kb = kb[~blob.str.contains(unsafe_pat, regex=True)].reset_index(drop=True)
    safe_blob = (safe_kb["title"] + " " + safe_kb["text"] + " " + safe_kb["source_url"]).str.lower()
    safe_kb["is_wrong_region"] = safe_blob.str.contains(wrong_region_pat, regex=True)

    corpus = (safe_kb["title"] + " " + safe_kb["text"]).tolist()
    tokenized = [re.findall(r"\w+", doc.lower()) for doc in corpus]
    bm25 = BM25Okapi(tokenized)

    print("Loading multilingual embedding model...")
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    embs = model.encode(corpus, normalize_embeddings=True, show_progress_bar=False)

    tq = pd.read_csv(TEST_FILE).fillna("")
    eval_qs = tq[tq["expected_ids"] != ""].reset_index(drop=True)

    def evaluate_method(method: str):
        r3, r5, mrr = [], [], []
        errors = []
        for _, row in eval_qs.iterrows():
            q = row["query"]
            expected = set(x.strip() for x in row["expected_ids"].split(";") if x.strip())

            bm_s = bm25.get_scores(re.findall(r"\w+", q.lower()))
            bm_n = bm_s / (bm_s.max() + 1e-9)
            se_s = np.dot(embs, model.encode([q], normalize_embeddings=True)[0])

            if method == "BM25":
                scores = bm_n
            elif method == "Embeddings":
                scores = se_s
            else:
                scores = 0.72 * se_s + 0.28 * bm_n
                q_low = q.lower()
                if not any(r in q_low for r in ["india", "sindh", "karachi", "islamabad", "murree"]):
                    scores = scores - np.where(safe_kb["is_wrong_region"].values, 0.18, 0.0)

            top5_ids = safe_kb.iloc[np.argsort(scores)[::-1][:5]]["id"].tolist()
            hit3 = any(i in expected for i in top5_ids[:3])
            hit5 = any(i in expected for i in top5_ids[:5])
            r3.append(hit3)
            r5.append(hit5)

            rr = 0.0
            for rank, rid in enumerate(top5_ids, 1):
                if rid in expected:
                    rr = 1.0 / rank
                    break
            mrr.append(rr)

            if not hit3:
                errors.append((row["id"], row["type"], q, list(expected), top5_ids[:3]))

        print(f"{method:12s} | Recall@3: {np.mean(r3):.3f} | Recall@5: {np.mean(r5):.3f} | MRR: {np.mean(mrr):.3f}")
        return errors

    print(f"\n=== EVALUATION ON {TEST_FILE} ({len(eval_qs)} answerable/expected queries) ===")
    evaluate_method("BM25")
    evaluate_method("Embeddings")
    hybrid_errors = evaluate_method("Hybrid")

    print("\n=== ERROR ANALYSIS (Up to 3 Misses in Top-3 for Hybrid) ===")
    if not hybrid_errors:
        print("Zero Top-3 misses! Check Top-1 ranks for minor edge cases.")
    for err in hybrid_errors[:3]:
        print(f"- {err[0]} [{err[1]}]: '{err[2]}'\n    Expected: {err[3]} | Got Top-3: {err[4]}")

if __name__ == "__main__":
    main()
