"""
University Search Engine: Keyword Search (TF-IDF) vs Semantic Search (Embeddings)

Install first:   pip install scikit-learn sentence-transformers numpy
Run:             python semantic_search_project.py
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

K = 3  # how many results we show (Top-K)

# =====================================================================
# STEP 1: THE DOCUMENTS  (our "toy boxes")
# =====================================================================
documents = {
    "DOC-01": "Password Recovery. Reset account passwords via the recovery page.",
    "DOC-02": "Course Registration. Register for courses in the student portal.",
    "DOC-03": "Tuition Payment. Pay tuition fees online or at bank branches.",
    "DOC-04": "Internet Connectivity. Check Wi-Fi settings or contact IT support.",
    "DOC-05": "Library Hours. The library is open from 8 AM to 10 PM on weekdays.",
    "DOC-06": "Exam Schedule. Final exam dates are posted on the academic calendar.",
    "DOC-07": "Scholarship Application. Apply for financial aid by submitting the scholarship form before the deadline.",
    "DOC-08": "Transcript Request. Request an official transcript from the registrar office.",
    "DOC-09": "Dormitory Housing. Apply for campus housing through the housing office.",
    "DOC-10": "JWT Authentication. Use JWT tokens to secure API login in the student portal.",
    "DOC-11": "General Authentication. Authentication verifies who a user is using passwords or fingerprints.",
    "DOC-12": "Caching. A cache stores results so the system does not repeat the same request.",
}
doc_ids = list(documents.keys())
doc_texts = list(documents.values())

# =====================================================================
# STEP 2: THE ANSWER KEY  (question -> the correct document)
# =====================================================================
answer_key = {
    "I forgot my password": "DOC-01",
    "How do I sign up for classes?": "DOC-02",
    "Where can I pay my university fees?": "DOC-03",
    "I cannot get online on my laptop": "DOC-04",
    "When can I borrow books and study quietly?": "DOC-05",
    "What day is my last test of the semester?": "DOC-06",
    "I cannot afford my studies, is there free money?": "DOC-07",
    "I need a paper showing all my grades": "DOC-08",
    "I need a place to sleep near the university": "DOC-09",
    "JWT authentication": "DOC-10",
    "Avoid repeated fetching": "DOC-12",
}
queries = list(answer_key.keys())


# =====================================================================
# STEP 3: SYSTEM A, TF-IDF keyword search
# =====================================================================
def build_system_a():
    vectorizer = TfidfVectorizer(stop_words="english")
    doc_matrix = vectorizer.fit_transform(doc_texts)  # learn words + score docs

    def search(query, k=K):
        q_vec = vectorizer.transform([query])
        scores = cosine_similarity(q_vec, doc_matrix)[0]
        best = np.argsort(scores)[::-1][:k]  # highest score first
        # A keyword system has NOTHING to say when no words match (score 0)
        return [(doc_ids[i], float(scores[i])) for i in best if scores[i] > 0]

    return search


# =====================================================================
# STEP 4: SYSTEM B, embeddings + cosine similarity
# =====================================================================
def build_system_b():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")  # turns text into 384 numbers
    doc_vectors = model.encode(doc_texts, normalize_embeddings=True)  # done ONCE

    def search(query, k=K):
        q_vec = model.encode([query], normalize_embeddings=True)  # SAME model
        scores = cosine_similarity(q_vec, doc_vectors)[0]
        best = np.argsort(scores)[::-1][:k]
        return [(doc_ids[i], float(scores[i])) for i in best]

    return search


# =====================================================================
# STEP 6: METRICS
# =====================================================================
def evaluate(search_fn):
    hits, reciprocal_ranks, details = 0, [], []
    for q in queries:
        correct = answer_key[q]
        top = [d for d, _ in search_fn(q)]
        if correct in top:
            hits += 1
            rank = top.index(correct) + 1
            reciprocal_ranks.append(1 / rank)
        else:
            rank = None
            reciprocal_ranks.append(0.0)
        details.append((q, correct, top, rank))
    hit_rate = hits / len(queries)
    mrr = sum(reciprocal_ranks) / len(queries)
    return hit_rate, mrr, details


# =====================================================================
# STEP 5, 6, 7: run everything, print results and failures
# =====================================================================
def report(name, search_fn):
    hit_rate, mrr, details = evaluate(search_fn)
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
    print(f"Hit Rate@{K}: {hit_rate:.0%}     MRR@{K}: {mrr:.2f}\n")
    for q, correct, top, rank in details:
        status = f"rank {rank}" if rank else "MISSED"
        print(f"  {q!r:45} correct={correct}  top{K}={top}  -> {status}")
    return details


if __name__ == "__main__":
    details_a = report("SYSTEM A: TF-IDF keyword search", build_system_a())

    try:
        details_b = report("SYSTEM B: semantic search (embeddings)", build_system_b())
    except Exception as e:
        details_b = None
        print("\nSystem B could not run here:", type(e).__name__, str(e)[:150])
        print("Run it on your own computer with internet (pip install sentence-transformers).")

    # STEP 7: failure analysis
    print(f"\n{'=' * 70}\nSTEP 7: FAILURE CASES (write WHY next to each one!)\n{'=' * 70}")
    for label, det in (("System A", details_a), ("System B", details_b)):
        if det is None:
            continue
        for q, correct, top, rank in det:
            if rank != 1:
                print(f"  [{label}] {q!r}: correct={correct}, got {top}")