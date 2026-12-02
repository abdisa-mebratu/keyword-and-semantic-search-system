# This is a keyword and semantic search system.
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# ---------- Load the documents ----------
with open("documents.json", encoding="utf-8") as f:
    documents = json.load(f)

doc_ids = [d["id"] for d in documents]
doc_titles = [d["title"] for d in documents]
doc_texts = [d["title"] + ". " + d["text"] for d in documents]


# ---------- TF-IDF keyword search ----------
tfidf = TfidfVectorizer(stop_words="english")
tfidf_doc_vectors = tfidf.fit_transform(doc_texts)      # learn words, vectorize docs

def search_keyword(query, k=3):
    query_vector = tfidf.transform([query])
    scores = cosine_similarity(query_vector, tfidf_doc_vectors)[0]
    best = scores.argsort()[::-1][:k]                   # positions of top-k scores
    return [(doc_ids[i], doc_titles[i], round(float(scores[i]), 3)) for i in best if scores[i] > 0]             # skip docs sharing no words


# ---------- semantic search ----------
model = SentenceTransformer("all-MiniLM-L6-v2")
semantic_doc_vectors = model.encode(doc_texts, normalize_embeddings=True)  # done once

def search_semantic(query, k=3):
    query_vector = model.encode([query], normalize_embeddings=True)        # same model
    scores = cosine_similarity(query_vector, semantic_doc_vectors)[0]
    best = scores.argsort()[::-1][:k]
    return [(doc_ids[i], doc_titles[i], round(float(scores[i]), 3)) for i in best]

# ---------- Evaluation ----------
with open("queries.json", encoding="utf-8") as f:
    queries = json.load(f)

K = 3

def evaluate(search_function):
    hits = 0
    reciprocal_ranks = []
    per_query = []
    for q in queries:
        top_ids = [result[0] for result in search_function(q["query"], K)]

        rank = None                                   # rank of the FIRST relevant document
        for position, doc_id in enumerate(top_ids, start=1):
            if doc_id in q["relevant"]:
                rank = position
                break

        if rank is None:
            reciprocal_ranks.append(0)                
        else:
            hits += 1
            reciprocal_ranks.append(1 / rank)         # rank 1 -> 1, rank 2 -> 0.5, rank 3 -> 0.33
        per_query.append((q, top_ids, rank))

    hit_rate = hits / len(queries)
    mrr = sum(reciprocal_ranks) / len(queries)
    return hit_rate, mrr, per_query


results_a = evaluate(search_keyword)
results_b = evaluate(search_semantic)
# ---------- Comparison table ----------
print("System          Hit Rate@3   MRR@3")
print("A: TF-IDF       ", round(results_a[0] * 100, 1), "%     ", round(results_a[1], 3))
print("B: Semantic     ", round(results_b[0] * 100, 1), "%     ", round(results_b[1], 3))

# ---------- Query by query ----------
per_query_a = results_a[2]
per_query_b = results_b[2]

for i in range(len(queries)):
    q, top_a, rank_a = per_query_a[i]
    q, top_b, rank_b = per_query_b[i]
    print()
    print(q["id"], "|", q["type"], "|", q["query"])
    print("  Expected:", q["relevant"])
    print("  A -> rank:", rank_a, "| top 3:", top_a)
    print("  B -> rank:", rank_b, "| top 3:", top_b)

# ---------- failurs ----------
failed_queries = [
    ("I need a place to sleep near the university", "DOC-09"),
    ("I cannot afford my studies, is there free money?", "DOC-07"),
    ("How do I log in?", "DOC-01"),
    ("How do I register?", "DOC-02"),
]

for query, expected in failed_queries:
    print()
    print("Query:", query, "| expected:", expected)
    for name, search in [("A", search_keyword), ("B", search_semantic)]:
        results = search(query, 36)                      # ask for ALL documents
        ids = [r[0] for r in results]
        if expected in ids:
            position = ids.index(expected) + 1
        else:
            position = "not found (score 0)"
        print("  System", name, "-> expected doc position:", position)
        print("     top 5:", results[:5])

# ----------an improvement using hybrid search----------        
def search_hybrid(query, k=3, alpha=0.5):
    # alpha = weight of the keyword score, (1 - alpha) = weight of the semantic score
    keyword_scores = {doc_id: score for doc_id, title, score in search_keyword(query, len(documents))}
    semantic_scores = {doc_id: score for doc_id, title, score in search_semantic(query, len(documents))}

    combined = []
    for i in range(len(documents)):
        a = keyword_scores.get(doc_ids[i], 0)            # 0 if no words matched
        b = semantic_scores.get(doc_ids[i], 0)
        score = alpha * a + (1 - alpha) * b
        if score > 0:                                    # skip documents with no evidence at all
            combined.append((doc_ids[i], doc_titles[i], score))

    combined.sort(key=lambda item: item[2], reverse=True)          # best first
    return [(d, t, round(s, 3)) for d, t, s in combined[:k]]


# Main hybrid: equal weight for both systems (alpha = 0.5)
results_h = evaluate(lambda query, k: search_hybrid(query, k, 0.5))

print()
print("System          Hit Rate@3   MRR@3")
print("A: TF-IDF       ", round(results_a[0] * 100, 1), "%     ", round(results_a[1], 3))
print("B: Semantic     ", round(results_b[0] * 100, 1), "%     ", round(results_b[1], 3))
print("H: Hybrid 50/50 ", round(results_h[0] * 100, 1), "%     ", round(results_h[1], 3))

print()
print("Rank of the first correct document (None = not in top 3):")
for i in range(len(queries)):
    print(queries[i]["id"], queries[i]["query"])
    print("    A:", results_a[2][i][2], "| B:", results_b[2][i][2], "| Hybrid:", results_h[2][i][2])

# How much does the weight matter? (alpha 0 = only semantic, alpha 1 = only keyword)
print()
print("alpha (keyword weight)   Hit Rate@3   MRR@3")
for alpha in [0, 0.25, 0.5, 0.75, 1]:
    result = evaluate(lambda query, k: search_hybrid(query, k, alpha))
    print("   ", alpha, "                   ", round(result[0] * 100, 1), "%     ", round(result[1], 3))        