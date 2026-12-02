# Building and Evaluating a Semantic Search System

A small University FAQ search engine that compares two ways of finding the right document:

- **System A: keyword search.** TF-IDF + cosine similarity (scikit-learn).
- **System B: semantic search.** Sentence embeddings from the pretrained model `all-MiniLM-L6-v2` (sentence-transformers) + cosine similarity.
- **Improvement (Step 5): hybrid search.** A weighted mix of the two scores.

Both systems are evaluated on the same 12 test queries with **Hit Rate@3** and **MRR@3**.

## Files

| File | What it is |
| --- | --- |
| `documents.json` | The 36 University FAQ documents (`id`, `title`, `text`). Invented for this project. |
| `queries.json` | The 12 test queries, their type, and the correct document(s) (`relevant`). |
| `search_project.py` | All the code: System A, System B, evaluation, failure diagnostic, hybrid search. |
| `requirements.txt` | The Python libraries to install. |
| `README.md` | This file. |

Keep the four project files in **one folder**. The code opens `documents.json` and `queries.json` from the folder you run it in.

## Setup

You need Python 3.9 or newer and an internet connection for the first run (the model is downloaded once, about 90 MB, then cached on your computer).

1. Open a terminal in the project folder.
2. (Recommended) Create and activate a virtual environment:

   ```
   python -m venv env
   env\Scripts\activate          # Windows
   source env/bin/activate       # macOS / Linux
   ```

3. Install the libraries:

   ```
   scikit-learn
   sentence-transformers
   numpy
   
   ```

## Run

```
python search_project.py
```

The script prints, in this order:

1. **Step 3: evaluation.** A comparison table (Hit Rate@3 and MRR@3 for A and B), then every query with the rank of the first correct document for each system. `rank: None` means the correct document was not in the top 3.
2. **Step 4: diagnostic.** For four failed queries, the position of the expected document among all 36, and the top 5 results with scores.
3. **Step 5: hybrid search.** A three-system comparison table, the per-query ranks for A, B and Hybrid, and a table showing how the result changes with the keyword weight `alpha`.

## Expected results

These are the results we obtained. Rank-based results should reproduce exactly. Similarity scores may differ slightly in the third decimal with other library or model versions.

| System | Hit Rate@3 | MRR@3 |
| --- | --- | --- |
| A: TF-IDF keyword | 66.7% | 0.667 |
| B: Semantic | 83.3% | 0.792 |
| H: Hybrid (alpha = 0.5) | 83.3% | 0.750 |

Hybrid search with different keyword weights (alpha = 0 is semantic only, alpha = 1 is keyword only):

| alpha | Hit Rate@3 | MRR@3 |
| --- | --- | --- |
| 0 | 83.3% | 0.792 |
| 0.25 | 83.3% | 0.792 |
| 0.5 | 83.3% | 0.750 |
| 0.75 | 75.0% | 0.708 |
| 1 | 66.7% | 0.667 |

## How it works

- **Documents.** Each system reads a document as `title + ". " + text`.
- **System A.** `TfidfVectorizer(stop_words="english")` learns the vocabulary from the documents. The query is turned into the same kind of vector and compared with cosine similarity. Documents that share no word with the query score 0 and are not returned.
- **System B.** The model encodes all documents once. Each query is encoded with the same model, and cosine similarity ranks the documents.
- **Hybrid.** `score = alpha * keyword score + (1 - alpha) * semantic score`. Documents with a combined score of 0 are skipped.
- **Metrics.** Hit Rate@3 is the share of queries with a correct document in the top 3. MRR@3 averages 1, 1/2 or 1/3 for the rank of the first correct document, and 0 when it is outside the top 3.

## Changing the data

- Add or edit documents in `documents.json`. Keep the `id`, `title` and `text` fields, and keep ids unique.
- Add or edit queries in `queries.json`. For each query, list every correct document id in `relevant`, and decide them **before** looking at any results.
- Run the script again. Nothing in the code needs to change.

## Troubleshooting

- **`FileNotFoundError: documents.json`**: run the script from the folder that contains the JSON files.
- **`ModuleNotFoundError`**: the libraries are not installed in the active environment. Run `pip install -r requirements.txt` again.
- **Model download fails**: the first run needs internet access. Once the model is cached it works offline.
- **"You are sending unauthenticated requests to the HF Hub"**: this warning is harmless. It only means the model was downloaded without a Hugging Face account.

## Limitations

- Only 12 test queries, so the results are indicative, not proof.
- The documents and queries were written by the project author, so the test is not independent.
- One embedding model and one way of combining scores were tested.
