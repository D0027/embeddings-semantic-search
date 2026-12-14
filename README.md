# Embeddings and Semantic Search

Can search find the right answer when the question uses *different words* than the document? "I was charged two times" should find "billed twice for the same month". This repo compares keyword search, embedding search and a hybrid of both on a small help-center knowledge base, and reports where each one fails.

## Result

23 test queries against 40 articles, with `all-MiniLM-L6-v2` and a FAISS index:

| Method | Recall@1 | Recall@3 | MRR |
|---|---|---|---|
| TF-IDF (keyword search) | 26.1% (6/23) | 43.5% (10/23) | 0.378 |
| **Embeddings + FAISS** | **87.0% (20/23)** | **95.7% (22/23)** | **0.920** |
| Hybrid (Reciprocal Rank Fusion) | 65.2% (15/23) | 91.3% (21/23) | 0.798 |

![Comparison](results/comparison.png)

Recall@3 split by query type:

| Method | Paraphrase queries (20) | Keyword-style queries (3) |
|---|---|---|
| TF-IDF | 35% | 100% |
| Embeddings | 95% | 100% |
| Hybrid | 90% | 100% |

## What I found

- **Embeddings handle paraphrases; keyword search needs shared words.** On 12 of 23 queries, TF-IDF missed the top 3 while embeddings found the right article in the top 3 (11 of them at rank 1). Examples: "does it work without wifi" finds the offline-mode article, and "I was charged two times this month" finds the duplicate-charge article.
- **When the words match, both work.** All three methods got the 3 keyword-style queries right.
- **Hybrid was worse than embeddings alone here.** TF-IDF found no matching words for most paraphrase queries, so with equal weights it likely added noise. I did not test weighted fusion.
- **Not every miss is a clear error.** Embeddings ranked the right article first on 20 of 23 queries. The three others: "when will my order get to me" returned the express-shipping article first (the correct one ranked 6th), "cheaper plan for learners" returned annual plans before the student discount (rank 2), and "talk to a human at night" returned dark mode first (rank 2), which is a genuine miss. The test assumes one correct article per query, which penalizes reasonable alternatives.

![Embedding map](results/embedding_map.png)

*The 40 articles projected to 2D with PCA, coloured by topic.*

## How it works

1. **TF-IDF:** scikit-learn `TfidfVectorizer`, cosine similarity between query and article.
2. **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` turns every text into a 384-number vector. A FAISS `IndexFlatIP` over normalized vectors ranks articles by cosine similarity. The FAISS index is exact, so at this size it matches plain math. It matters at larger scale.
3. **Hybrid:** Reciprocal Rank Fusion, summing `1 / (60 + rank)` from both rankings.

**Scoring:** for each query I take the rank of the correct article. Recall@k is the share of queries with the answer in the top k, and MRR is the average of `1/rank`. Ties are counted against the method, so a keyword search that matches nothing cannot score well by luck.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook embeddings_semantic_search.ipynb
```

It also runs on Kaggle or Colab (turn Internet on, since the model is downloaded once). No API key is needed. Output files are written next to the notebook.

## Files

- `embeddings_semantic_search.ipynb`: the full experiment
- `results/results.csv`: the rank of the correct article for every query and method
- `results/summary.csv`: the metrics table
- `results/*.png`: charts

## Limitations

- The knowledge base and the queries are **synthetic**: made up for this demo, small, and not real customer data. One or two queries of difference is noise.
- Each query has exactly one accepted answer, which is stricter than real search.
- One English-only model (`all-MiniLM-L6-v2`). I did not test other models, languages or Hinglish.
- The hybrid used simple equal-weight fusion with no tuning.
- This demonstrates the idea. It is not a benchmark.

## Author

**Deepak Yadav** · [GitHub](https://github.com/D0027) · [LinkedIn](https://www.linkedin.com/in/deepakyadav027) · [Portfolio](https://d0027.github.io)

## License

MIT