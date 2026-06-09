# Skincare RAG System

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Transformers](https://img.shields.io/badge/transformers-4.41%2B-orange)
![ChromaDB](https://img.shields.io/badge/chromadb-0.5%2B-green)

A **Retrieval-Augmented Generation (RAG)** system that enables natural-language querying of skincare product data by combining semantic search, sentiment analysis, and generative AI.

Users can ask questions about product ingredients, customer sentiment, skin-type suitability, and more — the system retrieves relevant context from a vector store and generates concise, accurate answers.

---

## Demo Queries

```
What are the ingredients of P439055?
Is P139000 suitable for sensitive skin?
What is the overall sentiment for P421277?
Compare the reviews of P439055 and P139000.
Summarize complaints about P460779.
```

---

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌───────────────┐
│  Product &   │───▶│  Text Pre-   │───▶│   Chunking    │
│  Review CSV  │    │  processing  │    │  (4 methods)  │
└─────────────┘    └──────────────┘    └───────┬───────┘
                                               │
┌─────────────┐    ┌──────────────┐            │
│  User Query │───▶│  T5-small    │            ▼
│  (natural   │    │  Generator   │    ┌───────────────┐
│   language) │    └──────┬───────┘    │  Sentence-    │
└─────────────┘           │            │  Transformer  │
                          │            │  Embeddings   │
                          ▼            └───────┬───────┘
                   ┌──────────────────┐        │
                   │  Intent Router   │◀───────┘
                   │  + Vector Store  │
                   │  (ChromaDB)      │
                   └──────────────────┘
```

### Pipeline Steps

1. **Data Loading** — Product info (51 items) and customer reviews (252 entries) from Sephora
2. **Preprocessing** — Tokenization, stopword removal, lemmatization via NLTK
3. **Sentiment Analysis** — DistilBERT classifies each review as POSITIVE / NEGATIVE
4. **Chunking** — Four strategies compared: arbitrary (fixed-size), tree (POS-tagged), hierarchy (paragraph), semantic (sentence-grouped)
5. **Embedding & Indexing** — `all-MiniLM-L6-v2` generates vector embeddings stored in ChromaDB
6. **Query Handling** — T5-small generates answers for open-ended questions (durability, experience, complaints); rule-based routing handles structured intents (ingredients, sentiment counts, skin suitability)

---

## Project Structure

```
├── src/                          # Reusable Python package
│   ├── preprocessing.py          # Data loading, NLTK cleaning, merging
│   ├── sentiment.py              # DistilBERT sentiment pipeline
│   ├── chunking.py               # 4 chunking strategies
│   ├── embedding_store.py        # SentenceTransformer + ChromaDB
│   ├── query_engine.py           # Intent router + T5 generation
│   └── pipeline.py               # End-to-end orchestration
├── notebooks/
│   └── skincare_rag_system.ipynb # Walkthrough notebook
├── data/
│   ├── product_info.csv          # Product catalog (51 products)
│   └── filtered_reviews.csv      # Customer reviews (252 entries)
├── requirements.txt
├── setup.py
└── README.md
```

---

## Installation

```bash
git clone https://github.com/Piyali-Narnaware/Skincare-RAG-System.git
cd Skincare-RAG-System
pip install -r requirements.txt
```

### Using the Python package

```python
from src.pipeline import Pipeline
from src.query_engine import QueryEngine

data = Pipeline().run()
engine = QueryEngine(data)

print(engine.handle("What are the ingredients of P439055?"))
print(engine.handle("What is the overall sentiment for P421277?"))
```

### Using the Jupyter notebook

```bash
jupyter notebook notebooks/skincare_rag_system.ipynb
```

---

## Results & Visualisations

### Sentiment Distribution per Product

DistilBERT classifies each review as POSITIVE or NEGATIVE. The chart below shows the sentiment breakdown across all 51 products — enabling quick identification of customer satisfaction trends.

![Sentiment Distribution](assets/sentiment_distribution.png)

### Embedding Visualisation (t-SNE)

Each chunking strategy produces a different embedding distribution. Semantic chunking (sentence-grouped) preserves the most coherent topical clusters, while arbitrary chunking yields the most uniform spread.

| Arbitrary | Tree | Hierarchy | Semantic |
|:---:|:---:|:---:|:---:|
| ![Arbitrary](assets/tsne_arbitrary.png) | ![Tree](assets/tsne_tree.png) | ![Hierarchy](assets/tsne_hierarchy.png) | ![Semantic](assets/tsne_semantic.png) |

### Review Analysis

The most frequent terms in processed reviews reflect common skincare concerns — "skin", "product", "use", "face", "oil" dominate the corpus.

![Word Frequency](assets/word_frequency.png)

---

## Dependencies

- Python 3.10+
- PyTorch, Transformers, Sentence-Transformers
- ChromaDB, scikit-learn, NLTK
- Pandas, NumPy, Matplotlib, Seaborn
