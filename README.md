# Skincare Product Insight System

A Python proof of concept for querying skincare product and review data in natural language. The pipeline combines text processing, sentiment classification, semantic retrieval and a small language model to return responses grounded in retrieved product and review content.

## Dataset

- 51 product records
- 252 customer reviews
- Source files: `data/product_info.csv` and `data/filtered_reviews.csv`

## Pipeline

1. Load product and review records, then clean and combine text fields
2. Apply NLTK tokenisation, stop-word removal and lemmatisation
3. Classify review sentiment with DistilBERT
4. Compare four chunking approaches: fixed-size, POS-tagged tree, paragraph hierarchy and sentence-grouped semantic chunks
5. Embed chunks with `all-MiniLM-L6-v2` and store them in ChromaDB
6. Route structured questions to rule-based handlers and use T5-small for open-ended responses

## Example questions

```text
What are the ingredients of P439055?
What is the overall sentiment for P421277?
Compare the reviews of P439055 and P139000.
```

## Results and evaluation limits

The repository includes sentiment and embedding visualisations plus a walkthrough notebook. The project demonstrates an end-to-end retrieval and response pipeline; it does not report a formal benchmark for retrieval relevance or generated-answer factuality. Treat generated responses as a prototype output and verify them against the source records.

The system analyses product descriptions and customer reviews. It does not provide medical advice or validate product suitability for an individual's health needs.

## Visuals\n\n![Review sentiment distribution](assets/sentiment_distribution.png)\n\nThe repository also includes embedding and review-frequency charts in `assets/`.\n\n## Run locally

```bash
git clone https://github.com/Piyali-Narnaware/Skincare-RAG-System.git
cd Skincare-RAG-System
pip install -r requirements.txt
jupyter notebook notebooks/skincare_rag_system.ipynb
```

To run the package pipeline:

```python
from src.pipeline import Pipeline
from src.query_engine import QueryEngine

data = Pipeline().run()
engine = QueryEngine(data)
print(engine.handle("What are the ingredients of P439055?"))
```

## Repository structure

- `src/`: preprocessing, sentiment, chunking, embeddings, query handling and pipeline modules
- `notebooks/skincare_rag_system.ipynb`: walkthrough
- `data/`: product and review CSV files
- `assets/`: sentiment, embedding and review visualisations

## Main dependencies

Python 3.10+, PyTorch, Transformers, Sentence-Transformers, ChromaDB, scikit-learn, NLTK, Pandas, NumPy, Matplotlib and Seaborn
