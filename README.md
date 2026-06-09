# Skincare RAG System

A Retrieval-Augmented Generation (RAG) system for skincare product recommendations. This project leverages large language models, sentiment analysis, and vector databases to provide intelligent responses to customer queries about skincare products.

## Overview

This system processes skincare product information and customer reviews to answer user queries about products, ingredients, and customer sentiment. It combines multiple NLP techniques to deliver accurate and context-aware responses.

## Key Components

1. **Data Loading & Preprocessing** - Loads product info and customer reviews, performs text cleaning, tokenization, and lemmatization
2. **Sentiment Analysis** - Uses DistilBERT to classify reviews as positive or negative
3. **Chunking & Embedding** - Implements multiple chunking strategies (arbitrary, tree, hierarchical, semantic) and generates embeddings using SentenceTransformer (`all-MiniLM-L6-v2`)
4. **Vector Store** - Stores embeddings in ChromaDB for efficient similarity search
5. **Query Handling** - Uses T5-small model to generate responses to user queries based on retrieved context

## Dataset

- **Product Info**: 51 skincare products with ingredients, prices, categories, and highlights
- **Customer Reviews**: 252 filtered reviews with ratings, sentiment, and user metadata

## Tech Stack

- Python, Pandas, NLTK
- HuggingFace Transformers (DistilBERT, T5-small)
- Sentence Transformers (`all-MiniLM-L6-v2`)
- ChromaDB (vector database)
- LlamaIndex

## Getting Started

### Prerequisites

```bash
pip install pandas nltk transformers sentence-transformers chromadb llama-index ipywidgets
```

### Usage

Open the Jupyter notebook `U5587270_IB9CW0.ipynb` and run all cells. The notebook walks through the complete pipeline from data loading to query handling.

## Project Structure

```
├── U5587270_IB9CW0.ipynb      # Main notebook with full implementation
├── filtered_reviews.csv        # Customer review dataset
├── product_info(file).csv      # Product information dataset
├── U5587270_IB9CW0.docx        # Project documentation
├── .gitignore
└── README.md
```
