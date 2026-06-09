from pathlib import Path

from .preprocessing import DataLoader, TextPreprocessor
from .sentiment import SentimentAnalyzer
from .chunking import Chunker
from .embedding_store import EmbeddingGenerator, VectorStore


class Pipeline:
    def __init__(self, data_dir: str = "data", persist_dir: str = None):
        self.data_dir = data_dir
        self.persist_dir = persist_dir
        self.loader = DataLoader(data_dir)
        self.preprocessor = TextPreprocessor()
        self.sentiment = SentimentAnalyzer()
        self.chunker = Chunker()
        self.embedder = EmbeddingGenerator()
        self.vector_store = VectorStore(persist_dir)

    def run(self):
        product_info = self.loader.load_product_info()
        reviews = self.loader.load_reviews()
        reviews = self.preprocessor.apply_to_dataframe(reviews)
        merged = TextPreprocessor.merge_data(reviews, product_info)
        merged = self.sentiment.apply_to_dataframe(merged)
        merged = self.chunker.apply_all(merged)

        for method in ("arbitrary", "tree", "hierarchy", "semantic"):
            col = f"{method}_chunks"
            chunks = EmbeddingGenerator.flatten_chunks(merged, col)
            embeddings = self.embedder.generate(chunks)
            self.vector_store.store(
                embeddings, chunks, f"{method}_vector_store"
            )

        return merged
