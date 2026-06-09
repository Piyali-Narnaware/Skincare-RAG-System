from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


class EmbeddingGenerator:
    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self):
        self.model = SentenceTransformer(self.MODEL_NAME)

    def generate(self, chunks: List[Union[str, List[str], np.ndarray]]) -> List:
        embeddings = []
        for chunk in chunks:
            if isinstance(chunk, list):
                for sub in chunk:
                    embeddings.append(self.model.encode(sub).tolist())
            elif isinstance(chunk, str):
                embeddings.append(self.model.encode([chunk]).tolist()[0])
            elif isinstance(chunk, np.ndarray):
                embeddings.append(self.model.encode(chunk.tolist()).tolist())
        return embeddings

    @staticmethod
    def flatten_chunks(df, column: str) -> List[str]:
        return df[column].explode().tolist()


class VectorStore:
    def __init__(self, persist_directory: str = None):
        self.client = (
            chromadb.PersistentClient(path=persist_directory)
            if persist_directory
            else chromadb.Client()
        )
        self.embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name=EmbeddingGenerator.MODEL_NAME
        )

    def store(
        self,
        embeddings: List,
        chunks: List[str],
        collection_name: str,
    ):
        existing = self.client.list_collections()
        if collection_name in [c.name for c in existing]:
            self.client.delete_collection(collection_name)

        collection = self.client.create_collection(
            name=collection_name, embedding_function=self.embedding_fn
        )
        for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            collection.add(
                documents=[chunk], embeddings=[emb], ids=[str(idx)]
            )
        return collection
