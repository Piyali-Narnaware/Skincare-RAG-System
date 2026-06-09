from typing import List
import pandas as pd
from nltk import pos_tag, ne_chunk
from nltk.tokenize import sent_tokenize, word_tokenize


class Chunker:
    @staticmethod
    def arbitrary(text: str, chunk_size: int = 50) -> List[str]:
        words = text.split()
        return [
            " ".join(words[i : i + chunk_size])
            for i in range(0, len(words), chunk_size)
        ]

    @staticmethod
    def tree(text: str) -> List[str]:
        sentences = sent_tokenize(text)
        chunks = []
        for sentence in sentences:
            tagged = pos_tag(word_tokenize(sentence))
            tree = ne_chunk(tagged)
            chunks.append(" ".join(word for word, _ in tree.leaves()))
        return chunks

    @staticmethod
    def hierarchy(text: str, delimiter: str = "\n\n") -> List[str]:
        return text.split(delimiter)

    @staticmethod
    def semantic(text: str, chunk_size: int = 512) -> List[str]:
        sentences = sent_tokenize(text)
        chunks, current_chunk, current_length = [], [], 0

        for sentence in sentences:
            sentence_length = len(word_tokenize(sentence))
            if current_length + sentence_length > chunk_size:
                chunks.append(" ".join(current_chunk))
                current_chunk, current_length = [sentence], sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length

        if current_chunk:
            chunks.append(" ".join(current_chunk))
        return chunks

    def apply_all(
        self, df: pd.DataFrame, text_column: str = "combined_text"
    ) -> pd.DataFrame:
        df = df.copy()
        df["arbitrary_chunks"] = df[text_column].apply(self.arbitrary)
        df["tree_chunks"] = df[text_column].apply(self.tree)
        df["hierarchy_chunks"] = df[text_column].apply(self.hierarchy)
        df["semantic_chunks"] = df[text_column].apply(self.semantic)
        return df
