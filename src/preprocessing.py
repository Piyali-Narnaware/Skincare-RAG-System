import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from pathlib import Path


class DataLoader:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)

    def load_product_info(self, filename: str = "product_info.csv") -> pd.DataFrame:
        path = self.data_dir / filename
        return pd.read_csv(path, encoding="ISO-8859-1")

    def load_reviews(self, filename: str = "filtered_reviews.csv") -> pd.DataFrame:
        path = self.data_dir / filename
        return pd.read_csv(path, encoding="ISO-8859-1")


class TextPreprocessor:
    def __init__(self):
        self._download_nltk_resources()
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def _download_nltk_resources(self):
        resources = [
            "punkt", "stopwords", "wordnet",
            "averaged_perceptron_tagger", "words",
        ]
        for resource in resources:
            try:
                nltk.data.find(f"tokenizers/{resource}")
            except LookupError:
                nltk.download(resource, quiet=True)

    def preprocess(self, text: str) -> str:
        tokens = word_tokenize(text.lower())
        tokens = [
            self.lemmatizer.lemmatize(word)
            for word in tokens
            if word.isalpha() and word not in self.stop_words
        ]
        return " ".join(tokens)

    def apply_to_dataframe(
        self, df: pd.DataFrame, column: str = "reviews"
    ) -> pd.DataFrame:
        df = df.copy()
        df["processed_review"] = df[column].apply(self.preprocess)
        return df

    @staticmethod
    def merge_data(
        reviews: pd.DataFrame,
        product_info: pd.DataFrame,
    ) -> pd.DataFrame:
        product_info["combined_text"] = (
            product_info["ingredients"].fillna("")
            + " "
            + product_info["highlights"].fillna("")
        )
        merged = pd.merge(reviews, product_info, on="product_id")
        merged["combined_text"] = (
            merged["processed_review"] + " " + merged["combined_text"]
        )
        return merged
