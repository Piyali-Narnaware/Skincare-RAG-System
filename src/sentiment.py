import pandas as pd
from transformers import pipeline


class SentimentAnalyzer:
    MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

    def __init__(self):
        self._pipeline = pipeline("sentiment-analysis", model=self.MODEL_NAME)

    def analyze(self, text: str):
        result = self._pipeline(text)[0]
        return result["label"], result["score"]

    def apply_to_dataframe(
        self, df: pd.DataFrame, text_column: str = "processed_review"
    ) -> pd.DataFrame:
        df = df.copy()
        results = df[text_column].apply(self.analyze)
        df["sentiment"] = results.apply(lambda x: x[0])
        df["sentiment_score"] = results.apply(lambda x: x[1])
        return df
