import re
import pandas as pd
from transformers import T5Tokenizer, T5ForConditionalGeneration


class QueryEngine:
    T5_MODEL = "t5-small"

    def __init__(self, merged_data: pd.DataFrame):
        self.data = merged_data
        self.tokenizer = T5Tokenizer.from_pretrained(self.T5_MODEL)
        self.t5_model = T5ForConditionalGeneration.from_pretrained(self.T5_MODEL)

    def _extract_product_id(self, query: str):
        match = re.search(r"P\d+", query)
        return match.group(0) if match else None

    def _extract_two_product_ids(self, query: str):
        ids = re.findall(r"P\d+", query)
        return ids[:2] if len(ids) >= 2 else None

    def _generate_answer(self, prompt: str) -> str:
        inputs = self.tokenizer.encode(prompt, return_tensors="pt")
        outputs = self.t5_model.generate(
            inputs, max_length=100, num_return_sequences=1
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def handle(self, query: str) -> str:
        q = query.lower()

        if "ingredients" in q:
            pid = self._extract_product_id(query)
            if not pid:
                return "Product ID not found in query."
            row = self.data.loc[self.data["product_id"] == pid, "ingredients"]
            if row.empty:
                return f"No ingredients found for product {pid}."
            return f"Ingredients for {pid}: {row.iloc[0]}"

        elif "highlights" in q:
            pid = self._extract_product_id(query)
            if not pid:
                return "Product ID not found in query."
            row = self.data.loc[self.data["product_id"] == pid, "highlights"]
            if row.empty:
                return f"No highlights found for product {pid}."
            return f"Highlights for {pid}: {row.iloc[0]}"

        elif "suitable for oily skin" in q:
            pid = self._extract_product_id(query)
            if not pid:
                return "Product ID not found in query."
            reviews = self.data.loc[
                self.data["product_id"] == pid, "processed_review"
            ]
            if reviews.empty:
                return f"No reviews found for product {pid}."
            for review in reviews:
                if "oily skin" in review:
                    return f"Yes, {pid} is suitable for oily skin."
            return f"No reviews mention oily skin suitability for {pid}."

        elif "suitable for sensitive skin" in q:
            pid = self._extract_product_id(query)
            if not pid:
                return "Product ID not found in query."
            reviews = self.data.loc[
                self.data["product_id"] == pid, "processed_review"
            ]
            if reviews.empty:
                return f"No reviews found for product {pid}."
            for review in reviews:
                if "sensitive skin" in review:
                    return f"Yes, {pid} is suitable for sensitive skin."
            return f"No reviews mention sensitive skin suitability for {pid}."

        elif "durability" in q:
            pid = self._extract_product_id(query)
            if not pid:
                return "Product ID not found in query."
            reviews = self.data.loc[
                self.data["product_id"] == pid, "processed_review"
            ]
            if reviews.empty:
                return f"No reviews found for product {pid}."
            return self._generate_answer(" ".join(reviews))

        elif "summarize complaints" in q:
            pid = self._extract_product_id(query)
            if not pid:
                return "Product ID not found in query."
            reviews = self.data.loc[
                self.data["product_id"] == pid, "processed_review"
            ]
            if reviews.empty:
                return f"No reviews found for product {pid}."
            prompt = "summarize the complaints: " + " ".join(reviews)
            return self._generate_answer(prompt)

        elif "overall sentiment" in q:
            pid = self._extract_product_id(query)
            if not pid:
                return "Product ID not found in query."
            sentiments = self.data.loc[
                self.data["product_id"] == pid, "sentiment"
            ]
            if sentiments.empty:
                return f"No sentiment data for product {pid}."
            pos = (sentiments == "POSITIVE").sum()
            neg = (sentiments == "NEGATIVE").sum()
            neu = (sentiments == "NEUTRAL").sum()
            total = pos + neg + neu
            if total == 0:
                return f"No reviews found for product {pid}."
            return (
                f"Overall sentiment for {pid}:\n"
                f"  Positive: {pos} ({pos / total:.1%})\n"
                f"  Negative: {neg} ({neg / total:.1%})\n"
                f"  Neutral:  {neu} ({neu / total:.1%})"
            )

        elif "overall experience" in q:
            pid = self._extract_product_id(query)
            if not pid:
                return "Product ID not found in query."
            reviews = self.data.loc[
                self.data["product_id"] == pid, "processed_review"
            ]
            if reviews.empty:
                return f"No reviews found for product {pid}."
            return self._generate_answer(" ".join(reviews))

        elif "compare the reviews" in q:
            pids = self._extract_two_product_ids(query)
            if not pids:
                return "Two product IDs not found in query."
            r1 = self.data.loc[
                self.data["product_id"] == pids[0], "processed_review"
            ]
            r2 = self.data.loc[
                self.data["product_id"] == pids[1], "processed_review"
            ]
            if r1.empty or r2.empty:
                return "Reviews not found for one or both products."
            return (
                f"Reviews for {pids[0]}:\n{' '.join(r1.tolist())}\n\n"
                f"Reviews for {pids[1]}:\n{' '.join(r2.tolist())}"
            )

        elif "positive reviews" in q:
            pid = self._extract_product_id(query)
            if not pid:
                return "Product ID not found in query."
            count = self.data[
                (self.data["product_id"] == pid)
                & (self.data["sentiment"] == "POSITIVE")
            ].shape[0]
            return f"Positive reviews for {pid}: {count}"

        elif "negative reviews" in q:
            pid = self._extract_product_id(query)
            if not pid:
                return "Product ID not found in query."
            count = self.data[
                (self.data["product_id"] == pid)
                & (self.data["sentiment"] == "NEGATIVE")
            ].shape[0]
            return f"Negative reviews for {pid}: {count}"

        elif "average sentiment score" in q:
            pid = self._extract_product_id(query)
            if not pid:
                return "Product ID not found in query."
            scores = self.data.loc[
                self.data["product_id"] == pid, "sentiment_score"
            ]
            if scores.empty:
                return f"No sentiment data for product {pid}."
            return (
                f"Average sentiment score for {pid}: {scores.mean():.2f}"
            )

        return (
            "Query not recognized. Try asking about: ingredients, highlights, "
            "suitable for (oily/sensitive) skin, positive/negative reviews, "
            "overall sentiment, overall experience, durability, complaints, "
            "compare reviews, or average sentiment score."
        )
