"""TF-IDF + Cosine Similarity FAQ matching engine."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp_pipeline import preprocess_text, preprocess_tokens

DEFAULT_FAQ_PATH = Path(__file__).parent / "data" / "faqs.json"


@dataclass(frozen=True)
class FAQItem:
    id: str
    category: str
    question: str
    keywords: str
    answer: str


@dataclass(frozen=True)
class ChatResponse:
    query: str
    tokens: List[str]
    matched: bool
    answer: str
    matched_question: Optional[str]
    category: Optional[str]
    confidence: float
    suggestions: List[str]


class FAQChatbotEngine:
    """Matches user queries to the closest FAQ using NLTK + TF-IDF cosine similarity."""

    def __init__(
        self,
        faq_path: Path | str = DEFAULT_FAQ_PATH,
        threshold: float = 0.14,
    ) -> None:
        self.faq_path = Path(faq_path)
        self.threshold = threshold
        self.faqs = self._load_faqs(self.faq_path)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        corpus = [
            preprocess_text(f"{faq.question} {faq.keywords}")
            for faq in self.faqs
        ]
        self.faq_matrix = self.vectorizer.fit_transform(corpus)

    @staticmethod
    def _load_faqs(path: Path) -> List[FAQItem]:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return [FAQItem(**item) for item in raw]

    def get_sample_questions(self, limit: int = 6) -> List[str]:
        """Return representative FAQ questions for quick-ask UI chips."""
        return [faq.question for faq in self.faqs[:limit]]

    def reply(self, user_query: str, top_k: int = 3) -> ChatResponse:
        """Find the best matching FAQ answer for user_query."""
        cleaned_query = (user_query or "").strip()
        if not cleaned_query:
            raise ValueError("Please enter a question.")

        tokens = preprocess_tokens(cleaned_query)
        normalized_query = " ".join(tokens)

        if not normalized_query:
            return ChatResponse(
                query=cleaned_query,
                tokens=tokens,
                matched=False,
                answer=(
                    "I couldn't extract meaningful keywords from that message. "
                    "Try asking about CodeAlpha tasks, certificates, GitHub naming, or support."
                ),
                matched_question=None,
                category=None,
                confidence=0.0,
                suggestions=self.get_sample_questions(top_k),
            )

        query_vec = self.vectorizer.transform([normalized_query])
        scores = cosine_similarity(query_vec, self.faq_matrix).flatten()
        ranked_indices = scores.argsort()[::-1]

        best_idx = int(ranked_indices[0])
        best_score = float(scores[best_idx])
        best_faq = self.faqs[best_idx]

        suggestions = [
            self.faqs[int(idx)].question
            for idx in ranked_indices[1 : top_k + 1]
            if float(scores[int(idx)]) > 0.05
        ]
        if not suggestions:
            suggestions = self.get_sample_questions(top_k)

        if best_score < self.threshold:
            return ChatResponse(
                query=cleaned_query,
                tokens=tokens,
                matched=False,
                answer=(
                    "I'm not completely sure about that. Here are some related FAQ topics "
                    "I can help with — or reach CodeAlpha at services@codealpha.tech."
                ),
                matched_question=None,
                category=None,
                confidence=round(best_score, 4),
                suggestions=suggestions,
            )

        return ChatResponse(
            query=cleaned_query,
            tokens=tokens,
            matched=True,
            answer=best_faq.answer,
            matched_question=best_faq.question,
            category=best_faq.category,
            confidence=round(best_score, 4),
            suggestions=suggestions,
        )
