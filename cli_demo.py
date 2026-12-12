"""CLI demonstration for the FAQ Chatbot (CodeAlpha Task 2)."""

from __future__ import annotations

from chatbot_engine import FAQChatbotEngine


def main() -> None:
    engine = FAQChatbotEngine()
    sample_queries = [
        "How many projects must I finish to get my certificate?",
        "What should I name my GitHub repo?",
        "Which algorithm is used for object tracking in task 4?",
        "How do I contact support on WhatsApp or email?",
        "What is the weather on Mars today?",
    ]

    print("=" * 72)
    print("CodeAlpha Task 2: FAQ Chatbot (NLTK + TF-IDF Cosine Similarity) Demo")
    print("=" * 72)

    for query in sample_queries:
        res = engine.reply(query)
        print(f"\nUser: {res.query}")
        print(f"Preprocessed tokens: {res.tokens}")
        print(
            f"Matched: {res.matched} | Confidence: {res.confidence:.4f}"
            + (f" | Category: {res.category}" if res.category else "")
        )
        print(f"Bot: {res.answer}")


if __name__ == "__main__":
    main()
