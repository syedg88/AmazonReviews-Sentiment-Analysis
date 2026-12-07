
import re


# ==========================================
# SENTIMENT PHRASE DETECTOR
# Experimental Version 1
# ==========================================

PHRASE_RULES = [

    # POSITIVE EXPRESSIONS
    (
        r"\bcould(?:n't| not) be happier\b",
        "Positive",
        "High satisfaction"
    ),
    (
        r"\bcould(?:n't| not) have been simpler\b",
        "Positive",
        "Very easy to use"
    ),
    (
        r"\bcan(?:'t| not) beat (?:the )?price\b",
        "Positive",
        "Excellent value"
    ),
    (
        r"\bnot even (?:a )?(?:single )?scratch\b",
        "Positive",
        "No physical damage"
    ),
    (
        r"\bnot distracting\b",
        "Positive",
        "Not disturbing"
    ),
    (
        r"\bwithout (?:any )?(?:ill effect|damage)\b",
        "Positive",
        "No harmful effect"
    ),
    (
        r"\bnot bad\b",
        "Positive",
        "Mildly positive expression"
    ),

    # NEGATIVE EXPRESSIONS
    (
        r"\bnot good\b",
        "Negative",
        "Poor quality"
    ),
    (
        r"\bnot worth\b",
        "Negative",
        "Poor value"
    ),
    (
        r"\bnever recommend\b",
        "Negative",
        "Strong dissatisfaction"
    ),
    (
        r"\bnever got it\b",
        "Negative",
        "Product not received"
    ),
    (
        r"\bhighly unacceptable\b",
        "Negative",
        "Unacceptable experience"
    ),
    (
        r"\bdefeats the purpose\b",
        "Negative",
        "Product fails its intended purpose"
    )
]


def detect_sentiment_phrase(review):

    review = review.lower()

    for pattern, sentiment, explanation in PHRASE_RULES:

        if re.search(pattern, review):

            return {
                "detected": True,
                "sentiment": sentiment,
                "explanation": explanation,
                "matched_pattern": pattern
            }

    return {
        "detected": False,
        "sentiment": None,
        "explanation": "No predefined expression detected",
        "matched_pattern": None
    }


# ==========================================
# TEST CASES
# ==========================================

test_reviews = [

    "I couldn't be happier with my new phone.",
    "Setup couldn't have been simpler.",
    "You can't beat the price on these.",
    "Not even a single scratch after a year.",
    "The background noise is not distracting.",
    "The phone survived without any damage.",
    "This product is not bad.",
    "This product is not good.",
    "It is not worth the money.",
    "I would never recommend this product.",
    "Never got it.",
    "The battery life is highly unacceptable.",
    "It defeats the purpose of a Bluetooth headset.",
    "The battery is excellent.",
    "The headset lost signal."
]


# ==========================================
# RUN TESTS
# ==========================================

print("\n===== SENTIMENT PHRASE DETECTOR =====")

for number, review in enumerate(test_reviews, start=1):

    result = detect_sentiment_phrase(review)

    print(f"\nTEST {number:02d}")
    print("Review:", review)
    print("Detected:", result["detected"])
    print("Sentiment:", result["sentiment"])
    print("Explanation:", result["explanation"])


print("\n===== EXPERIMENT COMPLETED =====")
