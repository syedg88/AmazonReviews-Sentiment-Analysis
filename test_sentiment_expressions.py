
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


# ==========================================
# 1. DOWNLOAD NLTK RESOURCES
# ==========================================

for resource in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(resource, quiet=True)


# ==========================================
# 2. PREPROCESSING CONFIGURATION
# ==========================================

all_stopwords = set(stopwords.words("english"))

preserved_words = {
    "no", "nor", "not", "never",
    "neither", "nobody", "nothing",
    "nowhere", "cannot",
    "but", "however", "although",
    "though", "yet", "without"
}

stop_words = all_stopwords - preserved_words

lemmatizer = WordNetLemmatizer()


# ==========================================
# 3. CURRENT FULL V2 PREPROCESSING
# ==========================================

def process_review(review):

    review = review.lower()

    review = re.sub(r"won't", "will not", review)
    review = re.sub(r"can't", "can not", review)
    review = re.sub(r"n't", " not", review)
    review = re.sub(r"'re", " are", review)
    review = re.sub(r"'ve", " have", review)
    review = re.sub(r"'ll", " will", review)
    review = re.sub(r"'m", " am", review)
    review = re.sub(r"'d", " would", review)

    review = re.sub(r"[^a-z\s]", " ", review)

    tokens = word_tokenize(review)

    tokens = [
        token for token in tokens
        if token not in stop_words
    ]

    tokens = [
        lemmatizer.lemmatize(token, pos="n")
        for token in tokens
    ]

    return " ".join(tokens)


# ==========================================
# 4. SENTIMENT EXPRESSION TEST CASES
# ==========================================

test_cases = [

    # --------------------------------------
    # CATEGORY A: POSITIVE MEANING WITH NEGATION
    # --------------------------------------

    {
        "category": "Positive meaning with negation",
        "review": "I couldn't be happier with this product.",
        "expected": "Positive"
    },
    {
        "category": "Positive meaning with negation",
        "review": "You can't beat the price on these.",
        "expected": "Positive"
    },
    {
        "category": "Positive meaning with negation",
        "review": "Not even a single scratch after a year.",
        "expected": "Positive"
    },
    {
        "category": "Positive meaning with negation",
        "review": "The background noise is not distracting at all.",
        "expected": "Positive"
    },
    {
        "category": "Positive meaning with negation",
        "review": "The phone survived without any damage.",
        "expected": "Positive"
    },

    # --------------------------------------
    # CATEGORY B: NEGATIVE MEANING WITH NEGATION
    # --------------------------------------

    {
        "category": "Negative meaning with negation",
        "review": "This product is not good.",
        "expected": "Negative"
    },
    {
        "category": "Negative meaning with negation",
        "review": "It is not worth the money.",
        "expected": "Negative"
    },
    {
        "category": "Negative meaning with negation",
        "review": "I would never recommend this product.",
        "expected": "Negative"
    },
    {
        "category": "Negative meaning with negation",
        "review": "The battery does not last long.",
        "expected": "Negative"
    },
    {
        "category": "Negative meaning with negation",
        "review": "I am not satisfied with the purchase.",
        "expected": "Negative"
    },

    # --------------------------------------
    # CATEGORY C: POSITIVE EXPRESSIONS
    # --------------------------------------

    {
        "category": "Positive expression",
        "review": "The delivery was on time.",
        "expected": "Positive"
    },
    {
        "category": "Positive expression",
        "review": "The battery life is excellent.",
        "expected": "Positive"
    },
    {
        "category": "Positive expression",
        "review": "It works like a charm.",
        "expected": "Positive"
    },
    {
        "category": "Positive expression",
        "review": "This is an excellent value for money.",
        "expected": "Positive"
    },
    {
        "category": "Positive expression",
        "review": "I am extremely pleased with this purchase.",
        "expected": "Positive"
    },

    # --------------------------------------
    # CATEGORY D: NEGATIVE EXPRESSIONS
    # --------------------------------------

    {
        "category": "Negative expression",
        "review": "It defeats the purpose of a Bluetooth headset.",
        "expected": "Negative"
    },
    {
        "category": "Negative expression",
        "review": "The battery life is highly unacceptable.",
        "expected": "Negative"
    },
    {
        "category": "Negative expression",
        "review": "The product stopped working after two days.",
        "expected": "Negative"
    },
    {
        "category": "Negative expression",
        "review": "I had to purchase a different case.",
        "expected": "Negative"
    },
    {
        "category": "Negative expression",
        "review": "The headset constantly loses signal.",
        "expected": "Negative"
    },

    # --------------------------------------
    # CATEGORY E: MIXED SENTIMENT
    # --------------------------------------

    {
        "category": "Mixed sentiment",
        "review": "The design is beautiful, but the quality is poor.",
        "expected": "Negative"
    },
    {
        "category": "Mixed sentiment",
        "review": "The price is reasonable, but the battery is terrible.",
        "expected": "Negative"
    },
    {
        "category": "Mixed sentiment",
        "review": "The camera is excellent and the battery lasts long.",
        "expected": "Positive"
    },
    {
        "category": "Mixed sentiment",
        "review": "Although it is inexpensive, the quality is disappointing.",
        "expected": "Negative"
    },
    {
        "category": "Mixed sentiment",
        "review": "The product is comfortable, reliable and easy to use.",
        "expected": "Positive"
    }
]


# ==========================================
# 5. RUN PREPROCESSING TEST SUITE
# ==========================================

print("\n===== SENTIMENT EXPRESSION TEST SUITE =====")

print("Total test cases:", len(test_cases))

processed_results = []

for number, case in enumerate(test_cases, start=1):

    processed = process_review(case["review"])

    processed_results.append({
        "number": number,
        "category": case["category"],
        "review": case["review"],
        "processed": processed,
        "expected": case["expected"]
    })

    print(f"\n----- TEST CASE {number:02d} -----")
    print("Category:", case["category"])
    print("Original:", case["review"])
    print("Processed:", processed)
    print("Expected sentiment:", case["expected"])


# ==========================================
# 6. CHECK IMPORTANT WORD PRESERVATION
# ==========================================

print("\n===== NEGATION PRESERVATION CHECK =====")

negation_test_phrases = [
    "not good",
    "never recommend",
    "no damage",
    "without ill effect",
    "not distracting"
]

for phrase in negation_test_phrases:

    processed = process_review(phrase)

    preserved = any(
        word in processed.split()
        for word in [
            "not", "never", "no", "without"
        ]
    )

    print(
        f"{phrase:<25} "
        f"Processed: {processed:<30} "
        f"Preserved: {preserved}"
    )


# ==========================================
# 7. SUMMARY
# ==========================================

print("\n===== TEST SUITE SUMMARY =====")

print("Total cases:", len(processed_results))

categories = {}

for result in processed_results:

    category = result["category"]

    categories[category] = categories.get(category, 0) + 1

for category, count in categories.items():

    print(f"{category}: {count}")

print("\n===== PREPROCESSING TEST SUITE COMPLETED =====")
