
import re
import nltk
import numpy as np

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


# ==========================================
# 1. NLTK RESOURCES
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
# 3. PHRASE FEATURE DEFINITIONS
# ==========================================

PHRASE_FEATURES = [

    # Positive expressions
    (
        r"\bcould(?:n't| not) be happier\b",
        "positiveidiomcouldntbehappier"
    ),
    (
        r"\bcould(?:n't| not) have been simpler\b",
        "positiveidiomextremelysimple"
    ),
    (
        r"\bcan(?:'t| not) beat (?:the )?price\b",
        "positiveidiomgreatvalue"
    ),
    (
        r"\bnot even (?:a )?(?:single )?scratch\b",
        "positiveidiomnoscratch"
    ),
    (
        r"\bnot distracting\b",
        "positiveidiomnotdistracting"
    ),
    (
        r"\bwithout (?:any )?ill effect\b",
        "positiveidiomnoilleffect"
    ),
    (
        r"\bwithout (?:any )?damage\b",
        "positiveidiomnodamage"
    ),
    (
        r"\bnot bad\b",
        "positiveidiommildlypositive"
    ),

    # Negative expressions
    (
        r"\bnot good\b",
        "negativeidiomnotgood"
    ),
    (
        r"\bnot worth\b",
        "negativeidiomnotworth"
    ),
    (
        r"\bnever recommend\b",
        "negativeidiomneverrecommend"
    ),
    (
        r"\bnever got it\b",
        "negativeidiomnotreceived"
    ),
    (
        r"\bhighly unacceptable\b",
        "negativeidiomunacceptable"
    ),
    (
        r"\bdefeats the purpose\b",
        "negativeidiomdefeatspurpose"
    )
]


# ==========================================
# 4. CONTRACTION EXPANSION
# ==========================================

def expand_contractions(review):

    review = re.sub(r"won't", "will not", review)
    review = re.sub(r"can't", "can not", review)
    review = re.sub(r"n't", " not", review)
    review = re.sub(r"'re", " are", review)
    review = re.sub(r"'ve", " have", review)
    review = re.sub(r"'ll", " will", review)
    review = re.sub(r"'m", " am", review)
    review = re.sub(r"'d", " would", review)

    return review


# ==========================================
# 5. COMMON TOKEN PROCESSING
# ==========================================

def clean_and_tokenize(review):

    review = expand_contractions(review)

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
# 6. FULL V2 PREPROCESSING
# ==========================================

def process_review_v2(review):

    review = review.lower()

    return clean_and_tokenize(review)


# ==========================================
# 7. EXPERIMENTAL V3 PREPROCESSING
# ==========================================

def process_review_v3(review):

    review = review.lower()

    # Convert selected phrases into dedicated features
    for pattern, feature in PHRASE_FEATURES:

        review = re.sub(
            pattern,
            f" {feature} ",
            review
        )

    return clean_and_tokenize(review)


# ==========================================
# 8. LOAD DATASET
# ==========================================

def load_dataset(file_path):

    reviews = []
    labels = []

    with open(file_path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            parts = line.rsplit("\t", 1)

            if len(parts) != 2:
                raise ValueError(
                    f"Invalid dataset row: {line_number}"
                )

            review, label = parts

            if label not in {"0", "1"}:
                raise ValueError(
                    f"Invalid label at row {line_number}: {label}"
                )

            reviews.append(review)
            labels.append(int(label))

    return reviews, np.array(labels)


# ==========================================
# 9. LOAD AND VALIDATE DATA
# ==========================================

DATASET_PATH = "amazon_cells_labelled.txt"

reviews, labels = load_dataset(DATASET_PATH)

print("\n===== DATASET INFORMATION =====")

print("Total reviews:", len(reviews))
print("Positive reviews:", np.sum(labels == 1))
print("Negative reviews:", np.sum(labels == 0))

if len(reviews) != 1000:
    raise ValueError("Expected exactly 1000 reviews.")

if np.sum(labels == 1) != 500:
    raise ValueError("Expected 500 positive reviews.")

if np.sum(labels == 0) != 500:
    raise ValueError("Expected 500 negative reviews.")


# ==========================================
# 10. PREPROCESS BOTH VERSIONS
# ==========================================

print("\nPreprocessing reviews...")

reviews_v2 = [
    process_review_v2(review)
    for review in reviews
]

reviews_v3 = [
    process_review_v3(review)
    for review in reviews
]

print("V2 preprocessing completed.")
print("V3 preprocessing completed.")


# ==========================================
# 11. BUILD MODEL PIPELINE
# ==========================================

def create_pipeline():

    return Pipeline([

        (
            "tfidf",
            TfidfVectorizer()
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )

    ])


# ==========================================
# 12. REPEATED STRATIFIED CROSS-VALIDATION
# ==========================================

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=5,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "macro_f1": "f1_macro"
}


def evaluate_model(name, processed_reviews):

    pipeline = create_pipeline()

    results = cross_validate(
        pipeline,
        processed_reviews,
        labels,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    accuracy = results["test_accuracy"]
    macro_f1 = results["test_macro_f1"]

    print(f"\n===== {name} RESULTS =====")

    print("Evaluations:", len(accuracy))

    print(
        f"Mean Accuracy: {accuracy.mean():.4f}"
    )

    print(
        f"Accuracy Std: {accuracy.std():.4f}"
    )

    print(
        f"Mean Macro F1: {macro_f1.mean():.4f}"
    )

    print(
        f"Macro F1 Std: {macro_f1.std():.4f}"
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }


# ==========================================
# 13. RUN BOTH EXPERIMENTS
# ==========================================

print("\n===== STARTING MODEL COMPARISON =====")

results_v2 = evaluate_model(
    "BASELINE V2 - FULL PREPROCESSING",
    reviews_v2
)

results_v3 = evaluate_model(
    "EXPERIMENTAL V3 - PHRASE FEATURES",
    reviews_v3
)


# ==========================================
# 13A. PAIRED FOLD ANALYSIS
# ==========================================

print("\n===== PAIRED FOLD ANALYSIS =====")

accuracy_differences = (
    results_v3["accuracy"] - results_v2["accuracy"]
)

f1_differences = (
    results_v3["macro_f1"] - results_v2["macro_f1"]
)

print("\nACCURACY IMPROVEMENT")

print("V3 better folds:", np.sum(accuracy_differences > 0))
print("Equal folds:", np.sum(accuracy_differences == 0))
print("V2 better folds:", np.sum(accuracy_differences < 0))

print(
    "Mean paired difference:",
    round(accuracy_differences.mean(), 4)
)

print(
    "Median paired difference:",
    round(np.median(accuracy_differences), 4)
)

print(
    "Minimum difference:",
    round(accuracy_differences.min(), 4)
)

print(
    "Maximum difference:",
    round(accuracy_differences.max(), 4)
)


print("\nMACRO F1 IMPROVEMENT")

print("V3 better folds:", np.sum(f1_differences > 0))
print("Equal folds:", np.sum(f1_differences == 0))
print("V2 better folds:", np.sum(f1_differences < 0))

print(
    "Mean paired difference:",
    round(f1_differences.mean(), 4)
)


# ==========================================
# 13B. PHRASE FEATURE COVERAGE
# ==========================================

print("\n===== PHRASE FEATURE COVERAGE =====")

matched_reviews = set()

for pattern, feature in PHRASE_FEATURES:

    matching_indices = [
        i for i, review in enumerate(reviews)
        if re.search(pattern, review.lower())
    ]

    matched_reviews.update(matching_indices)

    print(
        f"{feature:<40} "
        f"Matches: {len(matching_indices)}"
    )

print("\nTotal dataset reviews:", len(reviews))

print(
    "Unique reviews with at least one phrase feature:",
    len(matched_reviews)
)

print(
    "Coverage percentage:",
    round(len(matched_reviews) / len(reviews) * 100, 2),
    "%"
)

print(
    "Reviews without phrase features:",
    len(reviews) - len(matched_reviews)
)

# ==========================================
# 14. FINAL COMPARISON
# ==========================================

print("\n===== FINAL COMPARISON =====")

print(
    f"V2 Accuracy: "
    f"{results_v2['accuracy'].mean():.4f}"
)

print(
    f"V3 Accuracy: "
    f"{results_v3['accuracy'].mean():.4f}"
)

accuracy_difference = (
    results_v3["accuracy"].mean()
    - results_v2["accuracy"].mean()
)

print(
    f"Accuracy Difference: {accuracy_difference:+.4f}"
)

print(
    f"V2 Macro F1: "
    f"{results_v2['macro_f1'].mean():.4f}"
)

print(
    f"V3 Macro F1: "
    f"{results_v3['macro_f1'].mean():.4f}"
)

f1_difference = (
    results_v3["macro_f1"].mean()
    - results_v2["macro_f1"].mean()
)

print(
    f"Macro F1 Difference: {f1_difference:+.4f}"
)

print("\n===== EXPERIMENT COMPLETED =====")
