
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
    (r"\bcould(?:n't| not) be happier\b",
     "positiveidiomcouldntbehappier"),

    (r"\bcould(?:n't| not) have been simpler\b",
     "positiveidiomextremelysimple"),

    (r"\bcan(?:'t| not) beat (?:the )?price\b",
     "positiveidiomgreatvalue"),

    (r"\bnot even (?:a )?(?:single )?scratch\b",
     "positiveidiomnoscratch"),

    (r"\bnot distracting\b",
     "positiveidiomnotdistracting"),

    (r"\bwithout (?:any )?ill effect\b",
     "positiveidiomnoilleffect"),

    (r"\bwithout (?:any )?damage\b",
     "positiveidiomnodamage"),

    (r"\bnot bad\b",
     "positiveidiommildlypositive"),

    # Negative expressions
    (r"\bnot good\b",
     "negativeidiomnotgood"),

    (r"\bnot worth\b",
     "negativeidiomnotworth"),

    (r"\bnever recommend\b",
     "negativeidiomneverrecommend"),

    (r"\bnever got it\b",
     "negativeidiomnotreceived"),

    (r"\bhighly unacceptable\b",
     "negativeidiomunacceptable"),

    (r"\bdefeats the purpose\b",
     "negativeidiomdefeatspurpose")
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
# 5. COMMON TEXT CLEANING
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
# 6. V2 PREPROCESSING
# ==========================================

def process_review_v2(review):

    return clean_and_tokenize(review.lower())


# ==========================================
# 7. V3: REPLACE ORIGINAL PHRASES
# ==========================================

def process_review_v3(review):

    review = review.lower()

    for pattern, feature in PHRASE_FEATURES:

        review = re.sub(
            pattern,
            f" {feature} ",
            review
        )

    return clean_and_tokenize(review)


# ==========================================
# 8. V3-R: RETAIN ORIGINAL PHRASES
# ==========================================

def process_review_v3r(review):

    review = review.lower()

    features = []

    for pattern, feature in PHRASE_FEATURES:

        if re.search(pattern, review):

            features.append(feature)

    original_processed = clean_and_tokenize(review)

    if features:

        feature_text = " ".join(features)

        return f"{original_processed} {feature_text}"

    return original_processed


# ==========================================
# 9. LOAD DATASET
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
                    f"Invalid label at row {line_number}"
                )

            reviews.append(review)
            labels.append(int(label))

    return reviews, np.array(labels)


# ==========================================
# 10. LOAD AND VALIDATE DATASET
# ==========================================

reviews, labels = load_dataset(
    "amazon_cells_labelled.txt"
)

print("\n===== DATASET INFORMATION =====")

print("Total reviews:", len(reviews))
print("Positive reviews:", np.sum(labels == 1))
print("Negative reviews:", np.sum(labels == 0))

if len(reviews) != 1000:
    raise ValueError("Expected 1000 reviews.")

if np.sum(labels == 1) != 500:
    raise ValueError("Expected 500 positive reviews.")

if np.sum(labels == 0) != 500:
    raise ValueError("Expected 500 negative reviews.")


# ==========================================
# 11. PREPROCESS ALL THREE VERSIONS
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

reviews_v3r = [
    process_review_v3r(review)
    for review in reviews
]

print("V2 completed.")
print("V3 completed.")
print("V3-R completed.")


# ==========================================
# 12. INSPECT REPRESENTATION EXAMPLES
# ==========================================

print("\n===== PREPROCESSING EXAMPLES =====")

for phrase in [
    "I couldn't be happier with this product.",
    "This product is not good.",
    "You can't beat the price on these."
]:

    print("\nOriginal:", phrase)
    print("V2:", process_review_v2(phrase))
    print("V3:", process_review_v3(phrase))
    print("V3-R:", process_review_v3r(phrase))


# ==========================================
# 13. MODEL PIPELINE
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
# 14. REPEATED CROSS-VALIDATION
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

    return results


# ==========================================
# 15. RUN ALL THREE EXPERIMENTS
# ==========================================

print("\n===== STARTING THREE-WAY COMPARISON =====")

results_v2 = evaluate_model(
    "V2 - FULL PREPROCESSING",
    reviews_v2
)

results_v3 = evaluate_model(
    "V3 - REPLACE ORIGINAL PHRASES",
    reviews_v3
)

results_v3r = evaluate_model(
    "V3-R - RETAIN ORIGINAL PHRASES",
    reviews_v3r
)


# ==========================================
# 16. FINAL COMPARISON
# ==========================================

print("\n===== FINAL MODEL COMPARISON =====")

versions = {
    "V2": results_v2,
    "V3": results_v3,
    "V3-R": results_v3r
}

for name, result in versions.items():

    accuracy = result["test_accuracy"].mean()
    macro_f1 = result["test_macro_f1"].mean()

    print(
        f"{name:<6} "
        f"Accuracy: {accuracy:.4f} | "
        f"Macro F1: {macro_f1:.4f}"
    )


# ==========================================
# 17. IMPROVEMENT OVER V2
# ==========================================

print("\n===== IMPROVEMENT OVER V2 =====")

for name in ["V3", "V3-R"]:

    accuracy_difference = (
        versions[name]["test_accuracy"].mean()
        - results_v2["test_accuracy"].mean()
    )

    f1_difference = (
        versions[name]["test_macro_f1"].mean()
        - results_v2["test_macro_f1"].mean()
    )

    print(f"\n{name}")

    print(
        f"Accuracy difference: {accuracy_difference:+.4f}"
    )

    print(
        f"Macro F1 difference: {f1_difference:+.4f}"
    )


print("\n===== EXPERIMENT COMPLETED =====")
