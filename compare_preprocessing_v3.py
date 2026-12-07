
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# ==========================================
# 1. DOWNLOAD NLTK RESOURCES
# ==========================================

for resource in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(resource, quiet=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

reviews = []
labels = []

with open("amazon_cells_labelled.txt", "r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):

        line = line.strip()

        if not line:
            continue

        parts = line.rsplit("\t", 1)

        if len(parts) != 2:
            raise ValueError(f"Invalid row: {line_number}")

        review, label = parts

        if label not in {"0", "1"}:
            raise ValueError(f"Invalid label at row: {line_number}")

        reviews.append(review)
        labels.append(int(label))


print("\n===== DATASET INFORMATION =====")
print("Total reviews:", len(reviews))
print("Positive reviews:", labels.count(1))
print("Negative reviews:", labels.count(0))


# ==========================================
# 3. PREPROCESSING A: ORIGINAL
# ==========================================

all_stopwords = set(stopwords.words("english"))

def process_original(review):

    review = review.lower()
    review = re.sub(r"[^a-z\s]", "", review)

    tokens = word_tokenize(review)

    tokens = [
        token for token in tokens
        if token not in all_stopwords
    ]

    lemmatizer = WordNetLemmatizer()

    tokens = [
        lemmatizer.lemmatize(token, pos="n")
        for token in tokens
    ]

    return " ".join(tokens)


# ==========================================
# 4. PREPROCESSING B: NEGATION ONLY
# ==========================================

preserved_words = {
    "no", "nor", "not", "never",
    "neither", "nobody", "nothing",
    "nowhere", "cannot",
    "but", "however", "although",
    "though", "yet", "without"
}

negation_stopwords = all_stopwords - preserved_words


def process_negation_only(review):

    review = review.lower()

    # Keep the original punctuation handling unchanged.
    review = re.sub(r"[^a-z\s]", "", review)

    tokens = word_tokenize(review)

    tokens = [
        token for token in tokens
        if token not in negation_stopwords
    ]

    lemmatizer = WordNetLemmatizer()

    tokens = [
        lemmatizer.lemmatize(token, pos="n")
        for token in tokens
    ]

    return " ".join(tokens)


# ==========================================
# 5. PREPROCESSING C: FULL V2
# ==========================================

def process_full_v2(review):

    review = review.lower()

    # Expand common contractions.
    review = re.sub(r"won't", "will not", review)
    review = re.sub(r"can't", "can not", review)
    review = re.sub(r"n't", " not", review)
    review = re.sub(r"'re", " are", review)
    review = re.sub(r"'ve", " have", review)
    review = re.sub(r"'ll", " will", review)
    review = re.sub(r"'m", " am", review)
    review = re.sub(r"'d", " would", review)

    # Replace punctuation and numbers with spaces.
    review = re.sub(r"[^a-z\s]", " ", review)

    tokens = word_tokenize(review)

    tokens = [
        token for token in tokens
        if token not in negation_stopwords
    ]

    lemmatizer = WordNetLemmatizer()

    tokens = [
        lemmatizer.lemmatize(token, pos="n")
        for token in tokens
    ]

    return " ".join(tokens)


# ==========================================
# 6. PREPROCESS ALL REVIEWS
# ==========================================

print("\n===== PREPROCESSING =====")

processed_a = [process_original(r) for r in reviews]
processed_b = [process_negation_only(r) for r in reviews]
processed_c = [process_full_v2(r) for r in reviews]

print("Pipeline A completed.")
print("Pipeline B completed.")
print("Pipeline C completed.")


# ==========================================
# 7. CREATE IDENTICAL TRAIN/TEST SPLIT
# ==========================================

indices = list(range(len(reviews)))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

y_train = [labels[i] for i in train_indices]
y_test = [labels[i] for i in test_indices]


# ==========================================
# 8. COMMON TRAINING FUNCTION
# ==========================================

def evaluate_pipeline(name, processed_reviews):

    X_train = [processed_reviews[i] for i in train_indices]
    X_test = [processed_reviews[i] for i in test_indices]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 1)
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    print(f"\n===== {name} =====")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Negative", "Positive"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    return {
        "name": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "predictions": predictions
    }


# ==========================================
# 9. RUN THREE EXPERIMENTS
# ==========================================

print("\n===== TRAINING THREE PIPELINES =====")
print("Training samples:", len(train_indices))
print("Testing samples:", len(test_indices))

result_a = evaluate_pipeline(
    "A: ORIGINAL PREPROCESSING",
    processed_a
)

result_b = evaluate_pipeline(
    "B: NEGATION PRESERVATION ONLY",
    processed_b
)

result_c = evaluate_pipeline(
    "C: FULL V2 PREPROCESSING",
    processed_c
)


# ==========================================
# 10. FINAL COMPARISON
# ==========================================

results = [result_a, result_b, result_c]

print("\n===== FINAL PERFORMANCE COMPARISON =====")

print(
    f"{'Pipeline':<35}"
    f"{'Accuracy':>12}"
    f"{'Macro F1':>12}"
)

for result in results:
    print(
        f"{result['name']:<35}"
        f"{result['accuracy']:>12.4f}"
        f"{result['macro_f1']:>12.4f}"
    )

print("\n===== ACCURACY IMPROVEMENT =====")

print(
    "B vs A:",
    f"{result_b['accuracy'] - result_a['accuracy']:+.4f}"
)

print(
    "C vs B:",
    f"{result_c['accuracy'] - result_b['accuracy']:+.4f}"
)

print(
    "C vs A:",
    f"{result_c['accuracy'] - result_a['accuracy']:+.4f}"
)

print("\n===== DIFFERENT PREDICTIONS =====")

print(
    "A vs B:",
    sum(a != b for a, b in zip(
        result_a["predictions"],
        result_b["predictions"]
    ))
)

print(
    "B vs C:",
    sum(a != b for a, b in zip(
        result_b["predictions"],
        result_c["predictions"]
    ))
)

print("\n===== EXPERIMENT C COMPLETED =====")
