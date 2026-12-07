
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
# 3. ORIGINAL PREPROCESSING
# ==========================================

original_stopwords = set(stopwords.words("english"))
original_lemmatizer = WordNetLemmatizer()


def process_review_original(review):

    review_lower = review.lower()

    review_cleaned = re.sub(
        r"[^a-z\s]",
        "",
        review_lower
    )

    tokens = word_tokenize(review_cleaned)

    tokens = [
        token for token in tokens
        if token not in original_stopwords
    ]

    tokens = [
        original_lemmatizer.lemmatize(token, pos="n")
        for token in tokens
    ]

    return " ".join(tokens)


# ==========================================
# 4. NEGATION-AWARE PREPROCESSING
# ==========================================

all_stopwords = set(stopwords.words("english"))

preserved_words = {
    "no", "nor", "not", "never",
    "neither", "nobody", "nothing",
    "nowhere", "cannot",
    "but", "however", "although",
    "though", "yet", "without"
}

negation_stopwords = all_stopwords - preserved_words

negation_lemmatizer = WordNetLemmatizer()


def process_review_negation_aware(review):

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

    tokens = [
        negation_lemmatizer.lemmatize(token, pos="n")
        for token in tokens
    ]

    return " ".join(tokens)


# ==========================================
# 5. PREPROCESS BOTH DATASETS
# ==========================================

print("\n===== PREPROCESSING =====")

original_reviews = [
    process_review_original(review)
    for review in reviews
]

negation_reviews = [
    process_review_negation_aware(review)
    for review in reviews
]

print("Original preprocessing completed.")
print("Negation-aware preprocessing completed.")


# ==========================================
# 6. IDENTICAL TRAIN-TEST SPLIT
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

X_train_original = [original_reviews[i] for i in train_indices]
X_test_original = [original_reviews[i] for i in test_indices]

X_train_negation = [negation_reviews[i] for i in train_indices]
X_test_negation = [negation_reviews[i] for i in test_indices]

print("\n===== DATA SPLIT =====")
print("Training samples:", len(train_indices))
print("Testing samples:", len(test_indices))


# ==========================================
# 7. TRAIN AND EVALUATE ORIGINAL PIPELINE
# ==========================================

print("\n===== EXPERIMENT A: ORIGINAL PREPROCESSING =====")

vectorizer_original = TfidfVectorizer(
    ngram_range=(1, 1)
)

X_train_original_tfidf = vectorizer_original.fit_transform(
    X_train_original
)

X_test_original_tfidf = vectorizer_original.transform(
    X_test_original
)

model_original = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model_original.fit(X_train_original_tfidf, y_train)

predictions_original = model_original.predict(
    X_test_original_tfidf
)

accuracy_original = accuracy_score(
    y_test,
    predictions_original
)

f1_original = f1_score(
    y_test,
    predictions_original,
    average="macro"
)

print("Original Accuracy:", accuracy_original)
print("Original Macro F1:", f1_original)

print("\nOriginal Classification Report:")
print(
    classification_report(
        y_test,
        predictions_original,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)

print("Original Confusion Matrix:")
print(confusion_matrix(y_test, predictions_original))


# ==========================================
# 8. TRAIN AND EVALUATE NEGATION-AWARE PIPELINE
# ==========================================

print("\n===== EXPERIMENT B: NEGATION-AWARE PREPROCESSING =====")

vectorizer_negation = TfidfVectorizer(
    ngram_range=(1, 1)
)

X_train_negation_tfidf = vectorizer_negation.fit_transform(
    X_train_negation
)

X_test_negation_tfidf = vectorizer_negation.transform(
    X_test_negation
)

model_negation = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model_negation.fit(X_train_negation_tfidf, y_train)

predictions_negation = model_negation.predict(
    X_test_negation_tfidf
)

accuracy_negation = accuracy_score(
    y_test,
    predictions_negation
)

f1_negation = f1_score(
    y_test,
    predictions_negation,
    average="macro"
)

print("Negation-aware Accuracy:", accuracy_negation)
print("Negation-aware Macro F1:", f1_negation)

print("\nNegation-aware Classification Report:")
print(
    classification_report(
        y_test,
        predictions_negation,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)

print("Negation-aware Confusion Matrix:")
print(confusion_matrix(y_test, predictions_negation))


# ==========================================
# 9. FINAL COMPARISON
# ==========================================

print("\n===== FINAL COMPARISON =====")

print(f"Original Accuracy:       {accuracy_original:.4f}")
print(f"Negation-aware Accuracy: {accuracy_negation:.4f}")

print(f"Original Macro F1:       {f1_original:.4f}")
print(f"Negation-aware Macro F1: {f1_negation:.4f}")

print(
    "Accuracy Difference:    "
    f"{accuracy_negation - accuracy_original:+.4f}"
)

different_predictions = sum(
    a != b
    for a, b in zip(predictions_original, predictions_negation)
)

print(
    "Different predictions:",
    different_predictions,
    "out of",
    len(y_test)
)

print("\n===== COMPARISON COMPLETED =====")
