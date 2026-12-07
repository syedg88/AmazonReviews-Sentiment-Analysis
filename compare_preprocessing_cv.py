
import re
import nltk
import numpy as np

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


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
            raise ValueError(f"Invalid label: {line_number}")

        reviews.append(review)
        labels.append(int(label))


labels = np.array(labels)

print("\n===== DATASET INFORMATION =====")
print("Total reviews:", len(reviews))
print("Positive reviews:", np.sum(labels == 1))
print("Negative reviews:", np.sum(labels == 0))


# ==========================================
# 3. PREPROCESSING CONFIGURATION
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


# ==========================================
# 4. PIPELINE A: ORIGINAL PREPROCESSING
# ==========================================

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
# 5. PIPELINE B: NEGATION-AND-CONTRAST-AWARE
# ==========================================

def process_negation_only(review):

    review = review.lower()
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
# 6. PIPELINE C: FULL V2 PREPROCESSING
# ==========================================

def process_full_v2(review):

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
        if token not in negation_stopwords
    ]

    lemmatizer = WordNetLemmatizer()

    tokens = [
        lemmatizer.lemmatize(token, pos="n")
        for token in tokens
    ]

    return " ".join(tokens)


# ==========================================
# 7. PREPROCESS REVIEWS
# ==========================================

print("\n===== PREPROCESSING REVIEWS =====")

pipelines = {
    "A: Original": [process_original(r) for r in reviews],
    "B: Negation-aware": [process_negation_only(r) for r in reviews],
    "C: Full V2": [process_full_v2(r) for r in reviews]
}

print("All three preprocessing pipelines completed.")


# ==========================================
# 8. CREATE STRATIFIED 5-FOLD SPLITS
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

fold_splits = list(cv.split(reviews, labels))

print("\n===== CROSS-VALIDATION CONFIGURATION =====")
print("Number of folds:", cv.get_n_splits())
print("Training samples per fold:", len(fold_splits[0][0]))
print("Validation samples per fold:", len(fold_splits[0][1]))


# ==========================================
# 9. EVALUATION FUNCTION
# ==========================================

def evaluate_pipeline(name, processed_reviews):

    fold_accuracies = []
    fold_f1_scores = []

    print(f"\n===== {name} =====")

    for fold_number, (train_idx, test_idx) in enumerate(
        fold_splits,
        start=1
    ):

        X_train = [processed_reviews[i] for i in train_idx]
        X_test = [processed_reviews[i] for i in test_idx]

        y_train = labels[train_idx]
        y_test = labels[test_idx]

        # Fit vectorizer only on training data.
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

        fold_accuracies.append(accuracy)
        fold_f1_scores.append(macro_f1)

        print(
            f"Fold {fold_number}: "
            f"Accuracy = {accuracy:.4f}, "
            f"Macro F1 = {macro_f1:.4f}"
        )

    mean_accuracy = np.mean(fold_accuracies)
    std_accuracy = np.std(fold_accuracies, ddof=1)

    mean_f1 = np.mean(fold_f1_scores)
    std_f1 = np.std(fold_f1_scores, ddof=1)

    print("\nCross-validation summary:")
    print(f"Mean Accuracy: {mean_accuracy:.4f}")
    print(f"Accuracy Std Dev: {std_accuracy:.4f}")
    print(f"Mean Macro F1: {mean_f1:.4f}")
    print(f"Macro F1 Std Dev: {std_f1:.4f}")

    return {
        "name": name,
        "mean_accuracy": mean_accuracy,
        "std_accuracy": std_accuracy,
        "mean_f1": mean_f1,
        "std_f1": std_f1
    }


# ==========================================
# 10. RUN ALL THREE PIPELINES
# ==========================================

results = []

for name, processed_reviews in pipelines.items():

    result = evaluate_pipeline(
        name,
        processed_reviews
    )

    results.append(result)


# ==========================================
# 11. FINAL COMPARISON
# ==========================================

print("\n===== FINAL 5-FOLD COMPARISON =====")

print(
    f"{'Pipeline':<25}"
    f"{'Mean Accuracy':>16}"
    f"{'Std Dev':>12}"
    f"{'Mean Macro F1':>16}"
)

for result in results:

    print(
        f"{result['name']:<25}"
        f"{result['mean_accuracy']:>16.4f}"
        f"{result['std_accuracy']:>12.4f}"
        f"{result['mean_f1']:>16.4f}"
    )


best_result = max(
    results,
    key=lambda item: item["mean_accuracy"]
)

print("\n===== CURRENT CROSS-VALIDATION LEADER =====")
print("Pipeline:", best_result["name"])
print(f"Mean Accuracy: {best_result['mean_accuracy']:.4f}")
print(f"Mean Macro F1: {best_result['mean_f1']:.4f}")

print("\n===== CROSS-VALIDATION COMPLETED =====")
