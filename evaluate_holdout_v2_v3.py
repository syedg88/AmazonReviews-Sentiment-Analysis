import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# =====================================================
# 1. DOWNLOAD REQUIRED NLTK RESOURCES
# =====================================================

print("\n===== CHECKING NLTK RESOURCES =====")

for resource in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(resource, quiet=True)

print("NLTK resources ready.")


# =====================================================
# 2. PREPROCESSING CONFIGURATION
# =====================================================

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


# =====================================================
# 3. PHRASE FEATURE DEFINITIONS
# =====================================================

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


# =====================================================
# 4. COMMON TEXT PROCESSING
# =====================================================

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


# =====================================================
# 5. V2 PREPROCESSING
# =====================================================

def process_review_v2(review):

    return clean_and_tokenize(review.lower())


# =====================================================
# 6. V3 PREPROCESSING
# =====================================================

def process_review_v3(review):

    review = review.lower()

    for pattern, feature in PHRASE_FEATURES:

        review = re.sub(
            pattern,
            f" {feature} ",
            review
        )

    return clean_and_tokenize(review)


# =====================================================
# 7. V3-R PREPROCESSING
# =====================================================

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


# =====================================================
# 8. LOAD DATASET
# =====================================================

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
                    f"Invalid label at line: {line_number}"
                )

            reviews.append(review)
            labels.append(int(label))

    return reviews, labels


# =====================================================
# 9. CREATE MODEL PIPELINE
# =====================================================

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


# =====================================================
# 10. LOAD AND PREPROCESS DATA
# =====================================================

print("\n===== LOADING DATASET =====")

reviews, labels = load_dataset(
    "amazon_cells_labelled.txt"
)

print("Total reviews:", len(reviews))
print("Negative reviews:", labels.count(0))
print("Positive reviews:", labels.count(1))


print("\n===== APPLYING PREPROCESSING =====")

processed = {

    "V2": [
        process_review_v2(review)
        for review in reviews
    ],

    "V3": [
        process_review_v3(review)
        for review in reviews
    ],

    "V3-R": [
        process_review_v3r(review)
        for review in reviews
    ]

}

print("All three preprocessing versions completed.")


# =====================================================
# 11. STRATIFIED DATA SPLIT
# =====================================================

print("\n===== CREATING DATA SPLITS =====")

indices = list(range(len(reviews)))

development_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

train_indices, validation_indices = train_test_split(
    development_indices,
    test_size=0.125,
    random_state=42,
    stratify=[labels[i] for i in development_indices]
)

print("Training samples:", len(train_indices))
print("Validation samples:", len(validation_indices))
print("Final test samples:", len(test_indices))


# =====================================================
# 12. VALIDATION COMPARISON
# =====================================================

print("\n===== VALIDATION RESULTS =====")

validation_results = {}

for version, texts in processed.items():

    X_train = [texts[i] for i in train_indices]
    y_train = [labels[i] for i in train_indices]

    X_validation = [
        texts[i] for i in validation_indices
    ]

    y_validation = [
        labels[i] for i in validation_indices
    ]

    model = create_pipeline()

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro"
    )

    validation_results[version] = {
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }

    print(f"\n{version}")
    print("-------------------------")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")


# =====================================================
# 13. SELECT BEST PREPROCESSING VERSION
# =====================================================

best_version = max(
    validation_results,
    key=lambda version: (
        validation_results[version]["macro_f1"],
        validation_results[version]["accuracy"]
    )
)

print("\n===== SELECTED VERSION =====")
print("Selected:", best_version)
print(
    "Validation Macro F1:",
    round(validation_results[best_version]["macro_f1"], 4)
)


# =====================================================
# 14. FINAL TRAINING
# =====================================================

print("\n===== FINAL MODEL TRAINING =====")

final_train_indices = train_indices + validation_indices

X_final_train = [
    processed[best_version][i]
    for i in final_train_indices
]

y_final_train = [
    labels[i]
    for i in final_train_indices
]

X_final_test = [
    processed[best_version][i]
    for i in test_indices
]

y_final_test = [
    labels[i]
    for i in test_indices
]

final_model = create_pipeline()

final_model.fit(
    X_final_train,
    y_final_train
)

print("Final model training completed.")


# =====================================================
# 15. FINAL TEST EVALUATION
# =====================================================

print("\n===== FINAL TEST RESULTS =====")

final_predictions = final_model.predict(X_final_test)

final_accuracy = accuracy_score(
    y_final_test,
    final_predictions
)

final_macro_f1 = f1_score(
    y_final_test,
    final_predictions,
    average="macro"
)

print("Selected version:", best_version)
print(f"Accuracy: {final_accuracy:.4f}")
print(f"Macro F1: {final_macro_f1:.4f}")

print("\n===== CONFUSION MATRIX =====")

print(
    confusion_matrix(
        y_final_test,
        final_predictions
    )
)

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_final_test,
        final_predictions,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)


# =====================================================
# 16. COMPLETION
# =====================================================

print("\n===== EVALUATION COMPLETED =====")

print("No existing production model was modified.")
print("No model or vectorizer artifact was saved.")
print("Final test set was evaluated only once.")
