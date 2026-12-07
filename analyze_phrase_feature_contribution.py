
import re
import nltk
import numpy as np

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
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
# 3. PHRASE FEATURES
# ==========================================

PHRASE_FEATURES = [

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
# 5. COMMON TEXT PROCESSING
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
# 7. V3 PREPROCESSING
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
                    f"Invalid row: {line_number}"
                )

            review, label = parts

            if label not in {"0", "1"}:
                raise ValueError(
                    f"Invalid label: {line_number}"
                )

            reviews.append(review)
            labels.append(int(label))

    return reviews, np.array(labels)


reviews, labels = load_dataset(
    "amazon_cells_labelled.txt"
)

if len(reviews) != 1000:
    raise ValueError("Expected 1000 reviews.")


# ==========================================
# 9. IDENTIFY PHRASE-MATCHED REVIEWS
# ==========================================

matched_mask = np.array([

    any(
        re.search(pattern, review.lower())
        for pattern, feature in PHRASE_FEATURES
    )

    for review in reviews

])

unmatched_mask = ~matched_mask

print("\n===== DATASET GROUPS =====")

print("Total reviews:", len(reviews))
print("Phrase-matched reviews:", matched_mask.sum())
print("Unmatched reviews:", unmatched_mask.sum())


# ==========================================
# 10. PREPROCESS DATA
# ==========================================

print("\nPreprocessing dataset...")

reviews_v2 = [
    process_review_v2(review)
    for review in reviews
]

reviews_v3 = [
    process_review_v3(review)
    for review in reviews
]


# ==========================================
# 11. CREATE MODEL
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


model_v2 = create_pipeline()
model_v3 = create_pipeline()


# ==========================================
# 12. CROSS-VALIDATION SETUP
# ==========================================

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=5,
    random_state=42
)


# Each review is validated once per repeat.
v2_correct = np.zeros(len(reviews), dtype=int)
v3_correct = np.zeros(len(reviews), dtype=int)

# Prediction-level transition counts.
v3_fixed = 0
v3_broke = 0
both_correct = 0
both_wrong = 0

fold_number = 0


# ==========================================
# 13. RUN PAIRED MODEL EVALUATION
# ==========================================

print("\n===== RUNNING PAIRED EVALUATION =====")

for train_index, test_index in cv.split(reviews, labels):

    fold_number += 1

    current_v2 = clone(model_v2)
    current_v3 = clone(model_v3)

    X_train_v2 = [reviews_v2[i] for i in train_index]
    X_test_v2 = [reviews_v2[i] for i in test_index]

    X_train_v3 = [reviews_v3[i] for i in train_index]
    X_test_v3 = [reviews_v3[i] for i in test_index]

    y_train = labels[train_index]
    y_test = labels[test_index]

    current_v2.fit(X_train_v2, y_train)
    current_v3.fit(X_train_v3, y_train)

    predictions_v2 = current_v2.predict(X_test_v2)
    predictions_v3 = current_v3.predict(X_test_v3)

    correct_v2 = predictions_v2 == y_test
    correct_v3 = predictions_v3 == y_test

    v2_correct[test_index] += correct_v2.astype(int)
    v3_correct[test_index] += correct_v3.astype(int)

    v3_fixed += np.sum(~correct_v2 & correct_v3)
    v3_broke += np.sum(correct_v2 & ~correct_v3)

    both_correct += np.sum(correct_v2 & correct_v3)
    both_wrong += np.sum(~correct_v2 & ~correct_v3)

    if fold_number % 5 == 0:
        print(f"Completed {fold_number}/25 evaluations")


# ==========================================
# 14. SUBGROUP ACCURACY
# ==========================================

print("\n===== SUBGROUP ACCURACY =====")


def report_group(name, mask):

    total_predictions = int(mask.sum() * 5)

    v2_accuracy = (
        v2_correct[mask].sum() / total_predictions
    )

    v3_accuracy = (
        v3_correct[mask].sum() / total_predictions
    )

    print(f"\n{name}")

    print("Reviews:", mask.sum())
    print("Validation predictions:", total_predictions)

    print(f"V2 accuracy: {v2_accuracy:.4f}")
    print(f"V3 accuracy: {v3_accuracy:.4f}")

    print(
        f"Difference: {v3_accuracy - v2_accuracy:+.4f}"
    )


report_group(
    "PHRASE-MATCHED REVIEWS",
    matched_mask
)

report_group(
    "UNMATCHED REVIEWS",
    unmatched_mask
)


# ==========================================
# 15. PREDICTION TRANSITIONS
# ==========================================

print("\n===== PREDICTION TRANSITIONS =====")

print("V3 corrected V2 errors:", v3_fixed)
print("V3 introduced new errors:", v3_broke)
print("Both models correct:", both_correct)
print("Both models wrong:", both_wrong)

print(
    "Net prediction improvement:",
    v3_fixed - v3_broke
)


# ==========================================
# 16. PER-REVIEW PHRASE GROUP SUMMARY
# ==========================================

print("\n===== PER-REVIEW SUMMARY =====")

matched_v2_accuracy = (
    v2_correct[matched_mask].sum()
    / (matched_mask.sum() * 5)
)

matched_v3_accuracy = (
    v3_correct[matched_mask].sum()
    / (matched_mask.sum() * 5)
)

print(
    "V2 correct matched review predictions:",
    v2_correct[matched_mask].sum()
)

print(
    "V3 correct matched review predictions:",
    v3_correct[matched_mask].sum()
)

print(
    "V2 matched review accuracy:",
    round(matched_v2_accuracy, 4)
)

print(
    "V3 matched review accuracy:",
    round(matched_v3_accuracy, 4)
)


print("\n===== ANALYSIS COMPLETED =====")
