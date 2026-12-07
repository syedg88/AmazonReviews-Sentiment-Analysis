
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
# 4. PREPROCESSING FUNCTIONS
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


def process_review_v2(review):

    return clean_and_tokenize(review.lower())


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
# 5. LOAD DATASET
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


# ==========================================
# 6. PREPROCESS DATA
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


# ==========================================
# 7. CREATE MODELS
# ==========================================

def create_pipeline():

    return Pipeline([

        ("tfidf", TfidfVectorizer()),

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
# 8. CROSS-VALIDATION
# ==========================================

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=5,
    random_state=42
)


# ==========================================
# 9. COLLECT UNIQUE REGRESSION CASES
# ==========================================

regression_cases = {}

fold_number = 0

print("\n===== ANALYSING V3 REGRESSION CASES =====")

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

    for position, original_index in enumerate(test_index):

        actual = y_test[position]
        prediction_v2 = predictions_v2[position]
        prediction_v3 = predictions_v3[position]

        # V2 correct, V3 incorrect
        if prediction_v2 == actual and prediction_v3 != actual:

            if original_index not in regression_cases:

                matched_features = [
                    feature
                    for pattern, feature in PHRASE_FEATURES
                    if re.search(
                        pattern,
                        reviews[original_index].lower()
                    )
                ]

                regression_cases[original_index] = {
                    "review": reviews[original_index],
                    "actual": actual,
                    "v2_prediction": prediction_v2,
                    "v3_prediction": prediction_v3,
                    "v2_processed": reviews_v2[original_index],
                    "v3_processed": reviews_v3[original_index],
                    "features": matched_features,
                    "folds": []
                }

            regression_cases[original_index]["folds"].append(
                fold_number
            )


# ==========================================
# 10. DISPLAY REGRESSION CASES
# ==========================================

print("\n===== UNIQUE V3 REGRESSION CASES =====")

print(
    "Unique reviews where V3 failed at least once:",
    len(regression_cases)
)

for number, (index, case) in enumerate(
    sorted(regression_cases.items()),
    start=1
):

    actual_label = (
        "Positive" if case["actual"] == 1
        else "Negative"
    )

    v2_label = (
        "Positive" if case["v2_prediction"] == 1
        else "Negative"
    )

    v3_label = (
        "Positive" if case["v3_prediction"] == 1
        else "Negative"
    )

    print(f"\n===== CASE {number} =====")

    print("Dataset row:", index + 1)
    print("Review:", case["review"])

    print("Actual sentiment:", actual_label)
    print("V2 prediction:", v2_label)
    print("V3 prediction:", v3_label)

    print("V2 processed:", case["v2_processed"])
    print("V3 processed:", case["v3_processed"])

    print("Matched features:", case["features"])

    print(
        "Affected validation folds:",
        case["folds"]
    )


# ==========================================
# 11. SUMMARY
# ==========================================

print("\n===== REGRESSION ANALYSIS SUMMARY =====")

print("Total cross-validation evaluations:", fold_number)
print("Unique regression reviews:", len(regression_cases))

feature_counts = {}

for case in regression_cases.values():

    for feature in case["features"]:

        feature_counts[feature] = (
            feature_counts.get(feature, 0) + 1
        )

print("\nFeature involvement:")

if feature_counts:

    for feature, count in feature_counts.items():

        print(f"{feature}: {count}")

else:

    print("No phrase features were present in the regression cases.")

print("\n===== ANALYSIS COMPLETED =====")
