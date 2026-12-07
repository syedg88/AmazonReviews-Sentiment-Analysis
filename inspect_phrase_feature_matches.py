
import re


# ==========================================
# 1. PHRASE FEATURE DEFINITIONS
# ==========================================

PHRASE_FEATURES = [

    (r"\bcould(?:n't| not) be happier\b",
     "positiveidiomcouldntbehappier", "Positive"),

    (r"\bcould(?:n't| not) have been simpler\b",
     "positiveidiomextremelysimple", "Positive"),

    (r"\bcan(?:'t| not) beat (?:the )?price\b",
     "positiveidiomgreatvalue", "Positive"),

    (r"\bnot even (?:a )?(?:single )?scratch\b",
     "positiveidiomnoscratch", "Positive"),

    (r"\bnot distracting\b",
     "positiveidiomnotdistracting", "Positive"),

    (r"\bwithout (?:any )?ill effect\b",
     "positiveidiomnoilleffect", "Positive"),

    (r"\bwithout (?:any )?damage\b",
     "positiveidiomnodamage", "Positive"),

    (r"\bnot bad\b",
     "positiveidiommildlypositive", "Positive"),

    (r"\bnot good\b",
     "negativeidiomnotgood", "Negative"),

    (r"\bnot worth\b",
     "negativeidiomnotworth", "Negative"),

    (r"\bnever recommend\b",
     "negativeidiomneverrecommend", "Negative"),

    (r"\bnever got it\b",
     "negativeidiomnotreceived", "Negative"),

    (r"\bhighly unacceptable\b",
     "negativeidiomunacceptable", "Negative"),

    (r"\bdefeats the purpose\b",
     "negativeidiomdefeatspurpose", "Negative")
]


# ==========================================
# 2. LOAD DATASET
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

    return reviews, labels


reviews, labels = load_dataset(
    "amazon_cells_labelled.txt"
)


# ==========================================
# 3. FIND MATCHED REVIEWS
# ==========================================

print("\n===== PHRASE FEATURE REVIEW AUDIT =====")

matched_reviews = set()

correct_alignment = 0
incorrect_alignment = 0

for pattern, feature, intended_sentiment in PHRASE_FEATURES:

    for index, review in enumerate(reviews):

        if re.search(pattern, review.lower()):

            matched_reviews.add(index)

            actual_sentiment = (
                "Positive" if labels[index] == 1
                else "Negative"
            )

            aligned = (
                intended_sentiment == actual_sentiment
            )

            if aligned:
                correct_alignment += 1
            else:
                incorrect_alignment += 1

            print("\n-----------------------------------")

            print("Dataset row:", index + 1)
            print("Review:", review)
            print("Detected feature:", feature)
            print("Intended sentiment:", intended_sentiment)
            print("Actual dataset sentiment:", actual_sentiment)
            print("Label alignment:", aligned)


# ==========================================
# 4. SUMMARY
# ==========================================

print("\n===== AUDIT SUMMARY =====")

print("Unique matched reviews:", len(matched_reviews))
print("Aligned feature matches:", correct_alignment)
print("Misaligned feature matches:", incorrect_alignment)

print(
    "Dataset size:",
    len(reviews)
)

print("\n===== AUDIT COMPLETED =====")
