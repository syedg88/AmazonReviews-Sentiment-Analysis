import nltk
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


# Download required NLTK resources
def download_nltk_resources():

    resources = [
        "wordnet",
        "vader_lexicon",
        "punkt",
        "punkt_tab",
        "stopwords"
    ]

    for resource in resources:
        nltk.download(resource, quiet=True)


def process_review(review):

    # Convert review into lowercase
    review_lower = review.lower()

    # Remove punctuation and numbers
    review_cleaned = re.sub(
        r"[^a-z\s]",
        "",
        review_lower
    )

    # Tokenization
    review_tokens = word_tokenize(review_cleaned)

    # Remove stopwords
    stop_words = set(stopwords.words("english"))

    review_tokens = [
        token for token in review_tokens
        if token not in stop_words
    ]

    # Lemmatization
    lemmatizer = WordNetLemmatizer()

    lemmatized_tokens = [
        lemmatizer.lemmatize(token, pos="n")
        for token in review_tokens
    ]

    # Return processed text
    return " ".join(lemmatized_tokens)


if __name__ == "__main__":

    download_nltk_resources()

    review = "The product was not good and broken!!!"

    print("Original Review:", review)

    print("Processed Review:", process_review(review))