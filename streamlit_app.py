import os
import streamlit as st
import requests

st.set_page_config(
    page_title="Amazon Review Sentiment Analysis",
    page_icon="⭐",
    layout="centered"
)

st.title("Amazon Review Sentiment Analysis")

st.write(
    "Enter an Amazon product review "
    "to predict whether the sentiment is Positive or Negative."
)

review = st.text_area(
    "Enter your product review:",
    placeholder="Example: This product is excellent. I love it!",
    height=150
)

API_BASE_URL = os.getenv(
    "FLASK_API_URL",
    "http://127.0.0.1:5000"
).rstrip("/")

API_URL = f"{API_BASE_URL}/predict"

if st.button("Predict Sentiment", type="primary"):

    if not review.strip():
        st.warning("Please enter a review.")

    else:
        try:
            response = requests.post(
                API_URL,
                json={"review": review},
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()

                st.subheader("Prediction Result")

                st.write(
                    "Processed Review:",
                    result["processed_review"]
                )

                if result["sentiment"] == "Positive":
                    st.success("Positive Sentiment 😊")
                else:
                    st.error("Negative Sentiment 😞")

                st.write(
                    "Prediction:",
                    result["prediction"]
                )

            else:
                try:
                    error_message = response.json().get(
                        "error",
                        "Unknown error"
                    )
                except ValueError:
                    error_message = response.text or "Unknown error"

                st.error(f"API Error: {error_message}")

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to Flask API. "
                "Please check the Flask service."
            )

        except requests.exceptions.RequestException as error:
            st.error(f"Request failed: {error}")
