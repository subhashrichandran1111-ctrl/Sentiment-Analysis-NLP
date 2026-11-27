
import streamlit as st
import joblib
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Model path
MODEL_PATH = BASE_DIR / "models" / "sentiment_pipeline.pkl"

# Load trained model
model = joblib.load(MODEL_PATH)

# Streamlit page configuration
st.set_page_config(
    page_title="Movie Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

# Application title
st.title("🎬 Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review below to predict whether "
    "the sentiment is positive or negative."
)

# User input
review = st.text_area(
    "Enter your movie review:",
    placeholder="Example: This movie was wonderful...",
    height=150
)

# Prediction button
if st.button("Predict Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a movie review.")

    else:
        prediction = model.predict([review])[0]

        probabilities = model.predict_proba([review])[0]

        if prediction == 1:
            st.success("Positive Review 😊")
        else:
            st.error("Negative Review 😞")

        st.write("Prediction Confidence:")

        confidence = max(probabilities) * 100

        st.progress(float(max(probabilities)))

        st.write(f"{confidence:.2f}%")
