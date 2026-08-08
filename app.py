import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords


# ==========================================
# PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰"
)


# ==========================================
# NLTK
# ==========================================

nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = joblib.load("news_model.pkl")

tfidf = joblib.load("tfidf_vectorizer.pkl")


# ==========================================
# TEXT CLEANING
# ==========================================

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    # Remove HTML
    text = re.sub(
        r"<.*?>",
        "",
        text
    )

    # Keep only letters and spaces
    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # Remove stopwords
    words = text.split()

    words = [
        word
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# ==========================================
# WEBSITE TITLE
# ==========================================

st.title("📰 Fake News Detector")

st.subheader(
    "AI-Powered Fake / Real News Classification"
)

st.write(
    "Paste a news article below and our "
    "machine learning model will classify it "
    "as Fake or Real."
)


# ==========================================
# NEWS INPUT
# ==========================================

news = st.text_area(
    "📝 Enter News Article",
    height=250,
    placeholder="Paste your news article here..."
)


# ==========================================
# BUTTON
# ==========================================

if st.button("🔍 Check News"):

    if news.strip() == "":
        
        st.warning(
            "Please enter a news article."
        )

    else:

        # Clean the article
        cleaned_news = clean_text(news)

        # Convert to TF-IDF
        news_tfidf = tfidf.transform(
            [cleaned_news]
        )

        # Prediction
        prediction = model.predict(
            news_tfidf
        )[0]

        # Probability
        probabilities = model.predict_proba(
            news_tfidf
        )[0]

        # Confidence
        confidence = max(probabilities) * 100


        # ==================================
        # DISPLAY RESULT
        # ==================================

        st.divider()

        st.subheader("📊 Result")

        if prediction == "REAL":

            st.success("✅ REAL NEWS")

        else:

            st.error("❌ FAKE NEWS")


        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )


        st.info(
            "This prediction is based on patterns "
            "learned from the training dataset."
        )