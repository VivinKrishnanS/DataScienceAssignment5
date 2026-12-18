
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import nltk

from nltk.corpus import movie_reviews
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="MovieMind | Sentiment AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1020 0%, #151b35 55%, #20183d 100%);
    color: #f4f5ff;
}
header[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stSidebar"] {
    background: #10162b;
    border-right: 1px solid #30395c;
}
[data-testid="stSidebar"] * {
    color: #eef0ff;
}
.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}
.hero {
    padding: 35px;
    border-radius: 22px;
    background: linear-gradient(120deg, #4934a4, #8b45bb, #d05c9c);
    margin-bottom: 25px;
    box-shadow: 0 12px 35px rgba(0,0,0,0.25);
}
.hero h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 8px;
}
.hero p {
    color: #f4eaff;
    font-size: 17px;
}
.small-label {
    color: #c9b8ff;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: 12px;
    font-weight: 700;
}
div[data-testid="stMetric"] {
    background: #1c2542;
    border: 1px solid #394568;
    padding: 18px;
    border-radius: 16px;
}
div[data-testid="stMetricLabel"] {
    color: #c7ccef;
}
div[data-testid="stMetricValue"] {
    color: #ffffff;
}
div[data-testid="stTabs"] button {
    color: #dedcff;
    font-weight: 600;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #d7a5ff;
}
.stButton button {
    background: linear-gradient(90deg, #7652d6, #bd5cae);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 700;
}
.stButton button:hover {
    border: 1px solid #e2baff;
    color: white;
}
div[data-testid="stTextArea"] textarea {
    background: #18213b;
    color: white;
    border: 1px solid #59658d;
    border-radius: 12px;
}
div[data-testid="stDataFrame"] {
    border: 1px solid #394568;
    border-radius: 12px;
}
.info-card {
    background: #1c2542;
    border: 1px solid #394568;
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 12px;
}
.info-card h3 {
    color: #d6aaff;
}
.info-card p {
    color: #d8def5;
}
.footer {
    text-align: center;
    color: #9da8ce;
    padding: 25px 0 5px 0;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.markdown("# 🎬 MovieMind")
st.sidebar.caption("AI-powered movie review analysis")
st.sidebar.markdown("---")

st.sidebar.markdown("### 📌 Project Details")
st.sidebar.info(
    "A machine learning application that "
    "classifies movie reviews as Positive or Negative."
)

st.sidebar.markdown("### 🧠 Technology")
st.sidebar.markdown("""
- Python
- Natural Language Processing
- TF-IDF Vectorization
- Naive Bayes Classifier
- Streamlit
""")

st.sidebar.markdown("---")
st.sidebar.caption("Assignment 5 | Data Science Project")

# ---------------- MODEL TRAINING ----------------
@st.cache_resource
def train_model():
    nltk.download("movie_reviews", quiet=True)

    records = []

    for file_id in movie_reviews.fileids():
        label = movie_reviews.categories(file_id)[0]
        review = movie_reviews.raw(file_id)
        records.append((review, label))

    data = pd.DataFrame(records, columns=["Review", "Sentiment"])
    data["Target"] = data["Sentiment"].map({
        "neg": 0,
        "pos": 1
    })

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        data["Review"],
        data["Target"],
        test_size=0.20,
        random_state=42,
        stratify=data["Target"]
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        stop_words="english"
    )

    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    model = ComplementNB()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        target_names=["Negative", "Positive"],
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(y_test, predictions)

    return (
        data, vectorizer, model, accuracy,
        report, matrix, predictions, y_test
    )

# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <div class="small-label">ARTIFICIAL INTELLIGENCE • NLP PROJECT</div>
    <h1>🎬 Movie Review Sentiment Analysis</h1>
    <p>Discover the emotion behind every movie review using
    Natural Language Processing and Naive Bayes.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
try:
    with st.spinner("🧠 Preparing the AI model..."):
        (
            data, vectorizer, model, accuracy,
            report, matrix, predictions, y_test
        ) = train_model()

    st.success("AI model is ready! You can start analysing reviews.")

    # ---------------- TOP METRICS ----------------
    st.markdown("### 📊 Project Overview")

    total = len(data)
    positive = int((data["Sentiment"] == "pos").sum())
    negative = int((data["Sentiment"] == "neg").sum())

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Reviews", f"{total:,}")
    c2.metric("😊 Positive", f"{positive:,}")
    c3.metric("☹️ Negative", f"{negative:,}")
    c4.metric("🎯 Model Accuracy", f"{accuracy * 100:.2f}%")

    # ---------------- MAIN TABS ----------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "✨ Predict Sentiment",
        "📈 Model Performance",
        "📊 Data Insights",
        "📁 Dataset"
    ])

    # ========== TAB 1: PREDICTION ==========
    with tab1:
        st.markdown("### ✨ Analyse a Movie Review")
        st.write(
            "Enter a review below. The AI model will identify "
            "whether the review expresses positive or negative sentiment."
        )

        examples = [
            "Write your own review...",
            "This movie was absolutely fantastic. The acting and story were brilliant!",
            "The movie was boring, disappointing and a complete waste of time.",
            "Amazing performances and a wonderful story. I really enjoyed it!"
        ]

        selected = st.selectbox(
            "Try an example review",
            examples
        )

        default_text = "" if selected == examples[0] else selected

        review = st.text_area(
            "Your movie review",
            value=default_text,
            height=150,
            placeholder="Type your movie review here..."
        )

        if st.button("🔍 Analyse My Review", use_container_width=True):
            if review.strip():
                review_vector = vectorizer.transform([review])
                prediction = int(model.predict(review_vector)[0])
                probabilities = model.predict_proba(review_vector)[0]

                confidence = float(max(probabilities)) * 100

                st.markdown("---")

                if prediction == 1:
                    st.success("😊 POSITIVE SENTIMENT")
                    st.markdown(
                        "### This review expresses a positive opinion!"
                    )
                else:
                    st.error("☹️ NEGATIVE SENTIMENT")
                    st.markdown(
                        "### This review expresses a negative opinion."
                    )

                st.metric("Prediction Confidence", f"{confidence:.2f}%")
                st.progress(confidence / 100)

                left, right = st.columns(2)
                left.metric(
                    "Negative Probability",
                    f"{probabilities[0] * 100:.2f}%"
                )
                right.metric(
                    "Positive Probability",
                    f"{probabilities[1] * 100:.2f}%"
                )
            else:
                st.warning("Please enter a movie review first.")

    # ========== TAB 2: MODEL PERFORMANCE ==========
    with tab2:
        st.markdown("### 📈 Machine Learning Performance")

        a, b = st.columns(2)

        a.metric("Accuracy", f"{accuracy * 100:.2f}%")
        b.metric("Test Reviews", f"{len(y_test):,}")

        st.markdown("#### Confusion Matrix")

        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#1c2542")
        ax.set_facecolor("#1c2542")

        ax.imshow(matrix, cmap="Purples")

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(matrix[i, j]),
                    ha="center", va="center",
                    color="white", fontsize=16,
                    fontweight="bold"
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Negative", "Positive"], color="white")
        ax.set_yticklabels(["Negative", "Positive"], color="white")
        ax.set_xlabel("Predicted Sentiment", color="white")
        ax.set_ylabel("Actual Sentiment", color="white")
        ax.set_title("Confusion Matrix", color="white", fontsize=15)

        st.pyplot(fig)

        st.markdown("#### Classification Report")
        st.dataframe(
            pd.DataFrame(report).transpose().round(3),
            use_container_width=True
        )

    # ========== TAB 3: DATA INSIGHTS ==========
    with tab3:
        st.markdown("### 📊 Explore Sentiment Distribution")

        left, right = st.columns(2)

        with left:
            st.markdown("#### Sentiment Breakdown")

            fig, ax = plt.subplots(figsize=(5, 4))
            fig.patch.set_facecolor("#1c2542")
            ax.set_facecolor("#1c2542")

            ax.pie(
                [negative, positive],
                labels=["Negative", "Positive"],
                autopct="%1.1f%%",
                startangle=90,
                textprops={"color": "white", "fontsize": 11}
            )
            ax.set_title("Review Sentiment", color="white")
            st.pyplot(fig)

        with right:
            st.markdown("#### Number of Reviews")

            fig, ax = plt.subplots(figsize=(5, 4))
            fig.patch.set_facecolor("#1c2542")
            ax.set_facecolor("#1c2542")

            bars = ax.bar(
                ["Negative", "Positive"],
                [negative, positive]
            )

            ax.set_ylabel("Number of Reviews", color="white")
            ax.set_title("Sentiment Count", color="white")
            ax.tick_params(colors="white")

            for bar in bars:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    str(int(bar.get_height())),
                    ha="center", va="bottom", color="white"
                )

            st.pyplot(fig)

        st.markdown("#### What does this project do?")
        st.markdown("""
        <div class="info-card">
            <h3>Natural Language Processing</h3>
            <p>Converts written movie reviews into numerical
            features using TF-IDF.</p>
            <h3>Naive Bayes Classification</h3>
            <p>Uses a Complement Naive Bayes model to classify
            reviews into positive and negative categories.</p>
            <h3>Prediction</h3>
            <p>Uses the trained model to analyse new movie reviews.</p>
        </div>
        """, unsafe_allow_html=True)

    # ========== TAB 4: DATASET ==========
    with tab4:
        st.markdown("### 📁 Movie Review Dataset")

        st.write("Explore the reviews used for training and testing.")

        display_data = data[["Review", "Sentiment"]].copy()
        display_data["Sentiment"] = display_data["Sentiment"].map({
            "pos": "Positive",
            "neg": "Negative"
        })

        st.dataframe(
            display_data,
            use_container_width=True,
            height=400
        )

        csv = display_data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Dataset CSV",
            data=csv,
            file_name="movie_reviews_dataset.csv",
            mime="text/csv"
        )

except Exception as e:
    st.error(f"Unable to load the model: {e}")
    st.info(
        "Please check your app dependencies and internet connection."
    )

# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    🎬 MovieMind | Movie Review Sentiment Analysis
    <br>
    Built with Python, NLP, Naive Bayes and Streamlit
    <br>
    Data Science Assignment 5
</div>
""", unsafe_allow_html=True)
