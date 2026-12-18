
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import nltk

from nltk.corpus import movie_reviews
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Movie Review Sentiment Analysis")
st.subheader("Sentiment Classification using Naive Bayes")
st.write(
    "Enter a movie review to predict whether its sentiment "
    "is Positive or Negative."
)

st.sidebar.title("Project Information")
st.sidebar.info(
    "This application uses TF-IDF and Complement Naive Bayes "
    "to classify movie reviews."
)

@st.cache_resource
def train_model():
    nltk.download("movie_reviews", quiet=True)

    rows = []
    for file_id in movie_reviews.fileids():
        rows.append((
            movie_reviews.categories(file_id)[0],
            movie_reviews.raw(file_id)
        ))

    data = pd.DataFrame(rows, columns=["label", "review"])
    data["label_num"] = data["label"].map({"neg": 0, "pos": 1})

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        data["review"],
        data["label_num"],
        test_size=0.2,
        random_state=42,
        stratify=data["label_num"]
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9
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
        output_dict=True
    )
    matrix = confusion_matrix(y_test, predictions)

    return (
        data, vectorizer, model, accuracy,
        report, matrix, len(X_train_text),
        len(X_test_text)
    )

try:
    with st.spinner("Loading movie reviews and training the model..."):
        (
            data, vectorizer, model, accuracy,
            report, matrix, train_count, test_count
        ) = train_model()

    st.success("Model trained successfully!")

    st.header("📊 Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Reviews", len(data))
    col2.metric("Positive Reviews", len(data[data["label"] == "pos"]))
    col3.metric("Negative Reviews", len(data[data["label"] == "neg"]))

    st.subheader("Sentiment Distribution")

    fig, ax = plt.subplots()
    ax.pie(
        [len(data[data["label"] == "neg"]),
         len(data[data["label"] == "pos"])],
        labels=["Negative", "Positive"],
        autopct="%1.0f%%"
    )
    ax.set_title("Negative vs Positive Reviews")
    st.pyplot(fig)

    st.header("🤖 Model Evaluation")

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("Training Reviews", train_count)
    col3.metric("Testing Reviews", test_count)

    st.subheader("Classification Report")
    st.dataframe(pd.DataFrame(report).transpose())

    st.subheader("Confusion Matrix")
    st.write(
        pd.DataFrame(
            matrix,
            index=["Actual Negative", "Actual Positive"],
            columns=["Predicted Negative", "Predicted Positive"]
        )
    )

    st.header("🎥 Try Your Own Movie Review")

    review = st.text_area(
        "Enter your movie review:",
        placeholder="Example: This movie was wonderful, the acting was brilliant..."
    )

    if st.button("Predict Sentiment"):
        if review.strip():
            review_numbers = vectorizer.transform([review])
            prediction = model.predict(review_numbers)[0]

            if prediction == 1:
                st.success("😊 Positive Movie Review!")
            else:
                st.error("☹️ Negative Movie Review!")
        else:
            st.warning("Please enter a movie review first.")

    st.header("📝 Sample Predictions")

    samples = [
        "A boring and predictable film, I wasted my time",
        "An amazing and fun movie, I loved every minute of it",
        "The plot was terrible and the acting was awful"
    ]

    for sample in samples:
        pred = model.predict(vectorizer.transform([sample]))[0]
        sentiment = "Positive" if pred == 1 else "Negative"
        st.write(f"**{sentiment}:** {sample}")

except Exception as e:
    st.error(f"Something went wrong: {e}")
    st.info("Please check your internet connection and try again.")
