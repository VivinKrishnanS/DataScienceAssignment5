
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

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="MovieMind | Sentiment AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# CUSTOM EMERALD DESIGN
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(
        135deg,
        #071D21 0%,
        #102D35 55%,
        #123F43 100%
    );
    color: #F0FFFF;
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #061A1D,
        #0C3033
    );
    border-right: 1px solid #20575A;
}

[data-testid="stSidebar"] * {
    color: #E7FFFF;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1300px;
}

.hero {
    padding: 38px;
    border-radius: 22px;
    background: linear-gradient(
        120deg,
        #087F73,
        #00A896,
        #39C6B5
    );
    margin-bottom: 28px;
    box-shadow: 0 12px 35px rgba(0,0,0,0.3);
    transition: 0.3s ease;
}

.hero:hover {
    transform: translateY(-3px);
    box-shadow: 0 15px 40px rgba(0,214,178,0.2);
}

.hero h1 {
    color: #FFFFFF;
    font-size: 40px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #E0FFFA;
    font-size: 17px;
}

.small-label {
    color: #B9FFF1;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: 12px;
    font-weight: 700;
}

div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #123B40,
        #16474B
    );
    border: 1px solid #26716E;
    padding: 20px;
    border-radius: 17px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.2);
    transition: all 0.3s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-5px);
    border-color: #00D6B2;
    box-shadow: 0 10px 25px rgba(0,214,178,0.15);
}

div[data-testid="stMetricLabel"] {
    color: #A7DAD4;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF;
    font-weight: 800;
}

div[data-testid="stTabs"] button {
    color: #B9DDD9;
    font-weight: 600;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #00E0BD;
}

.stButton button {
    background: linear-gradient(
        90deg,
        #008F83,
        #00C6A7
    );
    color: white;
    border: none;
    border-radius: 11px;
    padding: 11px 22px;
    font-weight: 700;
    transition: 0.3s ease;
}

.stButton button:hover {
    background: linear-gradient(
        90deg,
        #00A896,
        #36E0C0
    );
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 7px 20px rgba(0,214,178,0.25);
}

div[data-testid="stTextArea"] textarea {
    background: #102F35;
    color: white;
    border: 1px solid #347A78;
    border-radius: 12px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #26716E;
    border-radius: 12px;
}

.info-card {
    background: linear-gradient(
        145deg,
        #123B40,
        #16474B
    );
    border: 1px solid #26716E;
    border-radius: 17px;
    padding: 22px;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #36E0C0;
}

.info-card p {
    color: #D5F2EE;
}

.section-title {
    color: #36E0C0;
    font-size: 22px;
    font-weight: 700;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: #8CBAB4;
    padding: 25px 0 5px 0;
    font-size: 13px;
}

.stProgress > div > div > div {
    background: linear-gradient(
        90deg,
        #00A896,
        #55D6F5
    );
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.markdown("# 🎬 MovieMind")
st.sidebar.caption("AI-POWERED MOVIE REVIEW ANALYSIS")

st.sidebar.markdown("---")

st.sidebar.markdown("### 📌 Project Details")

st.sidebar.info(
    "A machine learning application that "
    "classifies movie reviews as Positive or Negative."
)

st.sidebar.markdown("### 🧠 Technologies")

st.sidebar.markdown("""
- Python
- Natural Language Processing
- TF-IDF Vectorization
- Complement Naive Bayes
- NLTK
- Streamlit
""")

st.sidebar.markdown("---")

st.sidebar.markdown("### 🎨 Theme")
st.sidebar.caption("Emerald • Teal • Cyan")

st.sidebar.markdown("---")
st.sidebar.caption("Data Science Assignment 5")


# ==================================================
# CHART DESIGN FUNCTION
# ==================================================

def style_plot(fig, ax):

    fig.patch.set_facecolor("#123B40")
    ax.set_facecolor("#123B40")

    ax.tick_params(colors="#D5F2EE")

    ax.xaxis.label.set_color("#D5F2EE")
    ax.yaxis.label.set_color("#D5F2EE")

    ax.title.set_color("#36E0C0")

    for spine in ax.spines.values():
        spine.set_color("#347A78")

    ax.grid(
        axis="y",
        alpha=0.15,
        color="#A7DAD4"
    )

    return fig


# ==================================================
# MODEL TRAINING
# ==================================================

@st.cache_resource(show_spinner=False)
def train_model():

    # Download NLTK dataset if necessary
    downloaded = nltk.download(
        "movie_reviews",
        quiet=True
    )

    if not downloaded:
        raise RuntimeError(
            "Could not download the NLTK Movie Reviews dataset. "
            "Check the internet connection."
        )

    records = []

    for file_id in movie_reviews.fileids():

        label = movie_reviews.categories(file_id)[0]

        review = movie_reviews.raw(file_id)

        records.append((review, label))

    data = pd.DataFrame(
        records,
        columns=["Review", "Sentiment"]
    )

    data["Target"] = data["Sentiment"].map({
        "neg": 0,
        "pos": 1
    })

    # Split dataset

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        data["Review"],
        data["Target"],
        test_size=0.20,
        random_state=42,
        stratify=data["Target"]
    )

    # TF-IDF Vectorization

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        stop_words="english"
    )

    X_train = vectorizer.fit_transform(
        X_train_text
    )

    X_test = vectorizer.transform(
        X_test_text
    )

    # Train Naive Bayes Model

    model = ComplementNB()

    model.fit(
        X_train,
        y_train
    )

    # Predictions

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    # Classification Report

    report = classification_report(
        y_test,
        predictions,
        target_names=["Negative", "Positive"],
        output_dict=True,
        zero_division=0
    )

    # Confusion Matrix

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    return (
        data,
        vectorizer,
        model,
        accuracy,
        report,
        matrix,
        predictions,
        y_test
    )


# ==================================================
# HERO HEADER
# ==================================================

st.markdown("""
<div class="hero">

    <div class="small-label">
        ARTIFICIAL INTELLIGENCE • NLP PROJECT
    </div>

    <h1>🎬 Movie Review Sentiment Analysis</h1>

    <p>
        Discover the emotion behind every movie review
        using Natural Language Processing and
        Naive Bayes Machine Learning.
    </p>

</div>
""", unsafe_allow_html=True)


# ==================================================
# LOAD AND PREPARE MODEL
# ==================================================

try:

    with st.spinner("🧠 Preparing your AI model..."):

        (
            data,
            vectorizer,
            model,
            accuracy,
            report,
            matrix,
            predictions,
            y_test
        ) = train_model()

    st.success(
        "AI model is ready! Start analysing movie reviews."
    )

    # ==================================================
    # PROJECT OVERVIEW
    # ==================================================

    st.markdown(
        '<div class="section-title">📊 Project Overview</div>',
        unsafe_allow_html=True
    )

    total = len(data)

    positive = int(
        (data["Sentiment"] == "pos").sum()
    )

    negative = int(
        (data["Sentiment"] == "neg").sum()
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "📁 Total Reviews",
        f"{total:,}"
    )

    c2.metric(
        "😊 Positive Reviews",
        f"{positive:,}"
    )

    c3.metric(
        "☹️ Negative Reviews",
        f"{negative:,}"
    )

    c4.metric(
        "🎯 Model Accuracy",
        f"{accuracy * 100:.2f}%"
    )


    # ==================================================
    # MAIN TABS
    # ==================================================

    tab1, tab2, tab3, tab4 = st.tabs([
        "✨ Predict Sentiment",
        "📈 Model Performance",
        "📊 Data Insights",
        "📁 Dataset"
    ])


    # ==================================================
    # TAB 1: SENTIMENT PREDICTION
    # ==================================================

    with tab1:

        st.markdown(
            '<div class="section-title">✨ Analyse a Movie Review</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Enter a movie review below. Our AI model "
            "will determine whether the review expresses "
            "positive or negative sentiment."
        )

        st.markdown("#### 💡 Try an Example Review")

        examples = [
            "Write your own review...",
            "This movie was absolutely fantastic. "
            "The acting and story were brilliant!",
            "The movie was boring, disappointing "
            "and a complete waste of time.",
            "Amazing performances and a wonderful story. "
            "I really enjoyed it!"
        ]

        selected = st.selectbox(
            "Choose a sample review",
            examples
        )

        default_text = (
            "" if selected == examples[0]
            else selected
        )

        review = st.text_area(
            "🎬 Your Movie Review",
            value=default_text,
            height=160,
            placeholder="Write your movie review here..."
        )

        st.caption(
            "Enter your own opinion or select an example above."
        )

        if st.button(
            "🔍 Analyse My Review",
            use_container_width=True
        ):

            if review.strip():

                with st.spinner("Analysing your review..."):

                    review_vector = vectorizer.transform(
                        [review]
                    )

                    prediction = int(
                        model.predict(review_vector)[0]
                    )

                    probabilities = model.predict_proba(
                        review_vector
                    )[0]

                    negative_probability = (
                        probabilities[0] * 100
                    )

                    positive_probability = (
                        probabilities[1] * 100
                    )

                    confidence = (
                        max(probabilities) * 100
                    )

                st.markdown("---")

                st.markdown(
                    '<div class="section-title">🎯 Prediction Result</div>',
                    unsafe_allow_html=True
                )

                if prediction == 1:

                    st.markdown("""
                    <div class="info-card">
                        <h2 style="color:#36E0C0;">
                            😊 POSITIVE SENTIMENT
                        </h2>
                        <p>
                            This review expresses a positive opinion!
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                else:

                    st.markdown("""
                    <div class="info-card">
                        <h2 style="color:#FF8066;">
                            ☹️ NEGATIVE SENTIMENT
                        </h2>
                        <p>
                            This review expresses a negative opinion.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                # Confidence

                st.metric(
                    "🎯 Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    confidence / 100
                )

                st.markdown(
                    "### 📊 Sentiment Probabilities"
                )

                left, right = st.columns(2)

                left.metric(
                    "☹️ Negative Probability",
                    f"{negative_probability:.2f}%"
                )

                right.metric(
                    "😊 Positive Probability",
                    f"{positive_probability:.2f}%"
                )

                # Probability Chart

                fig, ax = plt.subplots(
                    figsize=(8, 3.5)
                )

                bars = ax.bar(
                    ["Negative", "Positive"],
                    [
                        negative_probability,
                        positive_probability
                    ],
                    color=["#FF8066", "#00D6B2"],
                    width=0.5
                )

                ax.set_ylim(0, 110)

                ax.set_ylabel("Probability (%)")

                ax.set_title(
                    "Sentiment Probability Analysis"
                )

                for bar in bars:

                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 2,
                        f"{bar.get_height():.1f}%",
                        ha="center",
                        color="white",
                        fontweight="bold"
                    )

                style_plot(fig, ax)

                st.pyplot(
                    fig,
                    use_container_width=True
                )

                plt.close(fig)

            else:

                st.warning(
                    "⚠️ Please enter a movie review first."
                )


    # ==================================================
    # TAB 2: MODEL PERFORMANCE
    # ==================================================

    with tab2:

        st.markdown(
            '<div class="section-title">📈 Machine Learning Performance</div>',
            unsafe_allow_html=True
        )

        a, b = st.columns(2)

        a.metric(
            "🎯 Model Accuracy",
            f"{accuracy * 100:.2f}%"
        )

        b.metric(
            "🧪 Test Reviews",
            f"{len(y_test):,}"
        )

        # Confusion Matrix

        st.markdown("### 🔥 Confusion Matrix")

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        fig.patch.set_facecolor("#123B40")

        ax.set_facecolor("#123B40")

        ax.imshow(
            matrix,
            cmap="GnBu"
        )

        for i in range(2):

            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center",
                    color="#FFFFFF",
                    fontsize=18,
                    fontweight="bold"
                )

        ax.set_xticks([0, 1])

        ax.set_yticks([0, 1])

        ax.set_xticklabels(
            ["Negative", "Positive"],
            color="white"
        )

        ax.set_yticklabels(
            ["Negative", "Positive"],
            color="white"
        )

        ax.set_xlabel(
            "Predicted Sentiment",
            color="white"
        )

        ax.set_ylabel(
            "Actual Sentiment",
            color="white"
        )

        ax.set_title(
            "Confusion Matrix",
            color="#36E0C0",
            fontsize=16,
            fontweight="bold"
        )

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)

        # Classification Report

        st.markdown(
            "### 📋 Classification Report"
        )

        report_df = pd.DataFrame(
            report
        ).transpose().round(3)

        st.dataframe(
            report_df,
            use_container_width=True
        )

        # Accuracy metrics

        st.markdown("### 📊 Performance Metrics")

        metric_names = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

        metric_values = [
            accuracy,
            report["weighted avg"]["precision"],
            report["weighted avg"]["recall"],
            report["weighted avg"]["f1-score"]
        ]

        fig, ax = plt.subplots(
            figsize=(9, 4)
        )

        bars = ax.bar(
            metric_names,
            metric_values,
            color=[
                "#00D6B2",
                "#55D6F5",
                "#32BFA6",
                "#83E8D5"
            ],
            width=0.55
        )

        ax.set_ylim(0, 1.1)

        ax.set_ylabel("Score")

        ax.set_title(
            "Model Evaluation Scores"
        )

        for bar in bars:

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.025,
                f"{bar.get_height() * 100:.1f}%",
                ha="center",
                color="white",
                fontweight="bold"
            )

        style_plot(fig, ax)

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)


    # ==================================================
    # TAB 3: DATA INSIGHTS
    # ==================================================

    with tab3:

        st.markdown(
            '<div class="section-title">📊 Explore Sentiment Distribution</div>',
            unsafe_allow_html=True
        )

        left, right = st.columns(2)

        with left:

            st.markdown(
                "### 🥧 Sentiment Breakdown"
            )

            fig, ax = plt.subplots(
                figsize=(6, 5)
            )

            fig.patch.set_facecolor("#123B40")

            ax.set_facecolor("#123B40")

            ax.pie(
                [negative, positive],
                labels=["Negative", "Positive"],
                autopct="%1.1f%%",
                startangle=90,
                colors=["#FF8066", "#00D6B2"],
                wedgeprops={
                    "width": 0.45,
                    "edgecolor": "#123B40"
                },
                textprops={
                    "color": "white",
                    "fontsize": 11
                }
            )

            ax.set_title(
                "Review Sentiment",
                color="#36E0C0",
                fontsize=15
            )

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

        with right:

            st.markdown(
                "### 📊 Number of Reviews"
            )

            fig, ax = plt.subplots(
                figsize=(6, 5)
            )

            bars = ax.bar(
                ["Negative", "Positive"],
                [negative, positive],
                color=["#FF8066", "#00D6B2"],
                width=0.55
            )

            ax.set_ylabel(
                "Number of Reviews"
            )

            ax.set_title(
                "Sentiment Count"
            )

            for bar in bars:

                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 10,
                    str(int(bar.get_height())),
                    ha="center",
                    color="white",
                    fontweight="bold"
                )

            style_plot(fig, ax)

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

        # Project explanation

        st.markdown(
            '<div class="section-title">🧠 How This Project Works</div>',
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class="info-card">

            <h3>1. Natural Language Processing</h3>

            <p>
                Processes written movie reviews and prepares
                text data for machine learning.
            </p>

            <h3>2. TF-IDF Vectorization</h3>

            <p>
                Converts movie review text into numerical
                features that the machine learning model
                can understand.
            </p>

            <h3>3. Complement Naive Bayes</h3>

            <p>
                Uses a Complement Naive Bayes classifier
                to identify positive and negative reviews.
            </p>

            <h3>4. Sentiment Prediction</h3>

            <p>
                Analyses new movie reviews and predicts
                their sentiment with probability scores.
            </p>

        </div>
        """, unsafe_allow_html=True)


    # ==================================================
    # TAB 4: DATASET
    # ==================================================

    with tab4:

        st.markdown(
            '<div class="section-title">📁 Movie Review Dataset</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Explore the movie reviews used for training "
            "and testing the machine learning model."
        )

        # Dataset metrics

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Reviews",
            f"{len(data):,}"
        )

        c2.metric(
            "Positive Reviews",
            f"{positive:,}"
        )

        c3.metric(
            "Negative Reviews",
            f"{negative:,}"
        )

        # Dataset table

        display_data = data[
            ["Review", "Sentiment"]
        ].copy()

        display_data["Sentiment"] = (
            display_data["Sentiment"].map({
                "pos": "Positive",
                "neg": "Negative"
            })
        )

        st.markdown("### 📋 Dataset Preview")

        st.dataframe(
            display_data,
            use_container_width=True,
            height=400,
            hide_index=True
        )

        # Download CSV

        csv = display_data.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Dataset CSV",
            data=csv,
            file_name="movie_reviews_dataset.csv",
            mime="text/csv",
            use_container_width=True
        )


    # ==================================================
    # FOOTER
    # ==================================================

    st.markdown("---")

    st.markdown("""
    <div class="footer">

        🎬 <b>MovieMind</b> | Movie Review Sentiment Analysis

        <br><br>

        Built with Python, NLTK, TF-IDF,
        Complement Naive Bayes and Streamlit

        <br><br>

        Data Science Assignment 5

        <br>

        © 2026 MovieMind. All Rights Reserved.

    </div>
    """, unsafe_allow_html=True)


# ==================================================
# ERROR HANDLING
# ==================================================

except Exception as e:

    st.error(
        f"Unable to load the machine learning model: {e}"
    )

    st.info(
        "Check your requirements.txt file and internet "
        "connection. The NLTK Movie Reviews dataset "
        "must be downloadable."
    )
