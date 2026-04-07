# ==========================================
# AI Market Intelligence System (FINAL)
# ==========================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ------------------------------------------
# Page Config
# ------------------------------------------
st.set_page_config(page_title="AI Market Intelligence", layout="wide")

st.title(" AI-Powered Market Intelligence System")
st.write("Upload dataset → AI sentiment → Market prediction")

# ------------------------------------------
# Load AI Model
# ------------------------------------------
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis", model="ProsusAI/finbert")

model = load_model()

# ------------------------------------------
# Upload File
# ------------------------------------------
file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if file:

    df = pd.read_csv(file)

    st.subheader(" Dataset Preview")
    st.dataframe(df.head())

    # ------------------------------------------
    # COLUMN SELECTION
    # ------------------------------------------
    st.subheader(" Select Columns")

    text_col = st.selectbox("Select News Column", df.columns)
    price_before_col = st.selectbox("Select Price Before", df.columns)
    price_after_col = st.selectbox("Select Price After", df.columns)

    # ------------------------------------------
    # DATA CLEANING
    # ------------------------------------------
    df[price_before_col] = pd.to_numeric(df[price_before_col], errors='coerce')
    df[price_after_col] = pd.to_numeric(df[price_after_col], errors='coerce')

    df[price_before_col].fillna(0, inplace=True)
    df[price_after_col].fillna(0, inplace=True)

    st.write(" Rows available:", len(df))

    # ------------------------------------------
    # SENTIMENT ANALYSIS
    # ------------------------------------------
    st.subheader(" Running AI Sentiment Analysis...")

    def get_sentiment(text):
        result = model(str(text))[0]
        label = result['label']
        score = result['score']

        if label == "positive":
            return "Positive", score
        elif label == "negative":
            return "Negative", -score
        else:
            return "Neutral", 0

    sentiments = df[text_col].apply(get_sentiment)

    df["Sentiment"] = sentiments.apply(lambda x: x[0])
    df["Sentiment_Score"] = sentiments.apply(lambda x: x[1])

    # ------------------------------------------
    # MARKET REACTION
    # ------------------------------------------
    df["Price_Change"] = df[price_after_col] - df[price_before_col]
    df["Market_Reaction"] = df["Price_Change"].apply(lambda x: 1 if x > 0 else 0)

    # ------------------------------------------
    # DISPLAY RESULTS
    # ------------------------------------------
    st.subheader(" AI Analysis Results")
    st.dataframe(df[[text_col, "Sentiment", "Sentiment_Score", "Price_Change"]])

    # ------------------------------------------
    # CORRELATION
    # ------------------------------------------
    correlation = df["Sentiment_Score"].corr(df["Price_Change"])
    st.metric(" Sentiment vs Price Correlation", round(correlation, 2))

    # ------------------------------------------
    # MACHINE LEARNING (SAFE)
    # ------------------------------------------
    st.subheader(" Training Prediction Model")

    X = df[["Sentiment_Score"]]
    y = df["Market_Reaction"]

    if len(df) > 10 and len(y.unique()) > 1:

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        clf = LogisticRegression()
        clf.fit(X_train, y_train)

        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)

        st.metric(" Model Accuracy", f"{round(acc*100,2)}%")

        # ------------------------------------------
        # PREDICTION
        # ------------------------------------------
        st.subheader(" Predict Market Movement")

        user_news = st.text_area("Enter News Headline")

        if st.button("Predict"):

            sentiment, score = get_sentiment(user_news)
            prediction = clf.predict([[score]])[0]

            if prediction == 1:
                result = " Price Likely to Increase"
            else:
                result = " Price Likely to Decrease"

            st.success(f"""
             Sentiment: {sentiment} ({round(score,2)})
            {result}
            """)

    else:
        st.error(" Not enough data OR only one class present")
        st.info(" Use dataset with both price increase & decrease")

    # ------------------------------------------
    # VISUALIZATION (SAFE)
    # ------------------------------------------
    if not df.empty:

        st.subheader(" Visual Dashboard")

        col1, col2 = st.columns(2)

        with col1:
            fig1, ax1 = plt.subplots()
            df["Sentiment"].value_counts().plot(kind="bar", ax=ax1)
            ax1.set_title("Sentiment Distribution")
            st.pyplot(fig1)

        with col2:
            fig2, ax2 = plt.subplots()
            ax2.plot(df[price_before_col].values, label="Before", marker="o")
            ax2.plot(df[price_after_col].values, label="After", marker="s")
            ax2.legend()
            ax2.set_title("Price Trend")
            st.pyplot(fig2)

    else:
        st.error(" No data available")

    # ------------------------------------------
    # FINAL INSIGHT
    # ------------------------------------------
    st.subheader(" AI Insight Summary")

    if correlation > 0.5:
        st.success("Strong positive relationship ")
    elif correlation < -0.5:
        st.error("Negative relationship ")
    else:
        st.info("Weak or mixed relationship")

else:
    st.info("⬆ Upload a dataset to start")