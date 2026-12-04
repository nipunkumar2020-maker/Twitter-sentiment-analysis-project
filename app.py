import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from transformers import pipeline
from wordcloud import STOPWORDS, WordCloud

# Set to True for local demos. Set to False when deploying on a low-memory host
# (the irony model needs about 500 MB of extra memory).
ENABLE_IRONY = True

MODELS = {
    "English": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "Hinglish": "pascalrai/hinglish-twitter-roberta-base-sentiment",
}
IRONY_MODEL = "cardiffnlp/twitter-roberta-base-irony"
MAX_ROWS = 500
LOW_CONFIDENCE = 0.6

EXAMPLES = {
    "English": [
        "I love this new phone!",
        "Great, it broke the first day...",
        "I love waiting two hours for my food.",
    ],
    "Hinglish": [
        "tu mujhe pasandh heh",
        "kal meeting hai 3 baje",
        "ye movie bahut bekar thi, paisa barbaad",
    ],
}

HINGLISH_STOPWORDS = {
    "hai", "hain", "ho", "hu", "hun", "tha", "thi", "the", "ka", "ki", "ke",
    "ko", "se", "me", "mein", "par", "pe", "aur", "ya", "to", "toh", "bhi",
    "nahi", "nhi", "ye", "yeh", "wo", "woh", "mai", "main", "tum", "tu",
    "hum", "kya", "kuch", "bhai", "heh",
}

# Some models return LABEL_0/1/2 instead of names
LABEL_MAP = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}
IRONY_MAP = {"label_0": "non_irony", "label_1": "irony"}

LABELS = {
    "positive": ("Positive 😊", st.success),
    "neutral": ("Neutral 😐", st.info),
    "negative": ("Negative 😞", st.error),
}


@st.cache_resource(max_entries=2)
def load_model(model_name):
    """Load a model once and reuse it. At most 2 models stay in memory."""
    return pipeline("sentiment-analysis", model=model_name)


def normalize(label):
    label = label.lower()
    return LABEL_MAP.get(label, label)


def preprocess_for_irony(text):
    """The irony model expects @user and http placeholders."""
    tokens = []
    for token in text.split(" "):
        if token.startswith("@") and len(token) > 1:
            token = "@user"
        elif token.startswith("http"):
            token = "http"
        tokens.append(token)
    return " ".join(tokens)


def is_irony(result):
    label = result["label"].lower()
    return IRONY_MAP.get(label, label) == "irony"


def clean_for_cloud(text):
    """Remove URLs and mentions so they don't dominate the cloud."""
    text = re.sub(r"http\S+|www\S+", "", text)
    return re.sub(r"@\w+", "", text)


def show_wordcloud(texts, label, stopwords):
    combined = " ".join(texts)
    try:
        cloud = WordCloud(
            width=800,
            height=400,
            background_color="white",
            stopwords=stopwords,
            collocations=False,
        ).generate(combined)
    except ValueError:
        st.info(f"Not enough words to build a word cloud for: {label}.")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)


def set_example(text):
    st.session_state.tweet_text = text


st.title("Twitter Sentiment Analysis")

language = st.radio("Language", ["English", "Hinglish"], horizontal=True)
classifier = load_model(MODELS[language])
stopwords = set(STOPWORDS) | HINGLISH_STOPWORDS if language == "Hinglish" else set(STOPWORDS)

use_irony = False
if ENABLE_IRONY:
    irony_box = st.checkbox(
        "Detect irony / sarcasm (English only, loads an extra model)",
        disabled=(language == "Hinglish"),
    )
    use_irony = irony_box and language == "English"
irony_classifier = load_model(IRONY_MODEL) if use_irony else None

if "tweet_text" not in st.session_state:
    st.session_state.tweet_text = ""

tab_single, tab_csv, tab_perf = st.tabs(["Single tweet", "Upload CSV", "Model performance"])

with tab_single:
    st.write("Try an example:")
    columns = st.columns(len(EXAMPLES[language]))
    for column, example in zip(columns, EXAMPLES[language]):
        column.button(
            example,
            on_click=set_example,
            args=(example,),
            key=f"example_{language}_{example}",
        )

    tweet = st.text_area("Enter your tweet:", key="tweet_text")

    if st.button("Analyze"):
        if tweet.strip():
            result = classifier(tweet, truncation=True)[0]
            text, show = LABELS[normalize(result["label"])]
            show(f"{text} ({result['score']:.0%} confidence)")

            if use_irony:
                irony = irony_classifier(preprocess_for_irony(tweet), truncation=True)[0]
                if is_irony(irony):
                    st.warning(
                        f"Possible irony / sarcasm detected ({irony['score']:.0%} confidence). "
                        "The literal sentiment above may be the opposite of what the author means."
                    )
                else:
                    st.caption(f"No irony detected ({irony['score']:.0%} confidence).")
        else:
            st.warning("Please enter some text first.")

with tab_csv:
    st.write(f"Upload a CSV file with a column named **text** (first {MAX_ROWS} rows are analysed).")
    file = st.file_uploader("Choose a CSV file", type="csv")

    if file is not None:
        df = pd.read_csv(file)

        if "text" not in df.columns:
            st.error("The CSV must have a column named 'text'.")
        else:
            df = df.dropna(subset=["text"]).head(MAX_ROWS).copy()
            texts = df["text"].astype(str).tolist()

            with st.spinner("Analysing tweets..."):
                results = classifier(texts, truncation=True, batch_size=16)

                if use_irony:
                    irony_results = irony_classifier(
                        [preprocess_for_irony(t) for t in texts],
                        truncation=True,
                        batch_size=16,
                    )

            df["sentiment"] = [normalize(r["label"]).capitalize() for r in results]
            df["confidence"] = [round(r["score"], 3) for r in results]

            if use_irony:
                df["possibly_ironic"] = ["Yes" if is_irony(r) else "No" for r in irony_results]

            # Summary numbers
            total = len(df)
            positive_pct = (df["sentiment"] == "Positive").mean()
            low_conf = (df["confidence"] < LOW_CONFIDENCE).sum()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tweets analysed", total)
            m2.metric("Positive", f"{positive_pct:.0%}")
            m3.metric(f"Low confidence (<{LOW_CONFIDENCE:.0%})", int(low_conf))
            if use_irony:
                m4.metric("Possibly ironic", int((df["possibly_ironic"] == "Yes").sum()))

            # Bar chart and pie chart side by side
            counts = df["sentiment"].value_counts()
            left, right = st.columns(2)

            with left:
                st.subheader("Sentiment distribution")
                st.bar_chart(counts)

            with right:
                st.subheader("Sentiment share")
                fig, ax = plt.subplots(figsize=(4, 4))
                ax.pie(
                    counts.values,
                    labels=counts.index,
                    autopct="%1.0f%%",
                    startangle=90,
                )
                ax.axis("equal")
                st.pyplot(fig)

            # Most confident tweets
            st.subheader("Most confident tweets")
            for sentiment in ["Positive", "Negative"]:
                top = (
                    df[df["sentiment"] == sentiment]
                    .nlargest(5, "confidence")[["text", "confidence"]]
                )
                st.write(f"**Top {sentiment.lower()} tweets**")
                if top.empty:
                    st.write("None found.")
                else:
                    st.dataframe(top, hide_index=True)

            # Possibly ironic tweets
            if use_irony:
                st.subheader("Possibly ironic tweets")
                ironic = df[df["possibly_ironic"] == "Yes"][["text", "sentiment", "confidence"]]
                if ironic.empty:
                    st.write("None found.")
                else:
                    st.caption(
                        "For these tweets the literal sentiment may be the opposite "
                        "of the author's intent."
                    )
                    st.dataframe(ironic, hide_index=True)

            # Hashtags
            hashtags = (
                df["text"].astype(str).str.findall(r"#\w+").explode().dropna().str.lower()
            )
            if not hashtags.empty:
                st.subheader("Top hashtags")
                st.bar_chart(hashtags.value_counts().head(10))

            # Word cloud
            st.subheader("Word cloud")
            choice = st.selectbox("Show words from", ["All", "Positive", "Neutral", "Negative"])
            subset = df if choice == "All" else df[df["sentiment"] == choice]
            cleaned = subset["text"].astype(str).apply(clean_for_cloud).tolist()
            show_wordcloud(cleaned, choice, stopwords)

            # Full results
            st.subheader("Results")
            st.dataframe(df)

            st.download_button(
                "Download results as CSV",
                df.to_csv(index=False).encode("utf-8"),
                file_name="sentiment_results.csv",
                mime="text/csv",
            )

with tab_perf:
    st.subheader("Baseline model: Logistic Regression")
    st.write("Accuracy: **79.6%** on 40,000 held-out tweets.")

    matrix_path = Path(__file__).parent / "Screenshots" / "confusion_matrix.png"
    if matrix_path.exists():
        st.image(
            str(matrix_path),
            caption="Confusion matrix (rows = actual, columns = predicted)",
            width=500,
        )
    else:
        st.info("Run sentiment.py to generate Screenshots/confusion_matrix.png.")

    st.caption("The RoBERTa models are pretrained and were not re-evaluated here.")