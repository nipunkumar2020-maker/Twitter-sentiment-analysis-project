import os

import joblib
import matplotlib

matplotlib.use("Agg")  # save plots to a file without opening a window
import matplotlib.pyplot as plt
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

# ---------- Load data ----------
BASE = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(BASE, "data", "archive", "training.1600000.processed.noemoticon.csv")
print("Exists:", os.path.exists(path))

cols = ["target", "id", "date", "flag", "user", "text"]
df = pd.read_csv(path, encoding="latin-1", names=cols)

df = df[["text", "target"]].sample(200000, random_state=42)
df["target"] = df["target"].replace(4, 1)


# ---------- Clean text ----------
def clean(t):
    t = t.lower()
    t = re.sub(r"http\S+|www\S+", "", t)  # URLs
    t = re.sub(r"@\w+", "", t)            # mentions
    t = re.sub(r"#", "", t)               # hashtag symbol
    t = re.sub(r"[^a-z\s]", "", t)        # numbers and punctuation
    return re.sub(r"\s+", " ", t).strip()


df["clean"] = df["text"].apply(clean)

# ---------- Train ----------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["target"], test_size=0.2, random_state=42
)

tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_v = tfidf.fit_transform(X_train)
X_test_v = tfidf.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_v, y_train)

# ---------- Evaluate ----------
pred = model.predict(X_test_v)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# ---------- Confusion matrix ----------
cm = confusion_matrix(y_test, pred)
print("Confusion matrix:")
print(cm)

os.makedirs(os.path.join(BASE, "screenshots"), exist_ok=True)
disp = ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion matrix: Logistic Regression")
plt.tight_layout()
plt.savefig(os.path.join(BASE, "screenshots", "confusion_matrix.png"), dpi=150)
print("Saved screenshots/confusion_matrix.png")

# ---------- Try a few sentences ----------
for text in ["I love this new phone!", "Worst service ever, so disappointed"]:
    result = model.predict(tfidf.transform([clean(text)]))[0]
    print(text, "->", "Positive" if result == 1 else "Negative")

# ---------- Save model ----------
joblib.dump(model, os.path.join(BASE, "model.pkl"))
joblib.dump(tfidf, os.path.join(BASE, "tfidf.pkl"))
print("Model saved!")