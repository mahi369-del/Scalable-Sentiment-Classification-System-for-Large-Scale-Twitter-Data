# ==========================================
# HIGH ACCURACY OFFLINE SENTIMENT MODEL
# TF-IDF (Bi-grams) + Linear SVM
# ==========================================

import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# 1. Load Dataset
# ==========================================

df = pd.read_csv(
    "/kaggle/input/datasets/kazanova/sentiment140/training.1600000.processed.noemoticon.csv",
    encoding="latin-1",
    header=None
)

df.columns = ["target", "id", "date", "flag", "user", "text"]
df = df[["target", "text"]]

df["target"] = df["target"].replace({0: 0, 4: 1})

# Use larger sample for better accuracy
df = df.sample(100000, random_state=42)

print("Dataset Loaded:", df.shape)

# ==========================================
# 2. Clean Text (Improved)
# ==========================================

def clean(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text.lower()

df["text"] = df["text"].apply(clean)

# ==========================================
# 3. Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["target"],
    test_size=0.2,
    random_state=42,
    stratify=df["target"]
)

# ==========================================
# 4. TF-IDF with Bi-grams
# ==========================================

vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1,2),   # Uni + Bi grams
    stop_words="english"
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ==========================================
# 5. Linear SVM (Stronger than Logistic)
# ==========================================

model = LinearSVC()
model.fit(X_train_vec, y_train)

# ==========================================
# 6. Evaluation
# ==========================================

y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
