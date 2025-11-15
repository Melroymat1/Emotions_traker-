import pandas as pd
import numpy as np
import re, string, os, pickle, json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

# ------------------------------------------------------
# 1️⃣ Load dataset
# ------------------------------------------------------
df = pd.read_csv("emotions.csv").dropna()
print("Loaded:", len(df), "rows")

# ------------------------------------------------------
# 2️⃣ Improved text cleaning
# ------------------------------------------------------
emoji_dict = {
    "😊": "joy", "😢": "sad", "😡": "angry", "😨": "fear",
    "😲": "surprise", "🤢": "disgust"
}

slang_dict = {
    "u": "you", "ur": "your", "r": "are", "idk": "i dont know",
    "plz": "please", "btw": "by the way", "omg": "oh my god",
    "lol": "laugh", "lmao": "laugh", "wtf": "what the hell",
    "brb": "be right back", "imo": "in my opinion"
}

negation_words = {
    "not", "never", "no", "isnt", "dont", "doesnt", "cant", "couldnt", "wasnt"
}

def clean(text):
    text = str(text).lower().strip()

    # Replace emojis
    for emo, word in emoji_dict.items():
        text = text.replace(emo, word)

    # Replace slang
    for slang, full in slang_dict.items():
        text = re.sub(rf"\b{slang}\b", full, text)

    # Handle negation: “not happy” → “not_happy”
    text = re.sub(r"(not|never|no)\s+(\w+)", r"\1_\2", text)

    # Remove punctuation
    text = re.sub(f"[{string.punctuation}]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean)

print("Cleaned sample:\n", df["clean_text"].head())

# ------------------------------------------------------
# 3️⃣ Split dataset
# ------------------------------------------------------
X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ------------------------------------------------------
# 4️⃣ BEST TF-IDF SETTINGS for emotions
# ------------------------------------------------------
vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 3),       # unigrams + bigrams + trigrams
    analyzer="word",
    min_df=2,
    sublinear_tf=True,        # improve SVM accuracy
    strip_accents="unicode",  # normalize text
    lowercase=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Vectorization complete!")

# ------------------------------------------------------
# 5️⃣ Class balancing (VERY IMPORTANT)
# ------------------------------------------------------
classes = np.unique(y_train)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weights = {cls: w for cls, w in zip(classes, weights)}
print("Class weights:", class_weights)

# ------------------------------------------------------
# 6️⃣ Define improved models
# ------------------------------------------------------
models = {
    "SVM": LinearSVC(C=1.2),  # stronger decision boundary
    "NaiveBayes": MultinomialNB(alpha=0.3),
    "LogisticRegression": LogisticRegression(max_iter=500, C=1.5)
}

# ------------------------------------------------------
# 7️⃣ Train and evaluate models
# ------------------------------------------------------
os.makedirs("models", exist_ok=True)
metrics_summary = {}

for name, model in models.items():
    print(f"\n🚀 Training {name}...")
    model.fit(X_train_vec, y_train)
    predictions = model.predict(X_test_vec)

    acc = accuracy_score(y_test, predictions)
    p, r, f1, _ = precision_recall_fscore_support(y_test, predictions, average='weighted')

    metrics_summary[name] = {
        "accuracy": round(acc, 4),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4)
    }

    print(f"{name} → Acc={acc:.4f} | Prec={p:.4f} | Rec={r:.4f} | F1={f1:.4f}")

    pickle.dump(model, open(f"models/{name.lower()}.pkl", "wb"))

# Save vectorizer & metrics
pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))
json.dump(metrics_summary, open("models/metrics.json", "w"), indent=4)

print("\n📊 FINAL PERFORMANCE SUMMARY")
print(json.dumps(metrics_summary, indent=4))

print("\n✅ Models saved successfully in /models/")
