from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import re
import json
import os

app = Flask(__name__)
CORS(app)

# ------------------------------------------------------
# Load vectorizer and trained models
# ------------------------------------------------------
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))
models = {
    "SVM": pickle.load(open("models/svm.pkl", "rb")),
    "Naive Bayes": pickle.load(open("models/naivebayes.pkl", "rb")),
    "Logistic Regression": pickle.load(open("models/logisticregression.pkl", "rb")),
}

# ------------------------------------------------------
# Text cleaning (normalize slang, remove punctuation)
# ------------------------------------------------------
def clean_text(text):
    text = text.lower().strip()

    slang_dict = {
        "u": "you", "ur": "your", "r": "are", "btw": "by the way", "idk": "i don't know",
        "imo": "in my opinion", "omg": "oh my god", "thx": "thanks", "pls": "please",
        "luv": "love", "gr8": "great", "b4": "before", "nvm": "never mind",
        "wtf": "what the hell", "brb": "be right back", "afaik": "as far as i know",
        "smh": "shaking my head"
    }

    for slang, full in slang_dict.items():
        text = re.sub(rf"\b{slang}\b", full, text)

    text = re.sub(r"[^a-z\s]", "", text)
    return text


# ------------------------------------------------------
# Predict emotions from all models at once
# ------------------------------------------------------
@app.route("/predict_all", methods=["POST"])
def predict_all():
    try:
        data = request.get_json()
        text = data.get("text", "")
        if not text.strip():
            return jsonify({"error": "Empty text"}), 400

        cleaned_text = clean_text(text)
        vec = vectorizer.transform([cleaned_text])

        results = {}
        emotions_summary = {}

        # Collect predictions from all models
        for model_name, model in models.items():
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(vec)[0]
                labels = model.classes_

                # Top 3 emotions
                top_idx = probs.argsort()[-3:][::-1]
                top_emotions = [
                    {"label": labels[i], "confidence": round(float(probs[i]) * 100, 2)}
                    for i in top_idx
                ]

                results[model_name] = top_emotions

                # Merge probabilities for average
                for i, lbl in enumerate(labels):
                    emotions_summary[lbl] = emotions_summary.get(lbl, []) + [probs[i]]
            else:
                pred = model.predict(vec)[0]
                results[model_name] = [{"label": pred, "confidence": 100.0}]
                emotions_summary[pred] = emotions_summary.get(pred, []) + [1.0]

        # Averaged emotion scores (combine all models)
        averaged_emotions = [
            {"label": lbl, "confidence": round(float(np.mean(vals) * 100), 2)}
            for lbl, vals in emotions_summary.items()
        ]
        averaged_emotions = sorted(averaged_emotions, key=lambda x: x["confidence"], reverse=True)

        return jsonify({
            "cleaned_text": cleaned_text,
            "models": results,
            "averaged": averaged_emotions
        })

    except Exception as e:
        print("Error:", e)
        return jsonify({"error": "Internal Server Error"}), 500


# ------------------------------------------------------
# Route for returning model metrics (accuracy, precision, recall, f1)
# ------------------------------------------------------
@app.route("/metrics", methods=["GET"])
def metrics():
    try:
        metrics_path = os.path.join("models", "metrics.json")
        if not os.path.exists(metrics_path):
            return jsonify({"error": "Metrics file not found. Run model_training.py first."}), 404

        with open(metrics_path, "r") as f:
            metrics_data = json.load(f)
        return jsonify(metrics_data)
    except Exception as e:
        print("Metrics error:", e)
        return jsonify({"error": "Failed to load metrics"}), 500


# ------------------------------------------------------
# Home route (optional check)
# ------------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Emotion Detection API is running"})


# ------------------------------------------------------
# Run Flask
# ------------------------------------------------------
if __name__ == "__main__":
    print("🚀 Flask server running on http://127.0.0.1:5000")
    app.run(debug=True)
