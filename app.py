
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load("fake_news_detector.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    news = ""
    fake_probability = 0.0
    real_probability = 0.0

    if request.method == "POST":
        news = request.form.get("news", "").strip()

        if news:
            news_vector = vectorizer.transform([news])
            probabilities = model.predict_proba(news_vector)[0]

            # Identify probabilities using model class labels
            class_probabilities = dict(
                zip(model.classes_, probabilities)
            )

            fake_probability = float(class_probabilities.get(0, 0))
            real_probability = float(class_probabilities.get(1, 0))

            if fake_probability > 0.8:
                result = "Fake News"
            elif real_probability > 0.8:
                result = "Real News"
            else:
                result = "Uncertain Prediction"

    return render_template(
        "index.html",
        result=result,
        news=news,
        fake_probability=fake_probability,
        real_probability=real_probability
    )


if __name__ == "__main__":
    app.run(debug=True)
