import sys
import joblib

if len(sys.argv) < 2:
    print('Usage: python check_news.py "your news headline here"')
    print('Example: python check_news.py "NASA launches new satellite into orbit"')
    sys.exit(1)

news = " ".join(sys.argv[1:])

try:
    model = joblib.load("fake_news_detector.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
except FileNotFoundError:
    print("Model not found. Train first by running: python project2.py")
    sys.exit(1)

prediction_prob = model.predict_proba(vectorizer.transform([news]))[0]
fake_prob = prediction_prob[0]
real_prob = prediction_prob[1]
result = "Fake News" if fake_prob > 0.8 else "Real News"

print(f"Headline : {news}")
print(f"Result   : {result}")
print(f"Fake %   : {fake_prob:.1%}")
print(f"Real %   : {real_prob:.1%}")
