import pickle
import re

# Load model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

def clean_text(text):
    text = text.lower()
    # Remove Reuters attribution which is only in real news
    text = re.sub(r'^[^-]*\(reuters\)\s*-', '', text)
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

test_cases = [
    {
        "text": "The government announced a new policy regarding the environment today in Washington. The bill aims to reduce carbon emissions by 20% over the next decade.",
        "expected": "REAL (likely)"
    },
    {
        "text": "SHOCKING: Aliens have landed in New York City and are currently eating all the pizza! Government covers it up!",
        "expected": "FAKE (likely)"
    }
]

for case in test_cases:
    cleaned = clean_text(case["text"])
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)
    result = "REAL" if pred[0] == 1 else "FAKE"
    print(f"Input: {case['text'][:50]}...")
    print(f"Prediction: {result} | Expected: {case['expected']}\n")
