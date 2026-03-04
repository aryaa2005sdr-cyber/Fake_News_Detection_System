import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Very small data
data = pd.DataFrame({
    'text': ['This is real news'] * 5 + ['This is fake news'] * 5,
    'label': [1] * 5 + [0] * 5
})

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['text'])
model = LogisticRegression()
model.fit(X, data['label'])

with open('model_test.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('vectorizer_test.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("Test model saved!")
