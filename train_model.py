import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load datasets
print("Loading data...", flush=True)
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")
print(f"Loaded {len(fake)} fake and {len(true)} true articles.", flush=True)

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine datasets
data = pd.concat([fake, true], axis=0).reset_index(drop=True)

# Data Cleaning: Remove "(Reuters) -" prefix from real news which causes massive bias
# Example: "WASHINGTON (Reuters) - The ..."
import re
def clean_text(text):
    text = text.lower()
    # Remove Reuters attribution which is only in real news
    text = re.sub(r'^[^-]*\(reuters\)\s*-', '', text)
    # Remove other common patterns if needed
    text = re.sub(r'\W', ' ', text) # Remove special chars
    text = re.sub(r'\s+', ' ', text) # Remove extra whitespace
    return text.strip()

print("Cleaning data and removing bias...", flush=True)
data["text"] = data["text"].apply(clean_text)
print("Data cleaning complete.", flush=True)

# Keep only text and label
data = data[["text", "label"]]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    data["text"], data["label"], test_size=0.2, random_state=42, shuffle=True
)

# Convert text to numerical form
print("Vectorizing text (max_features=10000)...", flush=True)
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7, max_features=10000)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
print("Vectorization complete.", flush=True)

# Train model
print("Training Logistic Regression model (max_iter=1000)...", flush=True)
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)
print("Model training complete.", flush=True)

# Evaluate model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nUnique predictions:", set(y_pred))

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("\nModel trained and saved successfully!")
