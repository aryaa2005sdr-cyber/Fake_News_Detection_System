import streamlit as st
import pickle
import os
import re

# Set page config
st.set_page_config(page_title="Fake News Detection", page_icon="📰", layout="centered")

# --- Functions ---

@st.cache_resource
def load_assets():
    """Load model and vectorizer with caching and error handling."""
    model_path = "model.pkl"
    vectorizer_path = "vectorizer.pkl"
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        return None, None, f"Model files not found. Please run training first."
    
    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        with open(vectorizer_path, "rb") as f:
            vectorizer = pickle.load(f)
        return model, vectorizer, None
    except Exception as e:
        return None, None, f"Error loading model files: {str(e)}"

def clean_text(text):
    text = text.lower()
    # Remove Reuters attribution which is only in real news
    text = re.sub(r'^[^-]*\(reuters\)\s*-', '', text)
    # Remove other common patterns
    text = re.sub(r'\W', ' ', text) # Remove special chars
    text = re.sub(r'\s+', ' ', text) # Remove extra whitespace
    return text.strip()

# --- UI Setup ---

st.title("📰 Fake News Detection System")
st.write("Enter a news article below to check whether it is **Real** or **Fake**.")
st.divider()

# Load assets
model, vectorizer, error_msg = load_assets()

if error_msg:
    st.error(error_msg)
    st.info("Ensure `model.pkl` and `vectorizer.pkl` exist in the project directory.")
else:
    # User input
    news_input = st.text_area("Enter News Text Here", height=200, placeholder="Paste your news article text here...")

    if st.button("Predict"):
        if news_input.strip() != "":
            with st.spinner("Analyzing text..."):
                # Preprocess input
                cleaned_input = clean_text(news_input)
                
                # Transform input
                input_data = vectorizer.transform([cleaned_input])

                # Predict
                prediction = model.predict(input_data)

                st.subheader("Results:")
                if prediction[0] == 1:
                    st.success("### ✅ This News is REAL")
                    st.balloons()
                else:
                    st.error("### ❌ This News is FAKE")
        else:
            st.warning("Please enter some news text.")

st.divider()
st.caption("Developed with Streamlit and Scikit-Learn")
