
import streamlit as st
import joblib
import re

# Load trained model
model = joblib.load("spam_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Page configuration
st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧",
    layout="centered"
)

st.title("📧 Email Spam Detection System")

st.write(
    "Enter an email message below to check "
    "whether it is spam or legitimate."
)

email = st.text_area(
    "Enter your email message:",
    height=180,
    placeholder="Paste your email content here..."
)

if st.button("Detect Spam", use_container_width=True):

    if email.strip():

        cleaned_email = clean_text(email)

        email_vector = tfidf.transform([cleaned_email])

        prediction = model.predict(email_vector)[0]

        if prediction == 1:
            st.error("🚨 This message is SPAM!")
        else:
            st.success("✅ This message is NOT SPAM!")

    else:
        st.warning("Please enter an email message.")

st.divider()

st.caption("Machine Learning | NLP | TF-IDF")
