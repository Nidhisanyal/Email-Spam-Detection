import streamlit as st
import pandas as pd
import joblib
import re
import string

saved_data = joblib.load("model/spam_model.pkl")

model = saved_data["model"]
features = saved_data["features"]

def clean_text(text):

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"\S+@\S+", " ", text)

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    text = re.sub(r"\s+", " ", text).strip()

    return text

def extract_features(email):

    email = clean_text(email)

    words = email.split()

    word_counts = {}

    for word in words:
        word_counts[word] = word_counts.get(word, 0) + 1


    input_data = {}

    for feature in features:
        input_data[feature] = word_counts.get(feature, 0)


    input_df = pd.DataFrame([input_data])

    return input_df


st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📧",
    layout="centered"
)

st.title("📧 Email Spam Detection")

st.write(
    "Enter an email message to check whether "
    "it is Spam or Not Spam."
)

st.divider()



subject = st.text_input(
    "Email Subject",
    placeholder="Enter email subject..."
)

email = st.text_area(
    "Email Content",
    placeholder="Paste your email content here...",
    height=200
)


if st.button("Check Email", type="primary"):

    if not email.strip():

        st.warning("Please enter email content.")

    else:

        full_email = subject + " " + email

        input_df = extract_features(full_email)

        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        spam_probability = probabilities[
            list(model.classes_).index(1)
        ]


        st.divider()

        if prediction == 1:

            st.error("🚨 SPAM EMAIL DETECTED!")

            st.write(
                "This email has been classified as Spam."
            )

        else:

            st.success("✅ NOT SPAM")

            st.write(
                "This email has been classified as legitimate."
            )

        st.metric(
            "Spam Probability",
            f"{spam_probability * 100:.2f}%"
        )

        st.progress(float(spam_probability))

        st.caption(
            "Predictions are based on word frequencies "
            "learned from your training dataset. "
            "They are not a guarantee of email safety."
        )


st.divider()

st.caption(
    "Built using Python, NLP and Machine Learning."
)
