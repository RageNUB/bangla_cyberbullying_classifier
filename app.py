import os
import joblib
import streamlit as st

MODEL_FILE = "char_model.pkl"
VECTORIZER_FILE = "char_vectorizer.pkl"

st.set_page_config(page_title="Bangla Comment Classifier", page_icon="🛡️")

@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_FILE) or not os.path.exists(VECTORIZER_FILE):
        return None, None
    return joblib.load(MODEL_FILE), joblib.load(VECTORIZER_FILE)

model, vectorizer = load_artifacts()

st.title("🛡️ Bangla Online Comment Classifier")
st.caption("Character-level TF-IDF research prototype")

st.write(
    "This demo uses the final Character TF-IDF + Logistic Regression "
    "model from the research experiment."
)

if model is None or vectorizer is None:
    st.error("Missing char_model.pkl or char_vectorizer.pkl.")
    st.info("Put both files in the same folder as app.py, then restart Streamlit.")
    st.code(
        "joblib.dump(char_model, 'char_model.pkl')\n"
        "joblib.dump(char_vectorizer, 'char_vectorizer.pkl')"
    )
    st.stop()

text = st.text_area(
    "Enter a Bangla online comment",
    height=160,
    placeholder="এখানে একটি বাংলা মন্তব্য লিখুন..."
)

if st.button("🔍 Analyze Comment", type="primary", use_container_width=True):
    if not text.strip():
        st.warning("Please enter a comment.")
        st.stop()

    features = vectorizer.transform([text])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    classes = model.classes_
    confidence = probabilities.max()

    st.divider()
    st.subheader("Prediction")

    if str(prediction).lower() == "not bully":
        st.success(f"Prediction: **{prediction}**")
    elif str(prediction).lower() == "threat":
        st.warning(f"Prediction: **{prediction}**")
    else:
        st.error(f"Prediction: **{prediction}**")

    st.metric("Model confidence", f"{confidence * 100:.2f}%")

    st.subheader("Class probabilities")
    st.bar_chart({
        str(label): float(prob)
        for label, prob in zip(classes, probabilities)
    })

    st.caption(
        "The displayed confidence is the classifier's highest predicted "
        "class probability; it is not a guarantee of correctness."
    )

with st.expander("Research methodology"):
    st.markdown("""
**Final model:** Character-level TF-IDF + Logistic Regression

**Character n-grams:** 3–5

**Classes:** not bully, religious, sexual, threat, troll

**Clean test performance:** 82.64% accuracy, 81.45% Macro F1

**Character-noise performance:** 82.24% accuracy, 81.04% Macro F1
""")

with st.expander("Research limitation"):
    st.write(
        "This is a research classifier. It predicts patterns learned from "
        "the dataset and should not be treated as a definitive judgment "
        "of a person's intent or character."
    )
