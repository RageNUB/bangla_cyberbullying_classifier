# Bangla Online Comment Classifier — Streamlit Demo

## 1. Save the trained artifacts in Colab

Run this after the final Character TF-IDF model has been trained:

```python
import joblib

joblib.dump(char_vectorizer, "char_vectorizer.pkl")
joblib.dump(char_model, "char_model.pkl")
```

Download both `.pkl` files and put them beside `app.py`.

Folder:

```text
bangla_comment_streamlit_demo/
├── app.py
├── requirements.txt
├── char_vectorizer.pkl
└── char_model.pkl
```

## 2. Run on Windows

Open Command Prompt in this folder:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will show a local address such as:

```text
http://localhost:8501
```

Open it in Chrome.

## Important

Use the exact fitted `char_vectorizer` and `char_model` from the
research experiment. Do not fit a new vectorizer inside the app.
