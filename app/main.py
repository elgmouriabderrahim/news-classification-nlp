import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="News Classifier", page_icon="📰")

ROOT = Path(__file__).resolve().parent.parent


# Load the final model and recreate the tokenizer from Step 2
@st.cache_resource
def load_resources():
    model = tf.keras.models.load_model(
        ROOT / "models/final_model.keras", compile=False
    )

    with open(ROOT / "data/processed/sequences/tokenizer.json", encoding="utf-8") as f:
        config = json.load(f)

    with open(ROOT / "models/final_model_info.json", encoding="utf-8") as f:
        info = json.load(f)

    tokenizer = tf.keras.layers.TextVectorization(
        max_tokens=config["vocab_size"],
        standardize=None,
        split="whitespace",
        output_mode="int",
        output_sequence_length=config["max_length"],
        vocabulary=config["vocabulary"]
    )

    return model, tokenizer, info


# Same normalization as Step 1
def normalize_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


st.title("📰 News Classifier")
st.write("Classify an English news article into one of four categories.")

try:
    model, tokenizer, info = load_resources()
except (OSError, ValueError) as error:
    st.error(f"Could not load model or tokenizer: {error}")
    st.stop()

class_names = info["class_names"]
st.caption(f"Model: {info['model']} | Embedding: {info['embedding']}")

with st.form("article"):
    title = st.text_input("Article title")
    description = st.text_area("Article description", height=150)
    submitted = st.form_submit_button("Classify article", type="primary")

if submitted:
    # AG News text contains both the title and the description
    text = normalize_text(title + " " + description)

    if not text:
        st.warning("Please enter a title or description.")
    else:
        # Convert to indices and apply padding/truncation automatically
        sequence = tokenizer(tf.constant([text]))

        # Predict the probabilities for the four classes
        probabilities = model.predict(sequence, verbose=0)[0]
        index = int(probabilities.argmax())

        st.subheader("Prediction")
        st.success(f"Category: {class_names[index]}")
        st.metric("Model confidence", f"{probabilities[index]:.2%}")

        st.subheader("Category probabilities")
        for category, probability in zip(class_names, probabilities):
            st.write(f"{category}: {probability:.2%}")
            st.progress(float(probability))

        results = pd.DataFrame({
            "Category": class_names,
            "Probability (%)": probabilities * 100
        }).set_index("Category")

        st.bar_chart(results)
