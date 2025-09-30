import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import altair as alt
from io import BytesIO

# ==============================
# APP CONFIG
# ==============================
st.set_page_config(page_title="🍲 Ghanaian Food Recognition", layout="wide")
st.title("🍲 Ghanaian Food Recognition App")



# ==============================
# LOAD MODEL
# ==============================
@st.cache_resource
def load_trained_model():
    try:
        return load_model("ghana_food_model.keras", compile=False)
    except Exception as e:
        st.warning(f"⚠️ Could not load .keras model, trying .h5 instead.\n\nError: {e}")
        return load_model("ghana_food_model.h5", compile=False)

model = load_trained_model()

# ==============================
# CLASS NAMES
# ==============================
class_names = [
    "Banku and Tilapia",
    "Bofrot",
    "Fufu with Light soup",
    "Jollof Rice",
    "Kenkey with Fried Fish",
    "Okro Soup"
]

# ==============================
# IMAGE UPLOAD & PREDICTION
# ==============================
uploaded_file = st.file_uploader("Upload a food image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Load and preprocess image
    img = tf.keras.utils.load_img(uploaded_file, target_size=(224, 224))
    img_array = tf.keras.utils.img_to_array(img)
    img_batch = np.expand_dims(img_array, axis=0)
    img_preprocessed = preprocess_input(img_batch)

    # Predict
    predictions = model.predict(img_preprocessed)[0]  # shape: (num_classes,)
    pred_class_index = np.argmax(predictions)
    pred_class_name = class_names[pred_class_index]
    confidence = float(np.max(predictions))

    # ==============================
    # SIDE-BY-SIDE LAYOUT
    # ==============================
    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(img, caption=f"Prediction: {pred_class_name}", width=400)
        st.write(f"Confidence: {confidence*100:.2f}%")
        st.progress(confidence)

    with col2:
        # Display top 3 predictions only
        top_indices = predictions.argsort()[-3:][::-1]
        top_preds = [(class_names[i], predictions[i]) for i in top_indices]
        df_top = pd.DataFrame(top_preds, columns=["Food", "Probability"])

        chart = alt.Chart(df_top).mark_bar().encode(
            x=alt.X('Probability', title='Confidence'),
            y=alt.Y('Food', sort='-x'),
            tooltip=['Food', alt.Tooltip('Probability', format='.2%')]
        ).properties(
            width=500,
            height=300,
            title="Top 3 Predictions"
        )

        st.altair_chart(chart)

    # ==============================
    # DOWNLOAD TOP 3 PREDICTIONS
    # ==============================
    df_download = df_top.copy()
    df_download["Predicted Class"] = pred_class_name
    df_download["Confidence (%)"] = confidence * 100

    csv_buffer = BytesIO()
    df_download.to_csv(csv_buffer, index=False)
    csv_buffer.seek(0)

    st.download_button(
        label="📥 Download Top 3 Predictions as CSV",
        data=csv_buffer,
        file_name="ghana_food_top3_predictions.csv",
        mime="text/csv"
    )
