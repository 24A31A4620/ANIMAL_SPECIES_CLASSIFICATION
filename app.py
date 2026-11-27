
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from pathlib import Path

# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Wildlife AI | Animal Species Classification",
    page_icon="🐾",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "animal_classifier_22.keras"
CLASS_PATH = BASE_DIR / "class_names_22.json"

IMG_SIZE = (160, 160)

# --------------------------------------------------
# LOAD MODEL AND CLASS NAMES
# --------------------------------------------------

@st.cache_resource
def load_model_file():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


@st.cache_data
def load_class_names():
    if not CLASS_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_PATH.name}"
        )

    with open(CLASS_PATH, "r") as file:
        names = json.load(file)

    return names


try:
    model = load_model_file()
    class_names = load_class_names()

    output_count = int(model.output_shape[-1])

    if output_count != len(class_names):
        st.error(
            f"Model has {output_count} outputs, "
            f"but JSON contains {len(class_names)} class names. "
            "Please use the matching model and JSON files."
        )
        st.stop()

except Exception as error:
    st.error(f"Unable to load the AI model: {error}")
    st.stop()


# --------------------------------------------------
# CUSTOM CSS - PROFESSIONAL LIGHT BLUE THEME
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 5% 10%, #e4f2ff 0%, transparent 28%),
        radial-gradient(circle at 95% 85%, #eaf4ff 0%, transparent 30%),
        linear-gradient(135deg, #ffffff 0%, #f3f8ff 55%, #ffffff 100%);
    color: #142d4e;
}

.block-container {
    max-width: 1050px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.navbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 15px 24px;
    background: rgba(255,255,255,0.88);
    border: 1px solid #dce9f7;
    border-radius: 16px;
    box-shadow: 0 5px 20px rgba(35,75,120,0.06);
    margin-bottom: 45px;
}

.brand {
    font-size: 23px;
    font-weight: 800;
    color: #123b68;
}

.brand span {
    color: #1683d8;
}

.nav-right {
    color: #526b86;
    font-size: 13px;
    font-weight: 600;
}

.hero {
    text-align: center;
    padding: 12px 15px 25px;
}

.eyebrow {
    color: #1676c2;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
    margin-bottom: 14px;
}

.hero h1 {
    color: #102d50;
    font-size: 48px;
    font-weight: 800;
    line-height: 1.15;
    margin: 0 0 18px;
}

.hero h1 span {
    color: #1683d8;
}

.hero p {
    max-width: 700px;
    margin: auto;
    color: #52677f;
    font-size: 16px;
    line-height: 1.8;
}

.section-card {
    background: rgba(255,255,255,0.92);
    border: 1px solid #dce8f5;
    border-radius: 20px;
    padding: 27px;
    box-shadow: 0 10px 30px rgba(33,78,125,0.07);
    margin-top: 22px;
}

.section-title {
    color: #15385e;
    font-size: 22px;
    font-weight: 750;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #6b7e94;
    font-size: 13px;
    margin-bottom: 20px;
}

.result-card {
    background: linear-gradient(135deg, #ffffff, #edf6ff);
    border: 1px solid #cfe2f6;
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    margin-top: 24px;
    box-shadow: 0 10px 28px rgba(35,90,145,0.08);
}

.result-label {
    color: #62809e;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.result-animal {
    color: #1268ad;
    font-size: 38px;
    font-weight: 800;
    margin: 8px 0 20px;
    text-transform: capitalize;
}

.confidence {
    display: inline-block;
    padding: 12px 30px;
    border-radius: 30px;
    background: #dceeff;
    color: #125b99;
    font-size: 24px;
    font-weight: 800;
}

.info-text {
    color: #71839a;
    font-size: 12px;
    text-align: center;
    line-height: 1.7;
    margin-top: 18px;
}

.step-card {
    background: #ffffff;
    border: 1px solid #dce8f5;
    border-radius: 15px;
    padding: 20px;
    height: 100%;
}

.step-number {
    color: #1683d8;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1px;
}

.step-title {
    color: #183c62;
    font-size: 17px;
    font-weight: 750;
    margin: 9px 0;
}

.step-description {
    color: #71839a;
    font-size: 13px;
    line-height: 1.6;
}

.footer {
    text-align: center;
    color: #8192a6;
    font-size: 12px;
    margin-top: 45px;
    padding: 20px;
    border-top: 1px solid #dce8f5;
}

div.stButton > button {
    background: linear-gradient(90deg, #1676c2, #2196e3);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 13px 25px;
    font-weight: 700;
    min-height: 48px;
    width: 100%;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #105e9d, #1676c2);
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background: #f5faff;
    border: 1.5px dashed #8bbde9;
    border-radius: 15px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# NAVIGATION BAR
# --------------------------------------------------

st.markdown("""
<div class="navbar">
    <div class="brand">🐾 Wildlife <span>AI</span></div>
    <div class="nav-right">
        ANIMAL SPECIES CLASSIFICATION
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HOME / HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="eyebrow">AI-POWERED WILDLIFE RECOGNITION</div>
    <h1>Animal Species<br><span>Classification</span></h1>
    <p>
        Discover the beauty of wildlife with our intelligent
        animal recognition platform. Simply upload an animal
        image and let our AI identify its species.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# UPLOAD SECTION
# --------------------------------------------------

st.markdown("""
<div class="section-card">
    <div class="section-title">📤 Upload Animal Image</div>
    <div class="section-subtitle">
        Choose a clear animal image from your device.
        Supported formats: JPG, JPEG and PNG.
    </div>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose an animal image",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Animal Image",
            use_container_width=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("✦ Identify Animal", use_container_width=True):

            with st.spinner("Analyzing image..."):

                # IMPORTANT:
                # The trained model already contains
                # Rescaling(1./127.5, offset=-1).
                # Therefore, DO NOT normalize here.
                resized_image = image.resize(IMG_SIZE)

                image_array = np.asarray(
                    resized_image,
                    dtype=np.float32
                )

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                predicted_index = int(np.argmax(predictions))
                predicted_animal = class_names[predicted_index]
                confidence = float(predictions[predicted_index]) * 100

                top_indices = np.argsort(predictions)[-5:][::-1]

            # Save results for display
            st.session_state["predicted_animal"] = predicted_animal
            st.session_state["confidence"] = confidence
            st.session_state["top_indices"] = top_indices.tolist()
            st.session_state["predictions"] = predictions.tolist()
            st.session_state["uploaded_image"] = image

    except Exception as error:
        st.error(f"Image prediction failed: {error}")


# --------------------------------------------------
# PREDICTION RESULT
# --------------------------------------------------

if "predicted_animal" in st.session_state:

    st.markdown("""
    <div class="section-card">
        <div class="section-title">📊 Prediction Result</div>
        <div class="section-subtitle">
            Your AI animal identification result.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="result-card">
        <div class="result-label">PREDICTED ANIMAL</div>
        <div class="result-animal">
            {st.session_state["predicted_animal"].title()}
        </div>
        <div class="result-label">PREDICTION CONFIDENCE</div>
        <br>
        <div class="confidence">
            {st.session_state["confidence"]:.2f}%
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Top 5 Predictions")

    predictions = st.session_state["predictions"]
    top_indices = st.session_state["top_indices"]

    for index in top_indices:
        name = class_names[index]
        score = predictions[index] * 100

        st.write(f"**{name.title()} — {score:.2f}%**")
        st.progress(float(predictions[index]))

    st.markdown("""
    <div class="info-text">
        The model predicts among the animal categories used during training.
        Confidence represents the model's prediction score and does not
        guarantee that the prediction is correct.
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# HOW IT WORKS
# --------------------------------------------------

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("## How It Works")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">STEP 01</div>
        <div class="step-title">📷 Upload Image</div>
        <div class="step-description">
            Select a clear animal image from your device.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">STEP 02</div>
        <div class="step-title">🧠 AI Analysis</div>
        <div class="step-description">
            The trained deep learning model analyzes the image.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">STEP 03</div>
        <div class="step-title">📊 View Result</div>
        <div class="step-description">
            View the predicted animal and its confidence score.
        </div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# PROJECT DETAILS
# --------------------------------------------------

with st.expander("Project Details"):

    st.write("**Project:** Animal Species Classification")
    st.write("**AI Model:** MobileNetV2 Transfer Learning")
    st.write("**Framework:** TensorFlow and Keras")
    st.write("**Interface:** Streamlit")
    st.write("**Input Image Size:** 160 × 160 pixels")
    st.write("**Number of Categories:**", len(class_names))


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    <b>Wildlife AI</b> · Animal Species Classification<br>
    Built using Python · TensorFlow · Keras · Streamlit
</div>
""", unsafe_allow_html=True)
