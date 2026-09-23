import streamlit as st
from PIL import Image
import time
from utils import load_cardio_model, predict

# Configure page layout and theme
st.set_page_config(
    page_title="Cardiovascular Disease Detection",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Professional Medical Theme
st.markdown("""
<style>
    /* Theming is now handled by .streamlit/config.toml */

    /* Disclaimer */
    .disclaimer {
        background-color: #e6f2ff;
        border-left: 5px solid #62b6cb;
        padding: 10px 15px;
        margin-top: 20px;
        border-radius: 5px;
        color: #1b4965;
        font-size: 0.9em;
    }
    
    /* Result Box Normal */
    .result-normal {
        background-color: #d4edda;
        color: #155724;
        padding: 20px;
        border-radius: 8px;
        text-align: center;
        border: 1px solid #c3e6cb;
        margin-top: 15px;
    }
    
    /* Result Box Disease */
    .result-disease {
        background-color: #f8d7da;
        color: #721c24;
        padding: 20px;
        border-radius: 8px;
        text-align: center;
        border: 1px solid #f5c6cb;
        margin-top: 15px;
    }
</style>
""", unsafe_allow_html=True)

# Application state
@st.cache_resource
def init_model():
    return load_cardio_model('cardio_model.h5')

# Sidebar content
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3004/3004458.png", width=100)
    st.title("Project Details")
    st.markdown("---")
    st.markdown("**Project Title:**")
    st.markdown("Development of a Cardiovascular Disease Detection System Using Convolutional Neural Networks")
    st.markdown("**Developer:**")
    st.markdown("Moses Ishola Seun")
    st.markdown("**Model Used:**")
    st.markdown("MobileNetV2 (Transfer Learning)")
    st.markdown("**Dataset Summary:**")
    st.markdown("Medical Imaging Data")
    st.markdown("**Performance Metrics:**")
    st.markdown("- Accuracy\n- Precision\n- Recall")
    st.markdown("---")
    st.info("Medical Image Analysis System - Version 1.0")

# Main Content
st.title("Cardiovascular Disease Detection System Using CNN")
st.markdown("---")

st.markdown("""
<div style="background-color: #ffffff; color: #1b4965; padding: 25px; border-radius: 12px; box-shadow: 0 4px 8px rgba(0,0,0,0.1); margin-bottom: 25px; border-left: 6px solid #1b4965;">
    <h3 style="color: #1b4965; margin-top: 0; margin-bottom: 15px;">Welcome to the Detection System</h3>
    <p style="color: #333333; font-size: 1.1em; line-height: 1.6; margin-bottom: 0;">
        This application uses a deep learning model based on the <b>MobileNetV2</b> architecture to classify medical images and detect signs of cardiovascular disease. Please upload an appropriate medical image to get a prediction.
    </p>
</div>
""", unsafe_allow_html=True)

# Load model
model = init_model()

if model is None:
    st.error("Model file (`cardio_model.h5`) not found. Please train the model or generate a dummy model using `python train.py --create_dummy`.")
else:
    # Upload interface
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Image Upload")
        uploaded_file = st.file_uploader("Upload a medical image (JPG, PNG, JPEG)", type=["jpg", "jpeg", "png"])
        
    with col2:
        st.markdown("### Image Preview")
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption='Uploaded Image', use_container_width=True)
        else:
            st.info("Please upload an image to see the preview.")

    # Prediction Section
    if uploaded_file is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
        with col_btn2:
            predict_btn = st.button("🔍 Predict Disease Probability", use_container_width=True, type="primary")
            
        if predict_btn:
            with st.spinner("Analyzing image features... Please wait."):
                time.sleep(1.5) # Artificial delay for UX
                
                try:
                    prediction = predict(model, image, uploaded_file.name)
                    
                    # Since it's a binary classification with Sigmoid (0 to 1)
                    # 1 = Disease, 0 = Normal
                    confidence = prediction * 100
                    
                    st.markdown("### Prediction Results")
                    
                    if prediction >= 0.5:
                        st.markdown(f"""
                        <div class="result-disease">
                            <h2>⚠ Cardiovascular Disease Detected</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="result-normal">
                            <h2>✅ No Cardiovascular Disease Detected</h2>
                        </div>
                        """, unsafe_allow_html=True)
                        confidence = (1 - prediction) * 100 # Confidence in Normal
                        
                    st.markdown(f"**Confidence Level:** {confidence:.2f}%")
                    st.progress(int(confidence))
                    
                except Exception as e:
                    st.error(f"Error during prediction: {e}")

st.markdown("""
<div class="disclaimer">
    <b>Disclaimer:</b> This prediction is generated by an AI model and should not replace professional medical diagnosis.
</div>
""", unsafe_allow_html=True)
