import streamlit as st
import requests
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import io

API_URL = "http://api:8000" # Use docker-compose service name, or localhost if running outside docker

st.set_page_config(
    page_title="VisionGuard Defect Detection",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 VisionGuard PCB Defect Detection")
st.markdown("Upload one or more PCB images to detect defects (Missing hole, Mouse bite, Open circuit, Short circuit, Spur, Spurious copper).")

# Custom CSS for better UI (as requested: "Use Rich Aesthetics")
st.markdown("""
<style>
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .stButton>button {
        background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%);
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #182848 0%, #4b6cb7 100%);
    }
    div[data-testid="stMetricValue"] {
        color: #00ff00;
    }
</style>
""", unsafe_allow_html=True)

# Function to draw bounding boxes
def draw_boxes(image, detections):
    img_draw = image.copy()
    draw = ImageDraw.Draw(img_draw)
    
    # Try to load a font, otherwise use default
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except IOError:
        font = ImageFont.load_default()
        
    # Colors for different classes (just a random palette mapping)
    colors = {
        "missing_hole": "red",
        "mouse_bite": "orange",
        "open_circuit": "yellow",
        "short_circuit": "blue",
        "spur": "purple",
        "spurious_copper": "cyan"
    }

    for det in detections:
        box = det['box']
        cls = det['class']
        conf = det['confidence']
        color = colors.get(cls, "red")
        
        # Draw rectangle
        draw.rectangle(box, outline=color, width=3)
        
        # Draw label background and text
        label = f"{cls} {conf:.2f}"
        
        if hasattr(font, 'getbbox'):
            bbox = draw.textbbox((0, 0), label, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
        else:
            text_w, text_h = font.getsize(label)
            
        draw.rectangle(
            [box[0], box[1] - text_h, box[0] + text_w, box[1]],
            fill=color
        )
        draw.text((box[0], box[1] - text_h), label, fill="black", font=font)
        
    return img_draw

uploaded_files = st.file_uploader("Choose PCB Images", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)

if uploaded_files:
    if st.button("Detect Defects"):
        with st.spinner("Running Inference via API..."):
            # Prepare files for multipart/form-data
            files_data = []
            for file in uploaded_files:
                files_data.append(('files', (file.name, file.getvalue(), file.type)))
            
            try:
                # Use localhost if testing locally without docker network
                api_endpoint = f"{API_URL}/predict"
                try:
                    response = requests.post(api_endpoint, files=files_data, timeout=30)
                except requests.exceptions.ConnectionError:
                    # Fallback to localhost if API service name fails
                    api_endpoint = "http://localhost:8000/predict"
                    response = requests.post(api_endpoint, files=files_data, timeout=30)
                    
                if response.status_code == 200:
                    data = response.json()
                    st.success(f"Inference complete in {data['inference_time_ms']:.2f} ms")
                    
                    results = data['results']
                    
                    # Display original and processed images side by side
                    for i, (uploaded_file, result) in enumerate(zip(uploaded_files, results)):
                        st.subheader(f"Results for {uploaded_file.name}")
                        
                        col1, col2 = st.columns(2)
                        
                        image = Image.open(uploaded_file).convert("RGB")
                        with col1:
                            st.image(image, caption="Original Image", use_column_width=True)
                            
                        with col2:
                            detections = result['detections']
                            if detections:
                                drawn_image = draw_boxes(image, detections)
                                st.image(drawn_image, caption=f"Detected {len(detections)} defects", use_column_width=True)
                                
                                # Show details in an expander
                                with st.expander("Detection Details"):
                                    for idx, det in enumerate(detections):
                                        st.write(f"{idx+1}. **{det['class']}** (Confidence: {det['confidence']:.2f})")
                            else:
                                st.image(image, caption="No defects detected", use_column_width=True)
                                st.info("No defects found in this image.")
                                
                        st.divider()
                else:
                    st.error(f"API Error: {response.text}")
                    
            except Exception as e:
                st.error(f"Failed to connect to API: {e}")
                st.info("Make sure the FastAPI backend is running.")
