import streamlit as st
import requests
from PIL import Image, ImageDraw, ImageFont

API_URL = "http://api:8000"

st.set_page_config(
    page_title="VisionGuard Defect Detection",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 VisionGuard PCB Defect Detection")
st.markdown("Upload one or more PCB images to detect industrial manufacturing defects.")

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


def get_dynamic_color_palette(class_list):
    """
    Generates a dynamic, visually distinct color map for any list of class names.
    """
    base_colors = [
        "#FF3838", "#FF9D9A", "#3D01A4", "#A119FF", "#107AB0",
        "#26D836", "#2C99A8", "#FFB21D", "#E31A1C", "#FDBF6F"
    ]
    color_map = {}
    for idx, cls in enumerate(class_list):
        color_map[cls] = base_colors[idx % len(base_colors)]
    return color_map


def fetch_classes_from_api():
    """Fetches model class names dynamically from API endpoint."""
    endpoints = [f"{API_URL}/classes", "http://localhost:8000/classes"]
    for ep in endpoints:
        try:
            resp = requests.get(ep, timeout=3)
            if resp.status_code == 200:
                data = resp.json()
                classes = data.get("classes", {})
                if isinstance(classes, dict):
                    return list(classes.values())
                elif isinstance(classes, list):
                    return classes
        except Exception:
            continue
    # Default fallback class list
    return ['missing_hole', 'mouse_bite', 'open_circuit', 'short_circuit', 'spur', 'spurious_copper']


def draw_boxes(image, detections, color_map):
    img_draw = image.copy()
    draw = ImageDraw.Draw(img_draw)
    
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except IOError:
        font = ImageFont.load_default()
        
    for det in detections:
        box = det['box']
        cls = det['class']
        conf = det['confidence']
        color = color_map.get(cls, "#FF0000")
        
        draw.rectangle(box, outline=color, width=3)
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


classes_list = fetch_classes_from_api()
class_color_map = get_dynamic_color_palette(classes_list)

st.sidebar.header("Detected Defect Classes")
st.sidebar.write(f"Total Model Classes: {len(classes_list)}")
for cls in classes_list:
    st.sidebar.markdown(f"- <span style='color:{class_color_map[cls]}; font-weight:bold;'>■</span> {cls}", unsafe_allow_html=True)

uploaded_files = st.file_uploader("Choose PCB Images", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)

if uploaded_files:
    if st.button("Detect Defects"):
        with st.spinner("Running Inference via API..."):
            files_data = []
            for file in uploaded_files:
                files_data.append(('files', (file.name, file.getvalue(), file.type)))
            
            try:
                api_endpoint = f"{API_URL}/predict"
                try:
                    response = requests.post(api_endpoint, files=files_data, timeout=30)
                except requests.exceptions.ConnectionError:
                    api_endpoint = "http://localhost:8000/predict"
                    response = requests.post(api_endpoint, files=files_data, timeout=30)
                    
                if response.status_code == 200:
                    data = response.json()
                    st.success(f"Inference complete in {data['inference_time_ms']:.2f} ms")
                    
                    results = data['results']
                    for uploaded_file, result in zip(uploaded_files, results):
                        st.subheader(f"Results for {uploaded_file.name}")
                        col1, col2 = st.columns(2)
                        
                        image = Image.open(uploaded_file).convert("RGB")
                        with col1:
                            st.image(image, caption="Original Image", use_column_width=True)
                            
                        with col2:
                            detections = result['detections']
                            if detections:
                                drawn_image = draw_boxes(image, detections, class_color_map)
                                st.image(drawn_image, caption=f"Detected {len(detections)} defects", use_column_width=True)
                                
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
