import os
import logging
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import streamlit as st

# Deep learning framework
from ultralytics import YOLO
from PIL import Image
from io import BytesIO

from sample_utils.download import download_file

st.set_page_config(
    page_title="Image Detection",
    page_icon="📷",
    layout="centered",
    initial_sidebar_state="expanded"
)

HERE = Path(__file__).parent
ROOT = HERE.parent

logger = logging.getLogger(__name__)

MODEL_URL = "https://github.com/oracl4/RoadDamageDetection/raw/main/models/YOLOv8_Small_RDD.pt"  # noqa: E501
MODEL_LOCAL_PATH = ROOT / "./models/YOLOv8_Small_RDD.pt"
download_file(MODEL_URL, MODEL_LOCAL_PATH, expected_size=89569358)

# Session-specific caching
# Load the model
cache_key = "yolov8smallrdd"
if cache_key in st.session_state:
    net = st.session_state[cache_key]
else:
    net = YOLO(MODEL_LOCAL_PATH)
    st.session_state[cache_key] = net

CLASSES = [
    "Longitudinal Crack",
    "Transverse Crack",
    "Alligator Crack",
    "Potholes"
]

class Detection(NamedTuple):
    class_id: int
    label: str
    score: float
    box: np.ndarray

st.title("Road Damage Detection - Image")
st.write("Detect the road damage in using an Image input. Upload the image and start detecting. This section can be useful for examining baseline data.")

image_file = st.file_uploader("Upload Image", type=['png', 'jpg'])

score_threshold = st.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.05)
st.write("Lower the threshold if there is no damage detected, and increase the threshold if there is false prediction.")

if image_file is not None:

    # Load the image
    image = Image.open(image_file).convert("RGB")
    
    col1, col2 = st.columns(2)

    # Perform inference
    _image = np.array(image)
    h_ori = _image.shape[0]
    w_ori = _image.shape[1]

    image_resized = cv2.resize(_image, (640, 640), interpolation = cv2.INTER_AREA)
    results = net.predict(image_resized, conf=score_threshold)
    
    # Save the results
    confidences = []
    for result in results:
        boxes = result.boxes.cpu().numpy()
        detections = []
        for _box in boxes:
            conf = float(_box.conf)
            confidences.append(conf)
            detections.append(
                Detection(
                    class_id=int(_box.cls),
                    label=CLASSES[int(_box.cls)],
                    score=conf,
                    box=_box.xyxy[0].astype(int),
                )
            )

    annotated_frame = image_resized.copy()
    for d in detections:
        x1, y1, x2, y2 = d.box
        if "Pothole" in d.label:
            color = (0, 0, 255)  # Red
        else:
            color = (0, 165, 255)  # Orange
            
        horizon_y = 640 * 0.4
        if y2 <= horizon_y:
            dist_str = ">30m"
        else:
            dist = 5000 / (y2 - horizon_y + 1)
            dist = min(30.0, max(1.0, dist))
            dist_str = f"{dist:.1f}m"
            
        full_label = f"{d.label} {d.score:.2f} | {dist_str}"
        
        overlay_box = annotated_frame.copy()
        cv2.rectangle(overlay_box, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay_box, 0.25, annotated_frame, 0.75, 0, annotated_frame)
        
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
        
        (tw, th), _ = cv2.getTextSize(full_label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        label_y1 = max(0, y1 - th - 5)
        cv2.rectangle(annotated_frame, (x1, label_y1), (x1 + tw + 5, label_y1 + th + 5), color, -1)
        cv2.putText(annotated_frame, full_label, (x1 + 2, label_y1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)    
    # Variable acts as a counter per frame
    damage_per_frame_counter = 0
    
    # Calculate category counts
    counts = {}
    for d in detections:
        counts[d.label] = counts.get(d.label, 0) + 1
        damage_per_frame_counter += 1
        
    total_damage_counter = damage_per_frame_counter
    
    # Create a semi-transparent overlay for text background
    overlay = annotated_frame.copy()
    rect_w = 320
    rect_h = 55 + (len(counts) * 20) if damage_per_frame_counter > 0 else 60
    cv2.rectangle(overlay, (5, 5), (rect_w, rect_h), (0, 0, 0), -1)
    
    # Apply the overlay with transparency
    alpha = 0.5
    cv2.addWeighted(overlay, alpha, annotated_frame, 1 - alpha, 0, annotated_frame)
    
    # Put Text for Current Frame Damage
    cv2.putText(annotated_frame, f"Damage (Per Frame): {damage_per_frame_counter}", (15, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
    # Put Text for Total Accumulated Damage
    cv2.putText(annotated_frame, f"Total Image Damage: {total_damage_counter}", (15, 55), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Put Category Breakdown Text
    y_offset = 80
    for label, count in counts.items():
        text = f"- {label}: {count}"
        cv2.putText(annotated_frame, text, (20, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        y_offset += 20

    # --- SIMPLIFIED BOTTOM OVERLAY ---
    h, w = annotated_frame.shape[:2]
    # Bar background
    cv2.rectangle(annotated_frame, (0, h - 30), (w, h), (20, 20, 20), -1)
    
    # Status (Left)
    cv2.putText(annotated_frame, "IMAGE ANALYSIS COMPLETE", (15, h - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    
    # Performance & Summary (Right)
    inf_speed = results[0].speed['inference']
    summary_text = f"TOTAL DAMAGE: {total_damage_counter}  |  INF: {inf_speed:.1f}ms"
    tw = cv2.getTextSize(summary_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
    cv2.putText(annotated_frame, summary_text, (w - tw - 15, h - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    # ---------------------------------

    _image_pred = cv2.resize(annotated_frame, (w_ori, h_ori), interpolation = cv2.INTER_AREA)

    # Original Image
    with col1:
        st.write("#### Image")
        st.image(_image)
    
    # Predicted Image
    with col2:
        st.write("#### Predictions")
        st.image(_image_pred)
        
        avg_conf = np.mean(confidences) if confidences else 0.0
        st.write("### Detection Statistics")
        m1, m2 = st.columns(2)
        m1.metric("Total Damage Detected", total_damage_counter)
        m2.metric("Average Confidence", f"{avg_conf:.2%}")
        m3, m4 = st.columns(2)
        m3.metric("Model Precision (mAP50)", "69.1%") 
        m4.metric("Model F1-Score", "66.5%")

        # Download predicted image
        buffer = BytesIO()
        _downloadImages = Image.fromarray(_image_pred)
        _downloadImages.save(buffer, format="PNG")
        _downloadImagesByte = buffer.getvalue()

        downloadButton = st.download_button(
            label="Download Prediction Image",
            data=_downloadImagesByte,
            file_name="RDD_Prediction.png",
            mime="image/png"
        )