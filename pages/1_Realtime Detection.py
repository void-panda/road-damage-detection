import logging
import queue
from pathlib import Path
from typing import List, NamedTuple

import av
import cv2
import time
import numpy as np
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer
from collections import deque

def apply_clahe(image):
    """
    Apply CLAHE to improve road texture contrast.
    Input image is expected to be in BGR format.
    Returns RGB image.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    # Convert back to RGB for streamlit/YOLO
    return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

# Deep learning framework
from ultralytics import YOLO

def calculate_iou(box1, box2):
    """Calculate Intersection Over Union between two boxes [x1, y1, x2, y2]."""
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])
    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    box1Area = (box1[2] - box1[0] + 1) * (box1[3] - box1[1] + 1)
    box2Area = (box2[2] - box2[0] + 1) * (box2[3] - box2[1] + 1)
    return interArea / float(box1Area + box2Area - interArea + 1e-6)

class GlobalDamageTracker:
    """A smarter tracker to unify and count damages across various detection sources."""
    def __init__(self, iou_threshold=0.3, persistence_threshold=3):
        self.iou_threshold = iou_threshold
        self.persistence_threshold = persistence_threshold
        self.hazards = [] # list of dicts
        self.total_count = 0

    def update(self, current_detections):
        matched_indices = set()
        self.hazards.sort(key=lambda x: x['hits'], reverse=True)

        for hazard in self.hazards:
            best_iou = 0
            best_idx = -1
            for i, det in enumerate(current_detections):
                if i in matched_indices: continue
                if det.class_id != hazard['class_id']: continue
                
                iou = calculate_iou(hazard['box'], det.box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i
            
            if best_iou > self.iou_threshold:
                hazard['box'] = current_detections[best_idx].box
                hazard['hits'] += 1
                hazard['misses'] = 0
                matched_indices.add(best_idx)
            else:
                hazard['misses'] += 1
        
        for i, det in enumerate(current_detections):
            if i not in matched_indices:
                is_duplicate = False
                for h in self.hazards:
                    if det.class_id == h['class_id'] and calculate_iou(det.box, h['box']) > 0.7:
                        is_duplicate = True
                        break
                if not is_duplicate:
                    self.hazards.append({
                        'box': det.box,
                        'class_id': det.class_id,
                        'hits': 1,
                        'misses': 0,
                        'counted': False
                    })
        
        for h in self.hazards:
            if not h['counted']:
                thresh = self.persistence_threshold
                if h['class_id'] == 3: # Potholes
                    thresh = max(2, self.persistence_threshold - 1)
                
                if h['hits'] >= thresh:
                    h['counted'] = True
                    self.total_count += 1
        
        self.hazards = [h for h in self.hazards if h['misses'] < 30]
        return self.total_count

from sample_utils.download import download_file
from sample_utils.get_STUNServer import getSTUNServer

st.set_page_config(
    page_title="Realtime Detection",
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

# STUN Server
STUN_STRING = "stun:" + str(getSTUNServer())
STUN_SERVER = [{"urls": [STUN_STRING]}]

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

st.title("Road Damage Detection - Realtime")

st.write("Detect the road damage in realtime using USB Webcam. This can be useful for on-site monitoring with personel on the ground. Select the video input device and start the inference.")

# NOTE: The callback will be called in another thread,
#       so use a queue here for thread-safety to pass the data
#       from inside to outside the callback.
# TODO: A general-purpose shared state object may be more useful.
result_queue: "queue.Queue[List[Detection]]" = queue.Queue()

def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
    # Initialize stateful variables on first run
    if not hasattr(video_frame_callback, "unique_track_ids"):
        video_frame_callback.unique_track_ids = set()
        video_frame_callback.track_persistence = {}
        video_frame_callback.box_history = {}
        video_frame_callback.prev_time = time.time()
        video_frame_callback.fps = 0
        video_frame_callback.damage_tracker = GlobalDamageTracker(persistence_threshold=3)
        video_frame_callback.total_damage_counter = 0

    # Calculate FPS
    curr_time = time.time()
    diff = curr_time - video_frame_callback.prev_time
    video_frame_callback.fps = 1 / diff if diff > 0 else 0
    video_frame_callback.prev_time = curr_time

    image = frame.to_ndarray(format="bgr24")
    h_ori, w_ori = image.shape[:2]

    # Pre-processing settings (read from closure/session logic if possible, 
    # but for callback we use defaults or global-ish state)
    # Since we can't easily sync UI to this thread, we'll use reasonable defaults 
    # or check a global dictionary if we implement one.
    
    # 1. Apply CLAHE
    do_clahe = getattr(video_frame_callback, "enable_clahe", True)
    if do_clahe:
        image_processed = apply_clahe(image) # Returns RGB
    else:
        image_processed = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image_resized = cv2.resize(image_processed, (640, 640), interpolation = cv2.INTER_AREA)
    
    # 2. Use Custom Tracker
    results = net.track(image_resized, conf=score_threshold, persist=True, tracker="custom_tracker.yaml")
    
    # Save the results on the queue
    detections = []
    persistence_threshold = 3
    history_len = 5

    for result in results:
        if result.boxes.id is not None:
            track_ids = result.boxes.id.cpu().numpy().astype(int)
        else:
            track_ids = [-1] * len(result.boxes)
            
        boxes = result.boxes.cpu().numpy()
        for i, _box in enumerate(boxes):
            track_id = track_ids[i]
            conf = float(_box.conf)
            
            if track_id != -1:
                # Smarter Persistence for Potholes
                is_pothole = (int(_box.cls) == 3)
                current_persistence_thresh = persistence_threshold
                if is_pothole and conf > 0.6:
                    current_persistence_thresh = max(1, persistence_threshold - 1)

                do_persistence = getattr(video_frame_callback, "enable_persistence", True)
                if do_persistence:
                    video_frame_callback.track_persistence[track_id] = video_frame_callback.track_persistence.get(track_id, 0) + 1
                else:
                    video_frame_callback.track_persistence[track_id] = current_persistence_thresh

                # Box Smoothing
                do_smoothing = getattr(video_frame_callback, "enable_smoothing", True)
                if do_smoothing:
                    if track_id not in video_frame_callback.box_history:
                        video_frame_callback.box_history[track_id] = deque(maxlen=history_len)
                    video_frame_callback.box_history[track_id].append(_box.xyxy[0])
                    final_box = np.mean(video_frame_callback.box_history[track_id], axis=0).astype(int)
                else:
                    final_box = _box.xyxy[0].astype(int)
                
                if video_frame_callback.track_persistence[track_id] >= current_persistence_thresh:
                    video_frame_callback.unique_track_ids.add(track_id)
                    
                    track_label = f"{CLASSES[int(_box.cls)]} #{track_id}"
                    detections.append(
                        Detection(
                            class_id=int(_box.cls),
                            label=track_label,
                            score=conf,
                            box=final_box,
                        )
                    )
            else:
                # Untracked
                detections.append(
                    Detection(
                        class_id=int(_box.cls),
                        label=CLASSES[int(_box.cls)],
                        score=conf,
                        box=_box.xyxy[0].astype(int),
                    )
                )

    result_queue.put(detections)

    annotated_frame = cv2.cvtColor(image_resized, cv2.COLOR_RGB2BGR) # Back to BGR for drawing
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
    damage_per_frame_counter = len(detections)
    
    # Calculate category counts
    counts = {}
    for d in detections:
        base_label = CLASSES[d.class_id]
        counts[base_label] = counts.get(base_label, 0) + 1
        
    # Unified counter using Smart Tracker
    video_frame_callback.total_damage_counter = video_frame_callback.damage_tracker.update(detections)
    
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
    cv2.putText(annotated_frame, f"Total Unique Damage: {video_frame_callback.total_damage_counter}", (15, 55), 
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
    cv2.putText(annotated_frame, "STATUS: REALTIME", (15, h - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    
    # Performance & Summary (Right)
    inf_speed = results[0].speed['inference']
    fps = video_frame_callback.fps
    summary_text = f"TOTAL UNIQUE: {video_frame_callback.total_damage_counter}  |  FPS: {fps:.1f}  |  INF: {inf_speed:.1f}ms"
    tw = cv2.getTextSize(summary_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
    cv2.putText(annotated_frame, summary_text, (w - tw - 15, h - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    # ---------------------------------

    _image = cv2.resize(annotated_frame, (w_ori, h_ori), interpolation = cv2.INTER_AREA)

    return av.VideoFrame.from_ndarray(_image, format="bgr24")

webrtc_ctx = webrtc_streamer(
    key="road-damage-detection",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration={"iceServers": STUN_SERVER},
    video_frame_callback=video_frame_callback,
    media_stream_constraints={
        "video": {
            "width": {"ideal": 1280, "min": 800},
        },
        "audio": False
    },
    async_processing=True,
)

score_threshold = st.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.05)

st.write("Lower the threshold if there is no damage detected, and increase the threshold if there is false prediction.")

st.write("### Accuracy Enhancements")
col_e1, col_e2 = st.columns(2)
with col_e1:
    enable_clahe = st.checkbox("Enable CLAHE (Contrast)", value=True, help="Improves visibility in shadows and low contrast.")
    enable_smoothing = st.checkbox("Enable Box Smoothing", value=True, help="Reduces jittering of detection boxes.")
with col_e2:
    enable_persistence = st.checkbox("Enable Persistence Filter", value=True, help="Removes flickering false positives.")

# Pass settings to callback
video_frame_callback.enable_clahe = enable_clahe
video_frame_callback.enable_smoothing = enable_smoothing
video_frame_callback.enable_persistence = enable_persistence

st.divider()

if st.checkbox("Show Predictions Table", value=False):
    if webrtc_ctx.state.playing:
        labels_placeholder = st.empty()
        while True:
            result = result_queue.get()
            labels_placeholder.table(result)