import os
import logging
from pathlib import Path
from typing import List, NamedTuple

import cv2
import numpy as np
import streamlit as st

# Deep learning framework
from ultralytics import YOLO

from sample_utils.download import download_file

st.set_page_config(
    page_title="Video Detection",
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

# Create temporary folder if doesn't exists
if not os.path.exists('./temp'):
   os.makedirs('./temp')

temp_file_input = "./temp/video_input.mp4"
temp_file_infer = "./temp/video_infer.mp4"

# Processing state
if 'processing_button' in st.session_state and st.session_state.processing_button == True:
    st.session_state.runningInference = True
else:
    st.session_state.runningInference = False

# func to save BytesIO on a drive
def write_bytesio_to_file(filename, bytesio):
    """
    Write the contents of the given BytesIO to a file.
    Creates the file or overwrites the file if it does
    not exist yet. 
    """
    with open(filename, "wb") as outfile:
        # Copy the BytesIO stream to the output file
        outfile.write(bytesio.getbuffer())

from collections import deque

def apply_clahe(image):
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to improve road texture.
    """
    # image is already RGB from the conversion in the loop
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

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
        
        # Sort hazards by hits to prioritize matching stable objects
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
        
        # Add new candidates from remaining detections
        for i, det in enumerate(current_detections):
            if i not in matched_indices:
                # Avoid adding duplicates from overlapping patches (extra NMS check)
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
        
        # Confirmation logic
        for h in self.hazards:
            if not h['counted']:
                # Special cases: Potholes with high hits or stable tracks
                thresh = self.persistence_threshold
                if h['class_id'] == 3: # Potholes
                    thresh = max(2, self.persistence_threshold - 1)
                
                if h['hits'] >= thresh:
                    h['counted'] = True
                    self.total_count += 1
        
        # Cleanup
        self.hazards = [h for h in self.hazards if h['misses'] < 30]
        return self.total_count

def processVideo(video_file, score_threshold, enable_clahe=True, enable_smoothing=True, enable_persistence=True, enable_sahi=False):
    # Tracking states
    persistence_threshold = 3 # Minimum frames to show
    history_len = 5 # Number of frames for box smoothing
    
    # {track_id: count}
    track_persistence = {}
    # {track_id: deque([box1, box2, ...])}
    box_history = {}
    # Initialize Global Damage Tracker for smarter counting
    damage_tracker = GlobalDamageTracker(persistence_threshold=persistence_threshold)
    
    # Write the file into disk
    write_bytesio_to_file(temp_file_input, video_file)
    
    videoCapture = cv2.VideoCapture(temp_file_input)

    # Check the video
    if (videoCapture.isOpened() == False):
        st.error('Error opening the video file')
    else:
        _width = int(videoCapture.get(cv2.CAP_PROP_FRAME_WIDTH))
        _height = int(videoCapture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        _fps = videoCapture.get(cv2.CAP_PROP_FPS)
        _frame_count = int(videoCapture.get(cv2.CAP_PROP_FRAME_COUNT))
        _duration = _frame_count/_fps
        _duration_minutes = int(_duration/60)
        _duration_seconds = int(_duration%60)
        _duration_strings = str(_duration_minutes) + ":" + str(_duration_seconds)

        st.write("Video Duration :", _duration_strings)
        st.write("Width, Height and FPS :", _width, _height, _fps)

        inferenceBarText = "Performing inference on video, please wait."
        inferenceBar = st.progress(0, text=inferenceBarText)

        imageLocation = st.empty()

        # Issue with opencv-python with pip doesn't support h264 codec due to license, so we cant show the mp4 video on the streamlit in the cloud
        # If you can install the opencv through conda using this command, maybe you can render the video for the streamlit
        # $ conda install -c conda-forge opencv
        # fourcc_mp4 = cv2.VideoWriter_fourcc(*'h264')
        fourcc_mp4 = cv2.VideoWriter_fourcc(*'mp4v')
        cv2writer = cv2.VideoWriter(temp_file_infer, fourcc_mp4, _fps, (_width, _height))

        # Read until video is completed
        _frame_counter = 0
        unique_track_ids = set()
        confidences = []
        while(videoCapture.isOpened()):
            ret, frame = videoCapture.read()
            if ret == True:
                
                # Convert color-chanel
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # 1. Apply CLAHE (Contrast Enhancement)
                if enable_clahe:
                    frame = apply_clahe(frame)

                # Perform inference
                _image = np.array(frame)

                image_resized = cv2.resize(_image, (640, 640), interpolation = cv2.INTER_AREA)
                # Use custom tracker for better pothole tracking accuracy
                results = net.track(image_resized, conf=score_threshold, persist=True, tracker="custom_tracker.yaml")
                
                # Save the results
                detections = []
                for result in results:
                    if result.boxes.id is not None:
                        track_ids = result.boxes.id.cpu().numpy().astype(int)
                    else:
                        track_ids = [-1] * len(result.boxes)
                    
                    boxes = result.boxes.cpu().numpy()
                    for i, _box in enumerate(boxes):
                        track_id = track_ids[i]
                        
                        conf = float(_box.conf)
                        
                        # 2. Update Persistence & Smoothing
                        if track_id != -1:
                            # Smarter Persistence: Potholes with high conf need less frames to be confirmed
                            is_pothole = (int(_box.cls) == 3) # "Potholes" is index 3
                            current_persistence_thresh = persistence_threshold
                            if is_pothole and conf > 0.6:
                                current_persistence_thresh = max(1, persistence_threshold - 1)

                            if enable_persistence:
                                track_persistence[track_id] = track_persistence.get(track_id, 0) + 1
                            else:
                                track_persistence[track_id] = current_persistence_thresh
                            
                            # Smoothing history
                            if enable_smoothing:
                                if track_id not in box_history:
                                    box_history[track_id] = deque(maxlen=history_len)
                                box_history[track_id].append(_box.xyxy[0])
                                final_box = np.mean(box_history[track_id], axis=0).astype(int)
                            else:
                                final_box = _box.xyxy[0].astype(int)
                            
                            # Filter by persistence
                            if track_persistence[track_id] >= current_persistence_thresh:
                                unique_track_ids.add(track_id)
                                confidences.append(conf)
                                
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
                            # Fallback for non-tracked detections
                            confidences.append(conf)
                            track_label = CLASSES[int(_box.cls)]
                            detections.append(
                                Detection(
                                    class_id=int(_box.cls),
                                    label=track_label,
                                    score=conf,
                                    box=_box.xyxy[0].astype(int),
                                )
                            )

                # 3. Slicing (SAHI-like) 
                if enable_sahi:
                    h_full, w_full = _image.shape[:2]
                    if w_full > 640 and h_full > 640:
                        patches = [
                            (0, 0, 640, 640), 
                            (0, w_full-640, 640, w_full),
                            (h_full-640, 0, h_full, 640),
                            (h_full-640, w_full-640, h_full, w_full)
                        ]
                        for py1, px1, py2, px2 in patches:
                            patch = _image[py1:py2, px1:px2]
                            patch_results = net.predict(patch, conf=score_threshold, verbose=False)
                            for pr in patch_results:
                                pboxes = pr.boxes.cpu().numpy()
                                for pb in pboxes:
                                    g_box = pb.xyxy[0].copy()
                                    g_box[0] += px1; g_box[2] += px1
                                    g_box[1] += py1; g_box[3] += py1
                                    
                                    # Scale to 640x640 overlay
                                    s_box = g_box.copy()
                                    s_box[0] *= (640 / w_full); s_box[2] *= (640 / w_full)
                                    s_box[1] *= (640 / h_full); s_box[3] *= (640 / h_full)
                                    
                                    detections.append(Detection(
                                        class_id=int(pb.cls),
                                        label=CLASSES[int(pb.cls)] + " (S)",
                                        score=float(pb.conf),
                                        box=s_box.astype(int)
                                    ))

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
                    base_label = CLASSES[d.class_id]
                    counts[base_label] = counts.get(base_label, 0) + 1
                    damage_per_frame_counter += 1
                
                # Use the smart tracker to update total damage count across all sources (Global + Slices)
                total_damage_counter = damage_tracker.update(detections)
                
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
                cv2.putText(annotated_frame, f"Total Video Damage: {total_damage_counter}", (15, 55), 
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
                
                # Progress Info (Left)
                progress_pct = (_frame_counter / _frame_count) * 100
                progress_text = f"ANALYZING: {_frame_counter}/{_frame_count} ({progress_pct:.0f}%)"
                cv2.putText(annotated_frame, progress_text, (15, h - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                
                # Performance & Summary (Right)
                inf_speed = results[0].speed['inference']
                summary_text = f"TOTAL UNIQUE DAMAGE: {total_damage_counter}  |  INF: {inf_speed:.1f}ms"
                tw = cv2.getTextSize(summary_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
                cv2.putText(annotated_frame, summary_text, (w - tw - 15, h - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                # ---------------------------------

                _image_pred = cv2.resize(annotated_frame, (_width, _height), interpolation = cv2.INTER_AREA)

                print(_image_pred.shape)
                
                # Write the image to file
                _out_frame = cv2.cvtColor(_image_pred, cv2.COLOR_RGB2BGR)
                cv2writer.write(_out_frame)
                
                # Display the image
                imageLocation.image(_image_pred)

                _frame_counter = _frame_counter + 1
                inferenceBar.progress(_frame_counter/_frame_count, text=inferenceBarText)
            
            # Break the loop
            else:
                inferenceBar.empty()
                break

        # When everything done, release the video capture object
        videoCapture.release()
        cv2writer.release()

    # Download button for the video
    st.success("Video Processed!")
    
    avg_conf = np.mean(confidences) if confidences else 0.0
    st.write("### Detection Statistics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Unique Damage Count", total_damage_counter)
    m2.metric("Average Confidence", f"{avg_conf:.2%}")
    m3.metric("Model Precision (mAP50)", "69.1%") 
    m4.metric("Model F1-Score", "66.5%")

    col1, col2 = st.columns(2)
    with col1:
        # Also rerun the appplication after download
        with open(temp_file_infer, "rb") as f:
            st.download_button(
                label="Download Prediction Video",
                data=f,
                file_name="RDD_Prediction.mp4",
                mime="video/mp4",
                use_container_width=True
            )
            
    with col2:
        if st.button('Restart Apps', use_container_width=True, type="primary"):
            # Rerun the application
            st.rerun()

st.title("Road Damage Detection - Video")
st.write("Detect the road damage in using Video input. Upload the video and start detecting. This section can be useful for examining and process the recorded videos.")

video_file = st.file_uploader("Upload Video", type=".mp4", disabled=st.session_state.runningInference)
st.caption("There is 1GB limit for video size with .mp4 extension. Resize or cut your video if its bigger than 1GB.")

score_threshold = st.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.05, disabled=st.session_state.runningInference)
st.write("Lower the threshold if there is no damage detected, and increase the threshold if there is false prediction. You can change the threshold before running the inference.")

st.write("### Accuracy Enhancements")
col_e1, col_e2 = st.columns(2)
with col_e1:
    enable_clahe = st.checkbox("Enable CLAHE (Contrast)", value=True, help="Improves visibility in shadows and low contrast.")
    enable_smoothing = st.checkbox("Enable Box Smoothing", value=True, help="Reduces jittering of detection boxes.")
with col_e2:
    enable_persistence = st.checkbox("Enable Persistence Filter", value=True, help="Removes flickering false positives.")
    enable_sahi = st.checkbox("Enable Slicing (SAHI)", value=False, help="Inference on high-res patches. Much slower but detects small damages better.")

if video_file is not None:
    if st.button('Process Video', use_container_width=True, disabled=st.session_state.runningInference, type="secondary", key="processing_button"):
        _warning = "Processing Video " + video_file.name
        st.warning(_warning)
        processVideo(video_file, score_threshold, enable_clahe, enable_smoothing, enable_persistence, enable_sahi)