#!/usr/bin/env python3
"""
WebRTC VLM Monitor Server
=========================
Provides REST API for VLM-based 3D print monitoring with Moondream2.

Features:
- WebRTC camera integration
- Moondream2 VLM analysis
- Motion detection for active/idle print detection
- REST API for external integrations
- Web UI for monitoring

Endpoints:
- GET  /          - Serve main UI
- GET  /health    - Health check
- GET  /stream    - MJPEG video stream
- GET  /latest    - Get latest analysis results
- POST /analyze   - Analyze uploaded image
"""

import os
import sys

# Force offline mode to use local model
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import json
import time
import io
import base64
from datetime import datetime
from pathlib import Path
from flask import Flask, jsonify, send_from_directory, Response, request
from flask_cors import CORS
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import requests
import cv2
import numpy as np

print("=" * 70)
print("🖨️  WEBRTC VLM MONITOR SERVER")
print("   Moondream2 Vision Language Model for 3D Print Analysis")
print("=" * 70)

app = Flask(__name__)
CORS(app)

# ============================================================================
# CONFIGURATION - Edit these settings for your setup
# ============================================================================
CONFIG = {
    # WebRTC Camera IP and port
    "WEBRTC_IP": "192.168.201.96:8080",
    
    # Output directories
    "OUTPUT_DIR": "output",
    "REPORTS_DIR": "output/reports",
    
    # Model parameters
    "MAX_NEW_TOKENS": 200,  # Response length (100-500)
    "TEMPERATURE": 0.1,     # Creativity (0.0-1.0, lower = more focused)
}

# Create output directories
Path(CONFIG["OUTPUT_DIR"]).mkdir(exist_ok=True)
Path(CONFIG["REPORTS_DIR"]).mkdir(exist_ok=True)

# ============================================================================
# ANALYSIS PROMPTS - Customize for your needs
# ============================================================================
TOP_DOWN_PROMPTS = {
    "active_printing": """Analyze this 3D printer currently printing. Check for:
1) Any unwanted objects on build plate (tools, old prints, debris) - if found say "REMOVE UNWANTED OBJECTS FROM BUILD PLATE"
2) Layer quality and shifting
3) Extrusion issues (under/over-extrusion, blobs, stringing)
4) Warping or adhesion problems
5) Nozzle dragging or mechanical issues
6) Safety concerns
Describe what you observe.""",

    "idle_inspection": """Examine this completed or paused 3D print. First check:
1) Any unwanted objects on build plate (failed prints, tools, debris, filament scraps) - if ANY found state "REMOVE UNWANTED OBJECTS FROM BUILD PLATE BEFORE NEXT PRINT" and identify them
2) Print quality and surface finish
3) Layer defects (separation, shifting, gaps)
4) Warping, stringing, or bridging issues
5) First layer quality
6) Overall structural integrity
Report all defects observed.""",

    "general_topdown": """Complete inspection of this 3D printer from above. Check:
1) FIRST: Scan for unwanted objects on build plate (old prints, tools, scrapers, debris) - if ANY detected say "WARNING: UNWANTED OBJECTS ON BUILD PLATE - REMOVE BEFORE PRINTING" and list them
2) Printer state (printing/idle/error)
3) Print quality if present
4) Layer quality and defects
5) Bed condition and adhesion
6) Any mechanical or safety issues
Describe all observations."""
}

# ============================================================================
# MODEL LOADING
# ============================================================================
print("\n📦 Loading Moondream2 model...")
print("   This may take 10-30 seconds on first load...")

try:
    model_id = "vikhyatk/moondream2"
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        local_files_only=True
    )
    
    # Move to GPU if available
    if torch.cuda.is_available():
        model = model.to('cuda')
        device = "cuda"
        print(f"   ✅ Model loaded on GPU ({torch.cuda.get_device_name(0)})")
    else:
        device = "cpu"
        print("   ⚠️ Model loaded on CPU (slower inference)")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        local_files_only=True
    )
    
    print("✅ Model ready!\n")
    
except Exception as e:
    print(f"\n❌ Failed to load model: {e}")
    print("\n💡 Make sure you've downloaded the model first:")
    print("   python download_moondream.py")
    sys.exit(1)

# ============================================================================
# GLOBAL STATE
# ============================================================================
latest_result = None
previous_frame = None
is_streaming = False


# ============================================================================
# CAMERA FUNCTIONS
# ============================================================================
def capture_webrtc_frame():
    """Capture a frame from WebRTC stream"""
    try:
        url = f"http://{CONFIG['WEBRTC_IP']}/capture"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            img_array = np.frombuffer(response.content, dtype=np.uint8)
            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            return frame
        return None
    except Exception as e:
        print(f"❌ Capture error: {e}")
        return None


def detect_motion(frame1, frame2, threshold=0.02):
    """Detect motion between two frames"""
    if frame1 is None or frame2 is None:
        return False, 0.0
    
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray1, gray2)
    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    
    total_pixels = thresh.shape[0] * thresh.shape[1]
    changed_pixels = cv2.countNonZero(thresh)
    motion_percentage = (changed_pixels / total_pixels) * 100
    
    return motion_percentage > threshold, motion_percentage


# ============================================================================
# VLM ANALYSIS FUNCTIONS
# ============================================================================
def clean_response(response):
    """Clean up model response to remove prompt echoes"""
    response = response.strip()
    
    # Answer indicators
    answer_indicators = [
        "The 3D print", "The print", "The printer", "This print", "This printer",
        "I see", "I can see", "I observe", "I notice", "Looking at",
        "There is", "There are", "The image shows", "From the image",
        "Based on", "It appears", "It looks", "The build plate",
        "No unwanted", "WARNING:", "REMOVE UNWANTED", "Build plate"
    ]
    
    # Find first answer indicator
    best_start = len(response)
    for indicator in answer_indicators:
        pos = response.find(indicator)
        if pos != -1 and pos < best_start:
            best_start = pos
    
    # Start from answer indicator if found
    if best_start < 500:
        response = response[best_start:]
    
    return response.strip()


def analyze_response(response):
    """Analyze response for issues and determine status"""
    response_lower = response.lower()
    
    # Critical issues
    critical_keywords = ['fire', 'smoke', 'crash', 'crashing', 'failed completely', 'severe', 'dangerous']
    is_critical = any(keyword in response_lower for keyword in critical_keywords)
    
    # Problem indicators
    problem_phrases = [
        'layer shift', 'layers shifted', 'shifting',
        'not adhering', 'poor adhesion', 'not sticking',
        'severe warping', 'badly warped',
        'nozzle is dragging', 'dragging through',
        'tangled filament', 'filament caught',
        'severe stringing', 'excessive stringing',
        'failed print', 'print failed', 'print is failing',
        'under-extruding', 'not extruding',
        'over-extruding', 'too much extrusion',
        'bed leveling issue', 'uneven bed'
    ]
    
    # Positive indicators
    positive_phrases = [
        'printing well', 'looks good', 'appears good', 'quality is good',
        'smooth', 'even layers', 'adhering well', 'sticking well',
        'no visible problems', 'no issues', 'normal', 'fine',
        'relatively good', 'appears to be'
    ]
    
    has_problems = any(phrase in response_lower for phrase in problem_phrases)
    has_positive = any(phrase in response_lower for phrase in positive_phrases)
    
    if is_critical:
        return "CRITICAL", True, 0.95
    elif has_problems and not has_positive:
        return "ANOMALY DETECTED", True, 0.75
    else:
        return "NORMAL", False, 0.85


def analyze_frame(frame, prompt_type=None):
    """Analyze a frame with Moondream2 VLM"""
    global latest_result, previous_frame
    
    # Convert frame to PIL Image
    if isinstance(frame, np.ndarray):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
    else:
        img = frame
    
    # Detect motion if we have a previous frame
    is_moving = False
    motion_pct = 0.0
    if previous_frame is not None and isinstance(frame, np.ndarray):
        is_moving, motion_pct = detect_motion(previous_frame, frame)
    
    # Select prompt based on motion
    if prompt_type:
        selected_prompt = prompt_type
    elif is_moving:
        selected_prompt = "active_printing"
    else:
        selected_prompt = "idle_inspection"
    
    state = "PRINTING" if is_moving else "IDLE"
    
    # Run VLM analysis
    enc_image = model.encode_image(img)
    prompt = TOP_DOWN_PROMPTS.get(selected_prompt, TOP_DOWN_PROMPTS["general_topdown"])
    
    start = time.time()
    response = model.answer_question(
        enc_image,
        prompt,
        tokenizer,
        max_new_tokens=CONFIG["MAX_NEW_TOKENS"],
        temperature=CONFIG["TEMPERATURE"]
    )
    inference_time = (time.time() - start) * 1000  # milliseconds
    
    # Clean and analyze response
    response = clean_response(response)
    status, anomaly, confidence = analyze_response(response)
    
    # Build detections list
    detections = []
    if state == "PRINTING":
        detections.append({"label": "Printer Active", "confidence": 0.95})
    else:
        detections.append({"label": "Printer Idle", "confidence": 0.90})
    
    if anomaly:
        detections.append({"label": "Defect Detected", "confidence": confidence})
    
    # Build result
    result = {
        "timestamp": datetime.now().isoformat(),
        "anomaly": anomaly,
        "confidence": confidence,
        "status": status,
        "detections": detections,
        "labels": [state, status],
        "description": response,
        "inference_time": inference_time,
        "motion_detected": is_moving,
        "motion_percentage": motion_pct,
        "prompt_type": selected_prompt
    }
    
    # Update global state
    latest_result = result
    if isinstance(frame, np.ndarray):
        previous_frame = frame.copy()
    
    # Save report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = Path(CONFIG["REPORTS_DIR"]) / f"print_{timestamp}.json"
    with open(report_path, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"📊 Analysis: {status} | {inference_time:.0f}ms | Motion: {motion_pct:.2f}%")
    
    return result


# ============================================================================
# API ROUTES
# ============================================================================
@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "ok",
        "model": "moondream2",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "camera": CONFIG["WEBRTC_IP"]
    })


@app.route('/stream')
def stream():
    """MJPEG stream from WebRTC camera"""
    def generate():
        while True:
            try:
                url = f"http://{CONFIG['WEBRTC_IP']}/video"
                response = requests.get(url, stream=True, timeout=5)
                
                if response.status_code == 200:
                    for chunk in response.iter_content(chunk_size=1024):
                        if chunk:
                            yield chunk
                else:
                    time.sleep(0.1)
            except Exception as e:
                print(f"Stream error: {e}")
                time.sleep(1)
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/latest')
def latest():
    """Get latest inference results"""
    if latest_result is None:
        return jsonify({
            "timestamp": datetime.now().isoformat(),
            "anomaly": False,
            "confidence": 0.0,
            "status": "No analysis yet",
            "detections": [],
            "labels": [],
            "description": "Waiting for first analysis...",
            "inference_time": 0
        })
    return jsonify(latest_result)


@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze uploaded image or capture from WebRTC"""
    # Check if image was uploaded
    if 'image' in request.files:
        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Read image from upload
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({"error": "Invalid image file"}), 400
        
        # Save captured frame
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        frame_path = Path(CONFIG["OUTPUT_DIR"]) / f"capture_{timestamp}.jpg"
        cv2.imwrite(str(frame_path), frame)
        
        result = analyze_frame(frame)
        return jsonify(result)
    else:
        # Capture from WebRTC camera
        frame = capture_webrtc_frame()
        if frame is None:
            return jsonify({"error": "Failed to capture frame from camera"}), 500
        
        result = analyze_frame(frame)
        return jsonify(result)


@app.route('/')
def index():
    """Serve main UI"""
    return send_from_directory('ui', 'vlm_capture_ui.html')


@app.route('/vlm_integration_ui.html')
def integration_ui():
    """Serve VLM Integration UI"""
    return send_from_directory('ui', 'vlm_integration_ui.html')


@app.route('/webrtc_monitor.html')
def webrtc_ui():
    """Serve WebRTC Monitor UI"""
    return send_from_directory('ui', 'webrtc_monitor.html')


# ============================================================================
# MAIN
# ============================================================================
if __name__ == '__main__':
    print("=" * 70)
    print(f"🚀 Starting server on http://localhost:5000")
    print(f"📹 WebRTC Camera: http://{CONFIG['WEBRTC_IP']}")
    print("=" * 70)
    print("\n📡 Available endpoints:")
    print("   GET  /           - Main UI")
    print("   GET  /health     - Health check")
    print("   GET  /stream     - Video stream")
    print("   GET  /latest     - Latest results")
    print("   POST /analyze    - Analyze image")
    print("\n⚠️  Press Ctrl+C to stop\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
