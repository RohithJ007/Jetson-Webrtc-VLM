#!/usr/bin/env python3
"""
WebRTC Camera Stream Monitor with Moondream VLM
================================================
Alternative monitoring script that receives frames from a web browser
and analyzes them with Moondream2 VLM.

This script works with the webrtc_monitor.html interface.

Usage:
    python webrtc_monitor.py

Then open webrtc_monitor.html in your browser.
"""

import os
import sys

# Force offline mode
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import json
import time
import base64
from datetime import datetime
from pathlib import Path
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from flask import Flask, render_template, request, jsonify, send_from_directory
import io

print("=" * 70)
print("🖨️  WEBRTC 3D PRINT MONITORING - MOONDREAM")
print("=" * 70)

# Configuration
CONFIG = {
    "OUTPUT_DIR": "output",
    "REPORTS_DIR": "output/reports",
    "MAX_NEW_TOKENS": 200,
    "TEMPERATURE": 0.1,
    "MOTION_THRESHOLD": 0.02,
}

# Optimized prompts for top-down view with motion detection
TOP_DOWN_PROMPTS = {
    "active_printing": "Looking from above at this 3D printer that is currently printing. Describe what you see: Is the print head moving smoothly? Is filament being extruded properly? Are the layers being deposited evenly? Check for: layer shifting, stringing, blob formation, nozzle dragging through the print, or any visible defects in the current layer.",
    
    "active_first_layer": "Top-down view of a 3D printer laying down the first layer. Is the filament sticking to the bed properly? Look for: gaps between lines, filament not sticking, warping at corners, uneven extrusion, or bed leveling issues.",
    
    "active_safety": "Top-down view of an active 3D printer. Check for safety issues: Is there smoke or unusual vapor? Is the filament tangled or caught? Is the nozzle crashing into the print? Are there any mechanical problems like belt skipping or wobbling?",
    
    "idle_inspection": "Top-down view of a 3D printer that appears idle or paused. Inspect the print bed: Is there a completed print, partial print, or failed print? Describe the overall quality, surface finish, and any visible defects like warping, layer separation, stringing, or failed supports.",
    
    "idle_quality": "Looking down at a 3D printed object on the printer bed. Assess the print quality: Are the layers smooth and consistent? Check for: surface defects, layer lines, gaps, overhangs, bridging quality, top surface finish, and overall dimensional accuracy.",
    
    "general_topdown": "From a top-down camera angle, analyze this 3D printer. Describe what you see: the printer state (printing or idle), the condition of any print on the bed, and note any issues with print quality, mechanical problems, or safety concerns visible from this angle.",
}

# Create directories
Path(CONFIG["OUTPUT_DIR"]).mkdir(exist_ok=True)
Path(CONFIG["REPORTS_DIR"]).mkdir(exist_ok=True)

print("\n📦 Loading Moondream model (offline)...")
model_id = "vikhyatk/moondream2"

try:
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        local_files_only=True
    )
    
    if torch.cuda.is_available():
        model = model.to('cuda')
        print(f"✅ Model loaded on GPU ({torch.cuda.get_device_name(0)})\n")
    else:
        print("⚠️ Model loaded on CPU (slower)\n")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        local_files_only=True
    )
except Exception as e:
    print(f"\n❌ Failed to load model: {e}")
    print("   Run 'python download_moondream.py' first")
    sys.exit(1)

# Flask app
app = Flask(__name__)

# Store previous frame for motion detection
previous_image = None
analysis_count = 0


def analyze_frame(image, prompt_type="general_topdown"):
    """Analyze frame with moondream"""
    global analysis_count
    analysis_count += 1
    
    enc_image = model.encode_image(image)
    prompt = TOP_DOWN_PROMPTS.get(prompt_type, TOP_DOWN_PROMPTS["general_topdown"])
    
    start = time.time()
    response = model.answer_question(
        enc_image,
        prompt,
        tokenizer,
        max_new_tokens=CONFIG["MAX_NEW_TOKENS"],
        temperature=CONFIG["TEMPERATURE"]
    )
    inference_time = time.time() - start
    
    # Analyze response
    response_lower = response.lower()
    problem_keywords = ['problem', 'issue', 'defect', 'error', 'fail', 'bad', 'poor', 
                       'warping', 'shifting', 'stringing', 'adhesion', 'tangled', 
                       'smoke', 'fire', 'crash']
    
    has_problems = any(keyword in response_lower for keyword in problem_keywords)
    
    critical_keywords = ['fire', 'smoke', 'crash', 'fail', 'critical', 'dangerous']
    is_critical = any(keyword in response_lower for keyword in critical_keywords)
    
    if is_critical:
        status = "CRITICAL"
        print_ok = False
    elif has_problems:
        status = "PROBLEMS_DETECTED"
        print_ok = False
    else:
        status = "OK"
        print_ok = True
    
    result = {
        "timestamp": datetime.now().isoformat(),
        "print_is_ok": print_ok,
        "status": status,
        "description": response,
        "inference_time": inference_time,
        "prompt_type": prompt_type,
        "analysis_number": analysis_count
    }
    
    return result


@app.route('/')
def index():
    return send_from_directory('ui', 'webrtc_monitor.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    """Receive frame from frontend and analyze"""
    global previous_image
    
    try:
        data = request.json
        image_data = data.get('image')
        prompt_type = data.get('prompt_type', 'general_topdown')
        
        # Decode base64 image
        image_data = image_data.split(',')[1]  # Remove data:image/jpeg;base64,
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Save image
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        image_path = Path(CONFIG["OUTPUT_DIR"]) / f"print_{timestamp}.jpg"
        image.save(image_path)
        
        print(f"\n{'=' * 70}")
        print(f"🔍 ANALYSIS #{analysis_count + 1} - {datetime.now().strftime('%H:%M:%S')}")
        print(f"{'=' * 70}")
        print(f"📸 Captured: {image_path.name}")
        print(f"🎯 Prompt Type: {prompt_type}")
        
        # Analyze
        print("🔍 Analyzing...")
        result = analyze_frame(image, prompt_type)
        
        # Save report
        report_path = Path(CONFIG["REPORTS_DIR"]) / f"print_{timestamp}.json"
        with open(report_path, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"⏱️  Analysis time: {result['inference_time']:.2f}s")
        print(f"📊 Status: {result['status']}")
        print(f"📝 {result['description'][:200]}...")
        print(f"💾 Report saved: {report_path.name}")
        
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    print("=" * 70)
    print("🚀 Starting WebRTC Monitor Server")
    print("=" * 70)
    print("📡 Server: http://localhost:5000")
    print("🎥 Open webrtc_monitor.html or go to http://localhost:5000")
    print("=" * 70)
    print("\n⚠️  Press Ctrl+C to stop\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False)
