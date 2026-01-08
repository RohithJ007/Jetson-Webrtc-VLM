# WebRTC VLM 3D Print Monitoring System

A complete system for monitoring 3D prints using WebRTC camera streaming and Vision Language Models (VLM), specifically optimized for the Moondream2 model.

## 📁 Folder Structure

```
webrtc_vlm/
├── README.md                    # This file
├── SETUP.md                     # Detailed setup instructions
├── requirements.txt             # Python dependencies
├── download_moondream.py        # Script to download Moondream2 model
├── webrtc_vlm_server.py         # Main VLM server with REST API
├── webrtc_monitor.py            # Alternative WebRTC monitor
├── ui/
│   ├── vlm_capture_ui.html      # Frame capture & analysis UI
│   ├── vlm_integration_ui.html  # Integration testing UI
│   └── webrtc_monitor.html      # Full monitoring dashboard
└── output/                      # Captured frames and reports
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Moondream2 Model

```bash
python download_moondream.py
```

This downloads the ~4GB Moondream2 model (5-15 minutes depending on internet speed).

### 3. Start the VLM Server

```bash
python webrtc_vlm_server.py
```

### 4. Open the Web UI

Navigate to `http://localhost:5000` in your browser.

## 📹 WebRTC Camera Setup

The system expects a WebRTC camera stream. Default configuration:
- **Camera IP**: `192.168.201.96:8080`
- **Endpoints**: `/offer` (WebRTC signaling), `/capture` (snapshot)

### Supported Camera Sources

1. **IP Camera with WebRTC** - Any camera with WebRTC streaming
2. **Jetson with camera** - Using Jetson's camera-webrtc-server
3. **Phone as webcam** - Using apps like IP Webcam (Android) or similar

## 🤖 About Moondream2

Moondream2 is the recommended VLM for this system because:

| Feature | Moondream2 |
|---------|------------|
| Size | ~4 GB |
| VRAM Required | 2.5-3 GB |
| Inference Speed | 1-2 seconds |
| Quality | Excellent for 3D print analysis |
| GPU Support | CUDA (NVIDIA) |

### Why Moondream2?

- ✅ **Fast**: 1-2 second inference time
- ✅ **Lightweight**: Only 4GB, works on modest GPUs
- ✅ **Accurate**: Good at detecting 3D printing defects
- ✅ **Edge-ready**: Works on Jetson Orin Nano 4GB/8GB
- ✅ **Simple API**: Easy to integrate

## 🔍 Analysis Types

The system can detect various 3D printing issues:

### Active Printing Analysis
- Layer shifting
- Extrusion issues (under/over-extrusion)
- Stringing and blobs
- Nozzle dragging
- Warping during print

### Idle/Completed Print Inspection
- Surface quality
- Layer adhesion
- Warping and curling
- Support structure issues
- First layer quality

### Safety Checks
- Unwanted objects on build plate
- Smoke or fire detection
- Mechanical issues
- Filament tangles

## 🌐 API Endpoints

The VLM server provides these REST endpoints:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Serve main UI |
| `/health` | GET | Health check and model status |
| `/stream` | GET | MJPEG video stream |
| `/latest` | GET | Get latest analysis results |
| `/analyze` | POST | Analyze uploaded image |

### Example API Usage

```python
import requests

# Health check
response = requests.get('http://localhost:5000/health')
print(response.json())
# {"status": "ok", "model": "moondream2", "device": "cuda"}

# Analyze an image
with open('print_photo.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:5000/analyze',
        files={'image': f}
    )
print(response.json())
```

## ⚙️ Configuration

Edit the `CONFIG` section in `webrtc_vlm_server.py`:

```python
CONFIG = {
    "WEBRTC_IP": "192.168.201.96:8080",  # Your camera IP
    "OUTPUT_DIR": "output",               # Where to save captures
    "REPORTS_DIR": "output/reports",      # Where to save analysis JSON
    "MAX_NEW_TOKENS": 200,                # Model response length
    "TEMPERATURE": 0.1,                   # Model creativity (lower = focused)
}
```

## 🖥️ System Requirements

### Minimum Requirements
- Python 3.8+
- NVIDIA GPU with 4GB+ VRAM
- CUDA 11.x or 12.x
- 8GB RAM
- 10GB free disk space

### Recommended Setup
- NVIDIA GPU with 6GB+ VRAM (RTX 2060 or better)
- CUDA 12.x
- 16GB RAM
- SSD storage

### Jetson Support
- Jetson Orin Nano 8GB (recommended)
- Jetson Orin Nano 4GB (works with optimizations)
- JetPack 5.x or 6.x

## 📊 Output Format

Analysis results are returned as JSON:

```json
{
    "timestamp": "2026-01-08T15:30:00.000Z",
    "anomaly": false,
    "confidence": 0.85,
    "status": "NORMAL",
    "detections": [
        {"label": "Printer Active", "confidence": 0.95}
    ],
    "labels": ["PRINTING", "NORMAL"],
    "description": "The 3D print is progressing normally with even layers...",
    "inference_time": 1250,
    "motion_detected": true,
    "motion_percentage": 2.5
}
```

## 🛠️ Troubleshooting

### Model Not Loading
```bash
# Ensure model is downloaded
python download_moondream.py

# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"
```

### Camera Connection Issues
1. Verify camera IP is reachable: `ping 192.168.201.96`
2. Test camera in browser: `http://192.168.201.96:8080`
3. Check firewall settings

### Out of Memory
- Close other GPU applications
- Reduce `MAX_NEW_TOKENS` in config
- Use a smaller batch size

## 📝 License

MIT License - See main project LICENSE file.

## 🔗 Related Documentation

- [Moondream2 on HuggingFace](https://huggingface.co/vikhyatk/moondream2)
- [WebRTC Documentation](https://webrtc.org/)
- [PyTorch CUDA Setup](https://pytorch.org/get-started/locally/)
