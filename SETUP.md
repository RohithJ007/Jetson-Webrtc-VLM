# WebRTC VLM Setup Guide

Complete setup instructions for the WebRTC VLM 3D Print Monitoring System.

## 📋 Prerequisites

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | NVIDIA 4GB VRAM | NVIDIA 6GB+ VRAM |
| RAM | 8GB | 16GB |
| Storage | 10GB free | 20GB free (SSD) |
| Camera | Any USB/IP camera | WebRTC-enabled camera |

### Software Requirements

- Python 3.8 or higher
- CUDA 11.x or 12.x (for GPU acceleration)
- NVIDIA drivers (latest recommended)

## 🔧 Installation Steps

### Step 1: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install CUDA (if not installed)

#### Windows
1. Download CUDA Toolkit from [NVIDIA](https://developer.nvidia.com/cuda-downloads)
2. Run installer, select "Custom" and ensure CUDA is selected
3. Restart computer

#### Linux
```bash
# Ubuntu/Debian
sudo apt update
sudo apt install nvidia-cuda-toolkit
```

### Step 3: Install PyTorch with CUDA

```bash
# For CUDA 12.x
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# For CUDA 11.x
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Step 4: Install Other Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Download Moondream2 Model

```bash
python download_moondream.py
```

This will:
1. Check system requirements
2. Download the Moondream2 tokenizer (~50MB)
3. Download the Moondream2 model weights (~4GB)
4. Verify the installation with a test inference

**Expected time**: 5-15 minutes depending on internet speed.

### Step 6: Test Installation

```bash
# Test that CUDA is working
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Test model loading
python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

print('Loading model...')
model = AutoModelForCausalLM.from_pretrained(
    'vikhyatk/moondream2',
    trust_remote_code=True,
    torch_dtype=torch.float16,
    local_files_only=True
)
print('✅ Model loaded successfully!')
"
```

## 📹 Camera Setup

### Option 1: IP Webcam (Android Phone)

1. Install "IP Webcam" from Google Play Store
2. Open app and tap "Start server"
3. Note the IP address shown (e.g., `192.168.1.100:8080`)
4. Update `CONFIG["WEBRTC_IP"]` in `webrtc_vlm_server.py`

### Option 2: Jetson with Camera

1. Connect camera to Jetson (USB or CSI)
2. Run camera-webrtc-server on Jetson
3. Note Jetson's IP address
4. Update config to point to Jetson

### Option 3: Local USB Camera

The system can also work with local USB cameras via the web UI. The HTML interfaces support both WebRTC remote cameras and local USB cameras through the browser's `getUserMedia` API.

## 🚀 Running the System

### Start the VLM Server

```bash
python webrtc_vlm_server.py
```

You should see:
```
======================================================================
🖨️  WEBRTC VLM MONITOR SERVER
======================================================================

📦 Loading Moondream model...
✅ Model loaded on GPU

🚀 Starting server on http://localhost:5000
📹 WebRTC Camera: http://192.168.201.96:8080
🌐 UI: http://localhost:5000

⚠️  Press Ctrl+C to stop
```

### Access the Web Interface

Open your browser to:
- **Main UI**: http://localhost:5000
- **Integration UI**: http://localhost:5000/vlm_integration_ui.html

### API Testing

```bash
# Test health endpoint
curl http://localhost:5000/health

# Get latest analysis
curl http://localhost:5000/latest

# Analyze an image
curl -X POST -F "image=@test_image.jpg" http://localhost:5000/analyze
```

## ⚙️ Configuration Options

### Server Configuration

Edit `webrtc_vlm_server.py`:

```python
CONFIG = {
    # Camera IP address and port
    "WEBRTC_IP": "192.168.201.96:8080",
    
    # Output directories
    "OUTPUT_DIR": "output",
    "REPORTS_DIR": "output/reports",
    
    # Model parameters
    "MAX_NEW_TOKENS": 200,  # Response length (100-500)
    "TEMPERATURE": 0.1,     # Creativity (0.0-1.0, lower = focused)
}
```

### Analysis Prompts

The system uses different prompts for different scenarios:

| Prompt Type | Use Case |
|-------------|----------|
| `active_printing` | When motion is detected (printer is active) |
| `idle_inspection` | When no motion (print may be complete) |
| `general_topdown` | General purpose analysis |

You can customize prompts in the `TOP_DOWN_PROMPTS` dictionary.

## 🔍 Understanding Results

### Status Values

| Status | Meaning |
|--------|---------|
| `NORMAL` | Print looks good, no issues detected |
| `ANOMALY DETECTED` | Some issues found, review recommended |
| `CRITICAL` | Serious issues, immediate action needed |

### Confidence Scores

- **0.80-1.00**: High confidence in assessment
- **0.60-0.79**: Medium confidence, may need human review
- **0.00-0.59**: Low confidence, check manually

## 🛠️ Troubleshooting

### "CUDA out of memory"

```bash
# Check GPU memory
nvidia-smi

# Solutions:
# 1. Close other GPU applications
# 2. Reduce MAX_NEW_TOKENS
# 3. Restart the server to clear memory
```

### "Model not found" Error

```bash
# Re-download the model
python download_moondream.py

# Or force fresh download
rm -rf ~/.cache/huggingface/hub/models--vikhyatk--moondream2
python download_moondream.py
```

### Camera Connection Failed

1. **Check network connectivity**:
   ```bash
   ping 192.168.201.96
   ```

2. **Test camera endpoint**:
   ```bash
   curl http://192.168.201.96:8080/capture -o test.jpg
   ```

3. **Verify firewall settings** allow port 8080

### Slow Inference

1. **Enable GPU max performance** (for Jetson):
   ```bash
   sudo nvpmodel -m 0
   sudo jetson_clocks
   ```

2. **Check GPU utilization**:
   ```bash
   nvidia-smi -l 1
   ```

3. **Ensure model is on GPU** (not CPU)

## 📊 Performance Tips

### For Faster Inference

- Use lower `MAX_NEW_TOKENS` (e.g., 100 instead of 200)
- Reduce image size before analysis
- Use FP16 precision (default)

### For Better Accuracy

- Use higher `MAX_NEW_TOKENS` (e.g., 300-500)
- Lower `TEMPERATURE` (e.g., 0.05)
- Ensure good lighting and camera angle

### For Continuous Monitoring

- Set appropriate interval (15-60 seconds)
- Enable motion detection to skip static frames
- Save reports for later review

## 📝 Next Steps

After setup is complete:

1. **Test with a sample image** before live monitoring
2. **Adjust camera position** for optimal view of print bed
3. **Customize prompts** for your specific printer/prints
4. **Set up alerts** for critical issues (optional)

For more information, see the main [README.md](README.md).
