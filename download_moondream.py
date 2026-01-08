#!/usr/bin/env python3
"""
Download Moondream2 Model for VLM 3D Print Monitoring
======================================================

Moondream2 is a compact Vision Language Model perfect for 3D print monitoring.
This script downloads and verifies the model.

Features:
- ~4 GB download size
- ~2.5 GB VRAM required
- 1-2 second inference time
- Excellent for defect detection
"""
import os
import sys
import subprocess
from pathlib import Path

print("=" * 70)
print("🤖 MOONDREAM2 MODEL DOWNLOADER")
print("   For WebRTC VLM 3D Print Monitoring")
print("=" * 70)

# Model information
MODEL_INFO = {
    "name": "Moondream2",
    "model_id": "vikhyatk/moondream2",
    "size_gb": 4,
    "vram_gb": 2.5,
    "quality": "Excellent",
    "speed": "Fast (1-2s per frame)",
    "description": "Compact VLM optimized for edge devices and fast inference"
}

print("\n📋 Model Information:")
print("-" * 70)
print(f"  Model ID:      {MODEL_INFO['model_id']}")
print(f"  Size:          ~{MODEL_INFO['size_gb']} GB")
print(f"  VRAM Required: ~{MODEL_INFO['vram_gb']} GB")
print(f"  Quality:       {MODEL_INFO['quality']}")
print(f"  Speed:         {MODEL_INFO['speed']}")
print("-" * 70)

print("\n💡 Why Moondream2?")
print("   ✅ Small size (~4 GB) - fits on modest GPUs")
print("   ✅ Fast inference (1-2 seconds per frame)")
print("   ✅ Low VRAM usage (~2.5 GB)")
print("   ✅ Excellent quality for 3D print analysis")
print("   ✅ Simple API - easy to use")
print("   ✅ Works on edge devices (Jetson, etc.)")


def check_system():
    """Check system requirements"""
    print("\n📊 Checking System Requirements...")
    
    # Check Python version
    py_version = sys.version_info
    print(f"   Python: {py_version.major}.{py_version.minor}.{py_version.micro}", end=" ")
    if py_version >= (3, 8):
        print("✅")
    else:
        print("⚠️ (3.8+ recommended)")
    
    # Check disk space
    try:
        import shutil
        cache_dir = Path.home() / ".cache"
        cache_dir.mkdir(exist_ok=True)
        total, used, free = shutil.disk_usage(cache_dir)
        free_gb = free / (1024**3)
        print(f"   Free Disk: {free_gb:.1f} GB", end=" ")
        
        if free_gb < MODEL_INFO['size_gb'] + 2:
            print(f"⚠️ (Need {MODEL_INFO['size_gb'] + 2} GB)")
            response = input("\n   Continue anyway? (y/n): ").strip().lower()
            if response != 'y':
                print("   Cancelled.")
                sys.exit(1)
        else:
            print("✅")
    except Exception as e:
        print(f"   Disk check failed: {e}")
    
    # Check CUDA
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        print(f"   CUDA Available: {cuda_available}", end=" ")
        if cuda_available:
            device_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"✅ ({device_name}, {vram:.1f} GB)")
        else:
            print("⚠️ (Will use CPU - slower)")
    except ImportError:
        print("   PyTorch not installed yet")
    
    return True


def install_dependencies():
    """Install required packages"""
    print("\n📦 Checking Dependencies...")
    
    packages = {
        "torch": "PyTorch",
        "transformers": "Transformers",
        "pillow": "Pillow (PIL)"
    }
    
    for pkg, name in packages.items():
        try:
            __import__(pkg.replace('-', '_'))
            print(f"   {name}: ✅ Installed")
        except ImportError:
            print(f"   {name}: Installing...")
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", pkg],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE
                )
                print(f"   {name}: ✅ Installed")
            except Exception as e:
                print(f"   {name}: ❌ Failed - {e}")
                print(f"\n   Please install manually: pip install {pkg}")


def download_model():
    """Download Moondream2 model"""
    print("\n" + "=" * 70)
    print(f"📥 Downloading {MODEL_INFO['name']}")
    print("=" * 70)
    print(f"\n   Model: {MODEL_INFO['model_id']}")
    print(f"   Size:  ~{MODEL_INFO['size_gb']} GB")
    print("\n⏳ This will take 5-15 minutes depending on your internet speed...")
    print("   (The model is cached in ~/.cache/huggingface/hub/)")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        
        model_id = MODEL_INFO['model_id']
        
        # Download tokenizer
        print("\n   📝 Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True
        )
        print("   ✅ Tokenizer ready")
        
        # Download model
        print("\n   🧠 Downloading model weights...")
        print("   (This is the large download - ~4 GB)")
        
        # Determine dtype based on CUDA availability
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None
        )
        print("   ✅ Model downloaded")
        
        return model, tokenizer
        
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        print("\n💡 Troubleshooting:")
        print("   1. Check internet connection")
        print("   2. Check free disk space: need ~6 GB")
        print("   3. Try again or check Hugging Face status")
        return None, None


def verify_model(model, tokenizer):
    """Verify model works with a test inference"""
    print("\n" + "=" * 70)
    print("🧪 Verifying Model...")
    print("=" * 70)
    
    try:
        import torch
        from PIL import Image
        import numpy as np
        import time
        
        # Create test image (solid gray)
        print("\n   Creating test image...")
        test_img = Image.fromarray(
            np.full((480, 640, 3), 128, dtype=np.uint8)
        )
        
        # Test inference
        print("   Running test inference...")
        start = time.time()
        
        enc_image = model.encode_image(test_img)
        response = model.answer_question(
            enc_image,
            "Describe what you see in this image.",
            tokenizer,
            max_new_tokens=50
        )
        
        inference_time = time.time() - start
        print(f"   ✅ Inference completed in {inference_time:.2f}s")
        print(f"   📝 Response: {response[:100]}...")
        
        # Performance assessment
        if inference_time < 3:
            print("\n   🚀 Excellent! Fast inference detected")
        elif inference_time < 5:
            print("\n   ✅ Good inference speed")
        else:
            print("\n   ⚠️ Inference is slower than expected")
            if torch.cuda.is_available():
                print("   💡 Try running with GPU max performance:")
                print("      nvidia-smi -pm 1")
        
        return True
        
    except Exception as e:
        print(f"\n   ❌ Verification failed: {e}")
        return False


def show_model_location():
    """Show where the model is stored"""
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    model_id = MODEL_INFO['model_id'].replace('/', '--')
    
    model_dirs = list(cache_dir.glob(f"models--{model_id}*"))
    
    if model_dirs:
        model_dir = model_dirs[0]
        # Calculate size
        try:
            total_size = sum(f.stat().st_size for f in model_dir.rglob('*') if f.is_file())
            size_gb = total_size / (1024**3)
            print(f"\n   📁 Model Location: {model_dir}")
            print(f"   💾 Disk Space Used: {size_gb:.2f} GB")
        except:
            print(f"\n   📁 Model Location: {model_dir}")


def main():
    """Main download process"""
    
    # Check if already downloaded
    try:
        from transformers import AutoModelForCausalLM
        import torch
        
        print("\n🔍 Checking for existing model...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_INFO['model_id'],
            trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            local_files_only=True
        )
        print("   ✅ Model already downloaded!")
        show_model_location()
        
        response = input("\n   Re-download anyway? (y/n): ").strip().lower()
        if response != 'y':
            print("\n✅ Using existing model. Ready to use!")
            print_next_steps()
            return
            
    except Exception:
        pass  # Model not found, proceed with download
    
    # Ask to proceed
    response = input("\nDownload Moondream2 now? (y/n): ").strip().lower()
    if response != 'y':
        print("Cancelled")
        sys.exit(0)
    
    # Run checks and download
    check_system()
    install_dependencies()
    
    model, tokenizer = download_model()
    
    if model is not None:
        verify_model(model, tokenizer)
        show_model_location()
        
        print("\n" + "=" * 70)
        print("🎉 MOONDREAM2 DOWNLOADED SUCCESSFULLY!")
        print("=" * 70)
        print_next_steps()
    else:
        print("\n❌ Download failed. Please check the error messages above.")
        sys.exit(1)


def print_next_steps():
    """Print next steps after download"""
    print("\n💡 Next Steps:")
    print("   1. Start the VLM server:")
    print("      python webrtc_vlm_server.py")
    print("")
    print("   2. Open the web UI:")
    print("      http://localhost:5000")
    print("")
    print("   3. Configure your WebRTC camera in the server config")
    print("")
    print("📖 See README.md and SETUP.md for detailed instructions")


if __name__ == "__main__":
    main()
