# Detailed Setup Guide

This guide provides step-by-step instructions for setting up the Liver Tumor Localization System on different platforms.

## 📋 System Requirements

### Minimum Requirements
- Python 3.8 or higher
- 4GB RAM
- 2GB free disk space
- Modern web browser (Chrome, Firefox, Edge)

### Recommended Requirements
- Python 3.9 or 3.10
- 8GB+ RAM
- GPU (NVIDIA with CUDA support - optional but recommended)
- Fast internet connection for dependencies

---

## Windows Setup

### Step 1: Install Python

1. Download Python 3.10 from https://www.python.org/downloads/
2. Run the installer
3. **IMPORTANT**: Check "Add Python to PATH"
4. Click "Install Now"
5. Verify installation:
   ```cmd
   python --version
   pip --version
   ```

### Step 2: Clone Project

```cmd
cd Desktop
mkdir LiverTumorProject
cd LiverTumorProject
# Create virtual environment
python -m venv venv
# Activate virtual environment
venv\Scripts\activate
```

### Step 3: Install Dependencies

```cmd
pip install -r requirements.txt
```

This may take 5-10 minutes depending on internet speed.

### Step 4: Generate Sample Data (Optional)

For quick testing without real medical data:

```cmd
python generate_sample_data.py
```

### Step 5: Train Model

```cmd
cd model
python train.py
cd ..
```

First training takes 5-15 minutes (depending on dataset size and GPU).

### Step 6: Run Web Application

```cmd
python app.py
```

Open browser to: http://127.0.0.1:5000

---

## macOS Setup

### Step 1: Install Python

Using Homebrew (recommended):
```bash
brew install python@3.10
```

Or download from https://www.python.org/downloads/

### Step 2: Clone Project

```bash
cd ~/Desktop
mkdir LiverTumorProject
cd LiverTumorProject
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Generate Sample Data (Optional)

```bash
python generate_sample_data.py
```

### Step 5: Train Model

```bash
cd model
python train.py
cd ..
```

### Step 6: Run Web Application

```bash
python app.py
```

---

## Linux Setup

### Step 1: Install Python and Dependencies

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install python3 python3-pip python3-venv
sudo apt-get install libsm6 libxext6 libxrender-dev  # For OpenCV
```

**Fedora/RedHat:**
```bash
sudo dnf install python3 python3-pip
sudo dnf install mesa-libGL  # For OpenCV
```

### Step 2: Clone Project

```bash
cd ~/Desktop
mkdir LiverTumorProject
cd LiverTumorProject
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Generate Sample Data (Optional)

```bash
python generate_sample_data.py
```

### Step 5: Train Model

```bash
cd model
python train.py
cd ..
```

### Step 6: Run Web Application

```bash
python app.py
```

---

## GPU Setup (Optional - Faster Training)

### NVIDIA GPU with CUDA

1. Install NVIDIA drivers
2. Install CUDA Toolkit (version 11.8 or compatible)
3. Install cuDNN (version 8.x)
4. Update TensorFlow:
   ```bash
   pip install tensorflow[and-cuda]==2.12.0
   ```

Verify GPU support:
```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

---

## Troubleshooting

### Virtual Environment Issues

**Problem:** `python: No module named venv`

**Solution:**
```bash
# Windows
python -m pip install virtualenv
python -m virtualenv venv
venv\Scripts\activate

# macOS/Linux
python3 -m pip install virtualenv
python3 -m virtualenv venv
source venv/bin/activate
```

### Package Installation Issues

**Problem:** `pip: command not found`

**Solution:**
```bash
python -m pip install -r requirements.txt
```

### TensorFlow Issues

**Problem:** `ImportError: No module named tensorflow`

**Solution:**
```bash
pip install --upgrade tensorflow
# or for GPU
pip install tensorflow[and-cuda]==2.12.0
```

### OpenCV Issues

**Problem:** `ImportError: libGL.so.1`

**Solution (Linux):**
```bash
sudo apt-get install libgl1-mesa-glx libsm6 libxext6
```

### Flask Server Issues

**Problem:** `Address already in use`

**Solution:**
Change port in `app.py`:
```python
app.run(host='127.0.0.1', port=8000)  # Changed from 5000
```

Then open: http://127.0.0.1:8000

### Memory Issues

**Problem:** `MemoryError` or `CUDA out of memory`

**Solutions:**
1. Reduce batch size in `train.py`:
   ```python
   BATCH_SIZE = 8  # Reduced from 16
   ```

2. Reduce model complexity
3. Use CPU instead of GPU
4. Close other applications

---

## Quick Verification

After installation, verify everything works:

```python
# Test script
import tensorflow as tf
import cv2
import numpy as np
from flask import Flask
import sys
sys.path.insert(0, 'model')
from attention_unet import build_attention_unet

print("✓ TensorFlow:", tf.__version__)
print("✓ OpenCV:", cv2.__version__)
print("✓ Flask: Working")
print("✓ All dependencies OK")

# Build model
model = build_attention_unet()
print("✓ Model built successfully")
```

Save as `verify.py` and run:
```bash
python verify.py
```

---

## Docker Setup (Optional)

For isolated environment:

### Dockerfile

Create `Dockerfile`:
```dockerfile
FROM python:3.10

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["python", "app.py"]
```

### Build and Run

```bash
docker build -t liver-tumor .
docker run -p 5000:5000 liver-tumor
```

---

## Common Commands Reference

```bash
# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Deactivate virtual environment
deactivate

# Install packages
pip install -r requirements.txt

# Generate sample data
python generate_sample_data.py

# Train model
cd model
python train.py
cd ..

# Run web app
python app.py

# Access web app
# Open browser to: http://127.0.0.1:5000

# Check Python version
python --version

# Check installed packages
pip list

# Update pip
pip install --upgrade pip
```

---

## Next Steps

After successful setup:

1. **Training**: Use real medical data or generated samples
2. **Testing**: Upload CT images through web interface
3. **Evaluation**: Review results and metrics
4. **Deployment**: Deploy to production (not recommended without validation)

---

## Getting Help

If you encounter issues:

1. Check README.md for general information
2. Review inline code comments
3. Check Google Colab for cloud-based setup
4. Consult TensorFlow and Keras documentation

---

**Happy Learning! 🚀**
