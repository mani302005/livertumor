# 📚 Project File Index & Quick Reference

This file provides a quick reference to all files in the project and their purposes.

## 🎯 Start Here!

**New to the project?** Follow this order:

1. **First**: Read [README.md](README.md) - 5 min overview
2. **Setup**: Follow [SETUP.md](SETUP.md) - Installation guide
3. **Quick Start**: Run `python quickstart.py` - Automated setup
4. **Learn**: Read [USAGE.md](USAGE.md) - How to use
5. **Reference**: Check [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) - Detailed specs

---

## 📂 Main Application Files

### `app.py` ⭐ IMPORTANT
**What**: Flask web server with endpoints for tumor analysis  
**Size**: ~180 lines  
**Purpose**: 
- Loads trained model on startup
- Handles image uploads via `/predict` endpoint  
- Performs segmentation and classification
- Returns results as JSON with base64 images
- Serves home page at `/`

**How to use**:
```bash
python app.py
# Then open: http://127.0.0.1:5000
```

### `requirements.txt` ⭐ IMPORTANT
**What**: Python package dependencies  
**Purpose**: Lists all required packages and versions  
**How to use**:
```bash
pip install -r requirements.txt
```

---

## 🧠 Deep Learning Model (in `model/` folder)

### `model/attention_unet.py` ⭐ CORE
**What**: Attention U-Net neural network architecture  
**Size**: ~280 lines  
**Key Functions**:
- `attention_gate()` - Attention mechanism for skip connections
- `conv_block()` - Standard convolution block
- `attention_unet()` - Build model architecture
- `build_attention_unet()` - Build and compile model

**Key Classes**: None (uses Keras functional API)

**Learning**: Read this to understand the model architecture

### `model/utils.py` ⭐ ESSENTIAL
**What**: Utility functions for data and metrics  
**Size**: ~330 lines  
**Key Functions**:
- `load_image()` - Load and preprocess CT image
- `load_mask()` - Load segmentation mask
- `load_data()` - Load all images and masks from folders
- `split_data()` - Split into train/validation/test sets
- `dice_coefficient()` - Calculate Dice metric
- `iou_score()` - Calculate IoU metric
- `calculate_tumor_area()` - Compute area from mask
- `classify_tumor_stage()` - Classify as Stage 1-4
- `get_treatment_recommendation()` - Get clinical advice

**Learning**: Understand data pipeline and metrics

### `model/train.py` ⭐ IMPORTANT
**What**: Training pipeline script  
**Size**: ~280 lines  
**Key Functions**:
- `dice_loss()` - Custom Dice loss function
- `combined_loss()` - Combined BCE + Dice loss
- `train_model()` - Main training function

**How to use**:
```bash
cd model
python train.py
cd ..
```

**Output**:
- `model.h5` - Trained neural network (required for app)
- `training_history.png` - Loss/accuracy plots
- `segmentation_example.png` - Example predictions

### `model/__init__.py`
**What**: Package initialization file  
**Purpose**: Exports main functions for external use  
**Learning**: Shows how to structure Python packages

---

## 🌐 Web Interface (in `templates/` folder)

### `templates/index.html` ⭐ FRONTEND
**What**: Home page with upload form  
**Size**: ~150 lines (HTML + CSS)  
**Features**:
- Drag-and-drop upload area
- File preview
- Error message display
- Loading spinner
- Responsive design
- Medical disclaimer

**Styling**: Pure CSS (no frameworks)  
**Interactivity**: Vanilla JavaScript  
**How to modify**: Edit HTML directly, browser reloads automatically

### `templates/result.html` ⭐ FRONTEND
**What**: Results display page  
**Size**: ~250 lines (HTML + CSS)  
**Features**:
- Image tabs (Original, Mask, Overlay)
- Tumor stage badge
- Treatment recommendations
- Clinical decision support
- Download report button
- Multiple metrics display

**Data Source**: Retrieved from localStorage  
**Styling**: Pure CSS with responsive grid  

---

## 📖 Documentation Files

### `README.md` 📚 READ THIS FIRST
**Length**: Comprehensive (~800 lines)  
**Contents**:
- Project overview
- Features and capabilities
- Installation instructions
- Training guide
- API endpoints
- Troubleshooting
- Architecture details
- FAQ

**When to read**: First thing to understand the project

### `SETUP.md` 🔧 INSTALLATION GUIDE
**Length**: Detailed (~400 lines)  
**Contents**:
- Windows setup steps
- macOS setup steps
- Linux setup steps
- GPU setup (optional)
- Docker setup (optional)
- Verification tests
- Troubleshooting for each platform

**When to read**: When installing the project

### `USAGE.md` 📋 HOW TO USE
**Length**: Complete guide (~500 lines)  
**Contents**:
- Quick start (5 minutes)
- Complete workflow
- Dataset preparation
- Training instructions
- Running web application
- Web interface tutorial
- Result interpretation
- Advanced usage

**When to read**: After installation, before using the system

### `PROJECT_SUMMARY.md` 📊 REFERENCE
**Length**: Quick reference (~400 lines)  
**Contents**:
- File structure overview
- Technical specifications
- Configuration defaults
- Command reference
- Workflow diagram
- Metrics summary
- Troubleshooting table

**When to read**: For quick lookups and specifications

### `.gitignore`
**What**: Git version control rules  
**Purpose**: Excludes non-essential files from version control  
**Includes**: `__pycache__`, `.venv`, `.DS_Store`, model files, etc.

---

## 🚀 Utility & Helper Scripts

### `quickstart.py` ⭐ RECOMMENDED FOR BEGINNERS
**What**: Interactive setup wizard  
**Size**: ~200 lines  
**Does**:
1. Checks if all dependencies installed
2. Generates sample dataset (optional)
3. Trains model (optional)
4. Starts web server (optional)

**How to use**:
```bash
python quickstart.py
# Follow the prompts
```

**Best for**: First-time users who want automatic setup

### `validate.py` ✅ VERIFICATION TOOL
**What**: System validation and diagnostics  
**Size**: ~300 lines  
**Checks**:
- All dependencies installed
- All required files present
- Model components working
- Utility functions functional
- Flask app structure valid

**How to use**:
```bash
python validate.py
```

**Output**: Detailed validation report with ✓/✗ status

### `generate_sample_data.py` 🎲 DATA GENERATOR
**What**: Synthetic CT image generator  
**Size**: ~150 lines  
**Does**:
- Generates synthetic CT images (128x128)
- Creates binary segmentation masks
- Saves to `dataset/images/` and `dataset/masks/`

**How to use**:
```bash
python generate_sample_data.py
# Generates 20 sample images by default
```

**Customization**: Edit `num_samples` parameter

---

## 📁 Data Directories

### `dataset/images/` 📸
**What**: Input CT scan images for training  
**File Format**: PNG or JPG, grayscale, 8-bit  
**Size**: Any (will be resized to 128×128)  
**How to add**: Copy your CT images here  
**Naming**: Any name (e.g., `scan_001.png`)  

### `dataset/masks/` 🎯
**What**: Ground truth segmentation masks  
**File Format**: PNG or JPG, binary (0/255)  
**Size**: Must match image size  
**How to add**: Create mask for each image  
**Naming**: Same filename as corresponding image  

### `uploads/` 📤
**What**: Temporary storage for uploaded images  
**Auto-managed**: Yes (Flask handles)  
**Cleanup**: Auto-deleted after prediction  
**Security**: Access restricted to your machine  

### `static/` 🎨
**What**: Static web assets (CSS, JS, images)  
**Currently**: Minimal (basic styling in HTML)  
**Can add**: Custom styles, JavaScript, images  

---

## 📊 Generated Files (After Training)

### `model/model.h5` 🧠 TRAINED MODEL
**What**: Trained Attention U-Net neural network  
**Format**: HDF5 (Keras native format)  
**Size**: 5-10 MB  
**Created by**: `python model/train.py`  
**Used by**: `app.py` (Flask application)  
**Important**: Required for web app to work!  

**Backup**: Copy this file to create backups!

### `model/training_history.png` 📈
**What**: Training metrics visualization  
**Shows**: Loss and accuracy curves over 20 epochs  
**Created by**: `model/train.py`  
**Purpose**: Review training performance  

### `model/segmentation_example.png` 🖼️
**What**: Example segmentation output  
**Shows**: Input image, ground truth, prediction  
**Created by**: `model/train.py`  
**Purpose**: Visual validation of predictions  

---

## 🔍 File Dependencies & Relationships

```
app.py
  ├─ Imports: Flask, TensorFlow
  ├─ Loads: model/model.h5
  ├─ Uses: model/utils.py functions
  └─ Serves: templates/index.html, templates/result.html

model/train.py
  ├─ Imports: attention_unet.py, utils.py
  ├─ Uses: dataset/images/, dataset/masks/
  ├─ Saves: model/model.h5
  └─ Creates: training_history.png, segmentation_example.png

model/attention_unet.py
  ├─ Creates: Keras model
  └─ Used by: train.py, app.py

model/utils.py
  ├─ Data loading functions
  ├─ Metric calculations
  ├─ Classification logic
  └─ Used by: train.py, app.py

templates/index.html
  ├─ Calls: POST /predict endpoint
  ├─ Stores: Result in localStorage
  └─ Redirects: To result.html

templates/result.html
  ├─ Retrieves: Data from localStorage
  ├─ Shows: Segmentation results
  └─ Allows: Download report
```

---

## 📋 File Size Summary

| File/Folder | Type | Size |
|-------------|------|------|
| app.py | Code | ~20 KB |
| model/attention_unet.py | Code | ~25 KB |
| model/utils.py | Code | ~30 KB |
| model/train.py | Code | ~25 KB |
| templates/index.html | HTML | ~15 KB |
| templates/result.html | HTML | ~20 KB |
| model/model.h5 | Model | ~5-10 MB |
| README.md | Docs | ~40 KB |
| SETUP.md | Docs | ~20 KB |
| USAGE.md | Docs | ~25 KB |
| **Total Code** | - | **~1,400 lines** |
| **Total Docs** | - | **~2,000 lines** |

---

## ⚡ Quick Command Reference

```bash
# Initial Setup
python -m venv venv          # Create virtual environment
venv\Scripts\activate        # Activate (Windows)
source venv/bin/activate     # Activate (macOS/Linux)
pip install -r requirements.txt  # Install packages

# Validation & Testing
python validate.py           # Verify installation
python generate_sample_data.py  # Create test data

# Training
cd model
python train.py              # Train the model
cd ..

# Running Application
python app.py                # Start web server
python quickstart.py         # Interactive setup

# Access Web App
# Open: http://127.0.0.1:5000
```

---

## 🎯 By Use Case

### "I want to learn the model architecture"
→ Read: `model/attention_unet.py` with comments  
→ Reference: Architecture diagram in `README.md`  

### "I want to understand training"
→ Read: `model/train.py`  
→ Reference: Training guide in `USAGE.md`  

### "I want to use the web app"
→ Run: `python app.py` or `python quickstart.py`  
→ Tutorial: Complete guide in `USAGE.md`  

### "I'm having problems"
→ Check: Troubleshooting in `README.md`  
→ Run: `python validate.py`  
→ Reference: Detailed help in `SETUP.md`  

### "I need installation help"
→ Read: `SETUP.md` for your operating system  

### "I want complete reference info"
→ Read: `PROJECT_SUMMARY.md`  

---

## 🔐 Important Files to Backup

1. **model/model.h5** - Your trained model (5-10 MB)
2. **dataset/images/** and **dataset/masks/** - Your training data
3. Any training visualizations (.png files)

---

## 📝 File Modification Guide

| File | Safe to Modify? | Why? |
|------|-----------------|------|
| app.py | Yes | Changes affect web interface |
| model/attention_unet.py | Yes | Changes affect model architecture |
| model/train.py | Yes | Changes affect training behavior |
| templates/*.html | Yes | Changes affect web interface |
| requirements.txt | Caution | May break compatibility |
| README.md | Yes | Documentation only |
| model/model.h5 | No | Don't edit, recreate by retraining |

---

## 📚 Reading Order by Role

### **Data Scientist**
1. README.md - Overview
2. PROJECT_SUMMARY.md - Specifications
3. model/attention_unet.py - Architecture
4. model/utils.py - Data pipeline
5. model/train.py - Training process

### **Web Developer**
1. README.md - Overview
2. app.py - Flask server
3. templates/index.html - Frontend
4. templates/result.html - Results page
5. USAGE.md - User guide

### **DevOps/Admin**
1. SETUP.md - Installation
2. PROJECT_SUMMARY.md - Configuration
3. requirements.txt - Dependencies
4. validate.py - Diagnostics

### **Student/Beginner**
1. README.md - Start here
2. SETUP.md - Installation
3. USAGE.md - How to use
4. quickstart.py - Automated setup
5. Code files - With inline comments

---

## ✅ Checklist for New Users

- [ ] Read README.md
- [ ] Install Python 3.8+
- [ ] Run SETUP.md instructions or `python quickstart.py`
- [ ] Verify with `python validate.py`
- [ ] Generate sample data: `python generate_sample_data.py`
- [ ] Train model: `cd model && python train.py`
- [ ] Run app: `python app.py`
- [ ] Open browser: http://127.0.0.1:5000
- [ ] Upload a test image
- [ ] View results
- [ ] Read USAGE.md for advanced features

---

## 🆘 When You're Stuck

1. **Installation issues** → See SETUP.md
2. **Usage questions** → See USAGE.md
3. **Technical specs** → See PROJECT_SUMMARY.md
4. **System problems** → Run `python validate.py`
5. **General help** → See README.md FAQ section

---

**Happy Learning! 🚀**

*This project is designed for educational purposes. Always consult medical professionals for real diagnosis.*
