# Usage Guide - How to Use the System

This guide explains how to use the Liver Tumor Localization System step by step.

## 🚀 Quick Start (5 Minutes)

### For Beginners

1. **Run Quick Start Script**:
   ```bash
   python quickstart.py
   ```
   This will automatically:
   - Check dependencies
   - Generate sample dataset
   - Train the model
   - Start the web server

2. **Open Your Browser**:
   - Go to: http://127.0.0.1:5000

3. **Upload an Image**:
   - Click on the upload area
   - Select a CT scan image (PNG or JPG)
   - Click "Analyze Image"

4. **View Results**:
   - See segmentation mask
   - Review tumor classification
   - Read treatment recommendations

---

## 📊 Complete Workflow

### Phase 1: Setup & Preparation

#### Option A: Quick Start
```bash
python quickstart.py
```

#### Option B: Manual Setup
```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Verify installation
python validate.py
```

### Phase 2: Dataset Preparation

#### Using Sample Data (for testing)
```bash
python generate_sample_data.py
```
This generates 20 synthetic images for quick testing.

#### Using Real Medical Data
1. Add CT scan images to: `dataset/images/`
   - Format: PNG or JPG
   - Color: Grayscale (8-bit)
   - Size: Any (will be resized to 128x128)
   - Recommended: 100+ images for good results

2. Add corresponding masks to: `dataset/masks/`
   - Format: Binary (0 = background, 255 = tumor)
   - Same filename as image
   - Same dimensions as image

### Phase 3: Model Training

There are multiple ways to train:

#### Option 1: Standalone Training
```bash
cd model
python train.py
```

#### Option 2: Using Quick Start
```bash
python quickstart.py
# Select 'y' when asked about training
```

#### Training Process
The script will:
1. Load images from `dataset/images/`
2. Load masks from `dataset/masks/`
3. Preprocess and normalize data
4. Split into train/validation/test sets
5. Build Attention U-Net model
6. Train for 20 epochs
7. Evaluate and save model

#### Training Output
Generated files:
- `model/model.h5` - Trained neural network
- `model/training_history.png` - Loss and accuracy plots
- `model/segmentation_example.png` - Sample predictions

**Training Time**: 
- With sample data: ~2-5 minutes (CPU)
- With 100+ images: ~10-30 minutes (CPU)
- With GPU: 2-5x faster

### Phase 4: Running the Web Application

Once model is trained:

#### Option 1: Direct Start
```bash
python app.py
```

#### Option 2: Quick Start
```bash
python quickstart.py
# Select 'y' when asked about Flask app
```

#### Access the Application
Open browser and navigate to:
```
http://127.0.0.1:5000
```

#### Expected Console Output
```
============================================================
LIVER TUMOR LOCALIZATION SYSTEM
============================================================

[1/2] Loading trained model...
Model loaded successfully from model/model.h5
[2/2] Starting Flask web server...

Server running at: http://127.0.0.1:5000
Access the application at: http://127.0.0.1:5000/
============================================================
```

---

## 🖱️ Using the Web Interface

### Step 1: Home Page

The home page shows:
- Project title and description
- **Drag & Drop Zone** - Drop CT image here
- **Browse Button** - Click to select image
- Supported formats: PNG, JPG (max 16MB)
- System features list
- Medical disclaimer

### Step 2: Upload Image

**Method 1: Drag & Drop**
- Drag CT image from file explorer
- Drop on the upload area
- Automatic preview shows selected image

**Method 2: Browse**
- Click "browse" link
- Select image from file dialog
- Image preview displays

### Step 3: Analyze

- Click "Analyze Image" button
- System processes image (2-5 seconds)
- Automatic redirect to results page

### Step 4: View Results

Results page displays:

#### Image Tabs
- **Original CT** - Input image
- **Segmentation** - Tumor mask (white = tumor)
- **Overlay** - Mask overlaid on original (red = tumor)

#### Analysis Summary
- **Tumor Stage** - Color-coded stage badge
- **Tumor Area** - Size in cm² and mm²
- **Detection Confidence** - Percentage confidence

#### Clinical Recommendations
- **Treatment** - Recommended treatment
- **Additional Info** - Extra guidance
- **Urgency Level** - Time-sensitive indicator

#### Download Report
- Click "Download Report" button
- Saves analysis as text file
- Includes all metrics and recommendations

---

## 🔍 Understanding Results

### Tumor Stage Interpretation

**Stage 1 (Green Badge) - Small Tumor**
- Area: < 10 cm²
- Risk: Low
- Action: Schedule surgery
- Prognosis: Generally favorable

**Stage 2 (Yellow Badge) - Medium Tumor**
- Area: 10-25 cm²
- Risk: Moderate
- Action: Medication + monitoring
- Prognosis: Depends on early intervention

**Stage 3 (Orange Badge) - Large Tumor**
- Area: 25-50 cm²
- Risk: High
- Action: Chemotherapy recommended
- Prognosis: Requires aggressive treatment

**Stage 4 (Red Badge) - Critical**
- Area: > 50 cm²
- Risk: Critical
- Action: Immediate specialist care
- Prognosis: Requires urgent intervention

### Confidence Score

- **80-100%** - High confidence prediction
- **60-80%** - Moderate confidence
- **< 60%** - Low confidence (may need review)

Higher confidence indicates clear tumor boundaries.

### Tumor Area in Different Units

- **cm²** - Commonly used in medical reports
- **mm²** - More precise measurement
- **Conversion**: 1 cm² = 100 mm²

---

## 📈 Advanced Usage

### Custom Port

If port 5000 is in use, modify `app.py`:

```python
if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8000)  # Change 8000 to desired port
```

Then access: `http://127.0.0.1:8000`

### Batch Processing

Process multiple images programmatically:

```python
import os
import cv2
from tensorflow import keras
from model.utils import (
    load_image, calculate_tumor_area,
    classify_tumor_stage
)

# Load model
model = keras.models.load_model('model/model.h5')

# Process images
for image_file in os.listdir('dataset/images'):
    if image_file.endswith(('.png', '.jpg')):
        image, _ = load_image(f'dataset/images/{image_file}')
        prediction = model.predict(image)[0]
        area_mm2 = calculate_tumor_area(prediction)
        stage, stage_name, _ = classify_tumor_stage(area_mm2)
        
        print(f"{image_file}: {stage_name}")
```

### Change Image Input Size

Modify in `model/attention_unet.py`:

```python
model = build_attention_unet(input_size=(256, 256, 1))  # Changed from 128x128
```

Also update in `app.py` preprocess function.

---

## 🐛 Troubleshooting

### "Model not found" Error

**Problem**: Flask shows warning about missing model

**Solution**:
```bash
cd model
python train.py
cd ..
python app.py
```

### Images Not Processing

**Problem**: Upload fails silently

**Checks**:
1. Image format: PNG or JPG? (JPEG variant acceptable)
2. File size: < 16MB?
3. Browser console: Check for errors (F12)
4. File permissions: Readable?

### Slow Processing

**Problem**: Analysis takes > 10 seconds

**Reasons**:
- Using CPU (normal, slower)
- Large image size
- Server resource constraints

**Solution**: Use GPU if available, or close other applications

### Model Accuracy Issues

**Problem**: Results don't look right

**Checks**:
1. Sufficient training data (100+ images)
2. Quality training data
3. Proper data labeling
4. Training completed successfully

**Solution**: Retrain with more/better data

---

## 📊 Model Interpretation

### What Segmentation Means

The white areas in the segmentation mask represent where the model detected tumors.

**Interpretation**:
- Bright white = High probability tumor
- Light gray = Moderate probability
- Dark/black = Low probability tumor

### Confidence in Results

The confidence score indicates:
- How certain the model is about its prediction
- Based on prediction values (0-1)
- Higher = clearer tumor boundaries

### False Positives & Negatives

**False Positive**: Model detects tumor where there isn't one
- Shows as white area without actual tumor

**False Negative**: Model misses actual tumor
- Tumor not highlighted in segmentation

Both are possible limitations of AI systems.

---

## 🔐 Data Privacy

### Data Handling

- Uploaded images are **temporary**
- Stored in `uploads/` folder
- Deleted after prediction completes
- No data sent to external servers

### Security Notes

- Change default port for production
- Use HTTPS in production (requires SSL certificate)
- Restrict access to trusted users
- Never share model without validation

---

## 📋 File Management

### Important Directories

```
LiverTumorProject/
├── dataset/images/       # Your input CT images
├── dataset/masks/        # Ground truth masks for training
├── model/model.h5        # Trained neural network (IMPORTANT)
├── model/*png            # Training visualizations
├── uploads/              # Temporary uploaded files
└── static/               # Static web assets
```

### Backup Important Files

```bash
# Backup trained model
copy model/model.h5 model/model_backup.h5

# Backup training visualizations
copy model/training_history.png model/training_history_backup.png
```

---

## 🎓 Educational Use

### Learning Resources

1. **Model Architecture**: Study `model/attention_unet.py`
2. **Training Process**: Review `model/train.py`
3. **Web Integration**: Examine `app.py`
4. **Frontend Design**: Check `templates/*.html`
5. **Utility Functions**: Understand `model/utils.py`

### Experiment Ideas

1. **Different Input Sizes**: 64x64, 256x256, etc.
2. **Architecture Modifications**: Add/remove layers
3. **Loss Functions**: Try different combinations
4. **Hyperparameters**: Change learning rate, batch size
5. **Data Augmentation**: Add rotation, flip, etc.
6. **Ensemble Methods**: Combine multiple models

---

## ❓ FAQ

**Q: Can I train with different image sizes?**  
A: Yes, modify input_size in attention_unet.py and preprocess_image in app.py

**Q: How do I improve accuracy?**  
A: Get more training data, use data augmentation, train longer, use GPU

**Q: Can I use DICOM images?**  
A: You'll need to convert them to PNG/JPG first using tools like pydicom

**Q: Is the system production-ready?**  
A: No, it's for educational purposes. Requires clinical validation before use.

**Q: Can I deploy this online?**  
A: With proper security, HIPAA compliance, and medical validation only.

---

**For more help, see README.md and SETUP.md**
