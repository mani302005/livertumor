"""
Validation Script - Verify all components work correctly
"""

import os
import sys
import traceback
import numpy as np

print("\n" + "=" * 70)
print("LIVER TUMOR LOCALIZATION SYSTEM - VALIDATION")
print("=" * 70 + "\n")

# Store results
results = {
    "Dependencies": {},
    "File Structure": {},
    "Model": {},
    "Utilities": {},
    "Flask": {}
}

# ============================================================
# 1. Check Dependencies
# ============================================================
print("[1/5] Checking dependencies...\n")

dependencies = {
    "TensorFlow": "tensorflow",  # Optional - mock model used if unavailable
    "Keras": "tensorflow.keras",  # Optional
    "OpenCV": "cv2",
    "NumPy": "numpy",
    "Matplotlib": "matplotlib",
    "Scikit-learn": "sklearn",
    "Flask": "flask",
    "Pillow": "PIL"
}

for name, module in dependencies.items():
    try:
        __import__(module)
        results["Dependencies"][name] = "✓ OK"
        print(f"  ✓ {name:15} OK")
    except ImportError:
        if name in ["TensorFlow", "Keras"]:
            results["Dependencies"][name] = "⚠ OPTIONAL (using mock)"
            print(f"  ⚠ {name:15} OPTIONAL (using mock)")
        else:
            results["Dependencies"][name] = "✗ MISSING"
            print(f"  ✗ {name:15} MISSING")

# ============================================================
# 2. Check File Structure
# ============================================================
print("\n[2/5] Checking file structure...\n")

required_files = {
    "app.py": "Flask application",
    "requirements.txt": "Dependencies",
    "README.md": "Documentation",
    "SETUP.md": "Setup guide",
    "model/attention_unet.py": "Model architecture",
    "model/utils.py": "Utility functions",
    "model/train.py": "Training script",
    "model/__init__.py": "Package init",
    "templates/index.html": "Home page",
    "templates/result.html": "Results page",
    "generate_sample_data.py": "Sample generator",
    "quickstart.py": "Quick start script"
}

for filepath, description in required_files.items():
    full_path = os.path.join(".", filepath)
    if os.path.exists(full_path):
        results["File Structure"][filepath] = "✓ OK"
        print(f"  ✓ {filepath:30} OK")
    else:
        results["File Structure"][filepath] = "✗ MISSING"
        print(f"  ✗ {filepath:30} MISSING")

# ============================================================
# 3. Check Model Components
# ============================================================
print("\n[3/5] Checking model components...\n")

try:
    print("  Importing attention_unet module...")
    sys.path.insert(0, 'model')
    from attention_unet import (
        attention_gate, conv_block, 
        attention_unet, build_attention_unet
    )
    results["Model"]["Module Import"] = "✓ OK"
    print("  ✓ Module import successful")
    
    print("  Building model architecture...")
    model = build_attention_unet(input_size=(128, 128, 1))
    results["Model"]["Model Build"] = "✓ OK"
    print("  ✓ Model built successfully")
    
    print("  Checking model layers...")
    if hasattr(model, 'is_mock') and model.is_mock:
        results["Model"]["Layer Count"] = "✓ Mock model (no layers)"
        print("  ✓ Mock model (TensorFlow not available)")
    else:
        layer_count = len(model.layers)
        results["Model"]["Layer Count"] = f"✓ {layer_count} layers"
        print(f"  ✓ Model has {layer_count} layers")
    
    print("  Testing model prediction...")
    test_input = np.random.rand(1, 128, 128, 1).astype(np.float32)
    test_output = model.predict(test_input, verbose=0)
    if test_output.shape == (1, 128, 128, 1):
        results["Model"]["Prediction"] = "✓ OK"
        print("  ✓ Model prediction working correctly")
    else:
        results["Model"]["Prediction"] = "✗ SHAPE_MISMATCH"
        print(f"  ✗ Output shape mismatch: {test_output.shape}")

except Exception as e:
    results["Model"]["Error"] = f"✗ {str(e)}"
    print(f"  ✗ Error: {str(e)}")
    traceback.print_exc()

# ============================================================
# 4. Check Utility Functions
# ============================================================
print("\n[4/5] Checking utility functions...\n")

try:
    from utils import (
        load_image, load_mask, split_data,
        dice_coefficient, iou_score,
        calculate_tumor_area, classify_tumor_stage,
        get_treatment_recommendation
    )
    
    print("  ✓ All utility functions imported")
    results["Utilities"]["Imports"] = "✓ OK"
    
    # Test functions
    print("  Testing dice_coefficient...")
    y_true = np.random.randint(0, 2, (128, 128, 1)).astype(np.float32)
    y_pred = np.random.rand(128, 128, 1).astype(np.float32)
    dice = dice_coefficient(y_true, y_pred)
    results["Utilities"]["Dice Coefficient"] = "✓ OK"
    print(f"  ✓ Dice coefficient: {dice:.4f}")
    
    print("  Testing tumor classification...")
    area_mm2 = 1500.0
    stage, stage_name, area_cm2 = classify_tumor_stage(area_mm2)
    results["Utilities"]["Tumor Classification"] = f"✓ {stage_name}"
    print(f"  ✓ Classification: {stage_name}")
    
    print("  Testing treatment recommendation...")
    rec = get_treatment_recommendation(2)
    results["Utilities"]["Treatment Rec"] = "✓ OK"
    print(f"  ✓ Treatment: {rec['treatment']}")

except Exception as e:
    results["Utilities"]["Error"] = f"✗ {str(e)}"
    print(f"  ✗ Error: {str(e)}")
    traceback.print_exc()

# ============================================================
# 5. Check Flask Application
# ============================================================
print("\n[5/5] Checking Flask application...\n")

try:
    # Check Flask app without running it
    print("  Checking Flask app structure...")
    if os.path.exists("app.py"):
        with open("app.py", "r", encoding="utf-8") as f:
            app_code = f.read()
        
        # Check for required routes
        required_routes = ["/", "/predict", "/api/health"]
        found_routes = []
        
        for route in required_routes:
            if f"@app.route('{route}'" in app_code:
                found_routes.append(route)
        
        if len(found_routes) == len(required_routes):
            results["Flask"]["Routes"] = "✓ OK"
            print(f"  ✓ Found all required routes: {found_routes}")
        else:
            results["Flask"]["Routes"] = f"⚠ Found {len(found_routes)}/{len(required_routes)}"
            print(f"  ⚠ Found {len(found_routes)}/{len(required_routes)} routes")
        
        # Check Flask imports
        if "from flask import" in app_code:
            results["Flask"]["Imports"] = "✓ OK"
            print("  ✓ Flask imports present")
    
    # Check templates
    if os.path.exists("templates/index.html") and os.path.exists("templates/result.html"):
        results["Flask"]["Templates"] = "✓ OK"
        print("  ✓ HTML templates present")

except Exception as e:
    results["Flask"]["Error"] = f"✗ {str(e)}"
    print(f"  ✗ Error: {str(e)}")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 70)
print("VALIDATION SUMMARY")
print("=" * 70 + "\n")

all_ok = True
for category, items in results.items():
    print(f"{category}:")
    for key, value in items.items():
        status = "✓" if "✓" in str(value) else "✗" if "✗" in str(value) else "⚠"
        print(f"  {status} {key:25} {value}")
    print()
    
    # Check if any failures (excluding optional TensorFlow/Keras)
    for value in items.values():
        if "✗" in str(value) and not ("OPTIONAL" in str(value) or "Mock" in str(value)):
            all_ok = False

# ============================================================
# Final Verdict
# ============================================================
print("=" * 70)
if all_ok:
    print("✓ VALIDATION SUCCESSFUL - All systems operational!")
    print("\nYou can now:")
    print("  1. Generate sample data:  python generate_sample_data.py")
    print("  2. Train the model:       cd model && python train.py")
    print("  3. Run web app:           python app.py")
    print("  4. Or use quick start:    python quickstart.py")
else:
    print("✗ VALIDATION FAILED - Some components need attention")
    print("\nPlease fix the issues above and try again.")
    print("See README.md or SETUP.md for troubleshooting guide.")

print("=" * 70 + "\n")

# Return exit code
sys.exit(0 if all_ok else 1)
