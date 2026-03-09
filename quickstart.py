"""
QUICK START GUIDE - Run this to get started quickly!
"""

import os
import sys
import subprocess


def check_dependencies():
    """Check if all required packages are installed."""
    print("\n[1/4] Checking dependencies...")
    
    required_packages = [
        'tensorflow',
        'cv2',  # opencv-python
        'numpy',
        'matplotlib',
        'sklearn',  # scikit-learn
        'flask',
        'PIL'  # pillow
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        response = input("\nInstall missing packages? (y/n): ").strip().lower()
        if response == 'y':
            print("\nInstalling packages...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("✓ Installation complete!")
        else:
            print("⚠️  Please install missing packages manually:")
            print("  pip install -r requirements.txt")
            return False
    else:
        print("✓ All dependencies satisfied!")
    
    return True


def generate_sample_data():
    """Generate sample dataset for testing."""
    print("\n[2/4] Checking dataset...")
    
    image_dir = "dataset/images"
    mask_dir = "dataset/masks"
    
    image_count = len([f for f in os.listdir(image_dir) 
                      if f.endswith(('.png', '.jpg', '.jpeg'))])
    
    if image_count == 0:
        print("  No dataset found!")
        response = input("\nGenerate sample dataset? (y/n): ").strip().lower()
        
        if response == 'y':
            print("  Generating sample data...")
            subprocess.check_call([sys.executable, "generate_sample_data.py"])
            print("  ✓ Sample data generated!")
        else:
            print("  ⚠️  Please add your dataset to:")
            print(f"    - Images: {image_dir}")
            print(f"    - Masks: {mask_dir}")
    else:
        print(f"  ✓ Found {image_count} training images")


def train_model():
    """Train the model."""
    print("\n[3/4] Checking trained model...")
    
    model_path = "model/model.h5"
    
    if not os.path.exists(model_path):
        print("  Model not found!")
        response = input("\nTrain model now? (y/n): ").strip().lower()
        
        if response == 'y':
            print("  Training model (this may take a few minutes)...")
            os.chdir("model")
            subprocess.check_call([sys.executable, "train.py"])
            os.chdir("..")
            print("  ✓ Model training complete!")
        else:
            print("  ⚠️  Model training required before running web app")
            print("    To train later, run: cd model && python train.py")
    else:
        print(f"  ✓ Model found: {model_path}")


def run_web_app():
    """Start the Flask web application."""
    print("\n[4/4] Starting web application...")
    
    response = input("\nStart Flask app? (y/n): ").strip().lower()
    
    if response == 'y':
        print("\nStarting server...\n")
        print("=" * 60)
        print("SERVER STARTED!")
        print("=" * 60)
        print("\n📱 Open your browser and go to:")
        print("   http://127.0.0.1:5000")
        print("\n⚠️  Press Ctrl+C to stop the server\n")
        print("=" * 60)
        
        try:
            subprocess.check_call([sys.executable, "app.py"])
        except KeyboardInterrupt:
            print("\n\n✓ Server stopped")
    else:
        print("\n✓ You can start the server later with:")
        print("    python app.py")


def main():
    """Main quick start flow."""
    
    print("\n" + "=" * 60)
    print("LIVER TUMOR LOCALIZATION SYSTEM - QUICK START")
    print("=" * 60)
    
    # Check dependencies
    if not check_dependencies():
        print("\n❌ Please install missing dependencies and try again")
        return
    
    # Generate sample data if needed
    if os.path.exists("dataset"):
        generate_sample_data()
    
    # Train model if needed
    if os.path.exists("model"):
        train_model()
    
    # Run web app
    run_web_app()
    
    print("\n" + "=" * 60)
    print("THANK YOU FOR USING LIVER TUMOR LOCALIZATION SYSTEM!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        print("\nFor more details, check README.md")
