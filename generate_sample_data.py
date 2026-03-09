"""
Sample Data Generator for Testing
Generates synthetic CT images and masks for testing the system.
"""

import numpy as np
import cv2
import os
from pathlib import Path


def generate_synthetic_ct_image(size=128, noise_level=20):
    """
    Generate a synthetic CT image with tumor-like structures.
    
    Args:
        size: Image size (size x size)
        noise_level: Gaussian noise standard deviation
    
    Returns:
        Grayscale numpy array
    """
    # Create base image
    image = np.ones((size, size), dtype=np.float32) * 100
    
    # Add gradient background
    for i in range(size):
        image[i, :] += i / size * 50
    
    # Add synthetic organs (circles)
    # Liver-like region
    cv2.circle(image, (size//2 + 10, size//2), size//3, 150, -1)
    
    # Add Gaussian noise
    noise = np.random.normal(0, noise_level, (size, size))
    image = np.clip(image + noise, 0, 255)
    
    return image.astype(np.uint8)


def generate_synthetic_mask(size=128, tumor_count=1):
    """
    Generate a synthetic segmentation mask.
    
    Args:
        size: Image size (size x size)
        tumor_count: Number of tumor regions
    
    Returns:
        Binary mask (0 and 255)
    """
    mask = np.zeros((size, size), dtype=np.uint8)
    
    # Generate tumor regions
    for _ in range(tumor_count):
        # Random center
        center_x = np.random.randint(size // 4, 3 * size // 4)
        center_y = np.random.randint(size // 4, 3 * size // 4)
        
        # Random radius (5-25 pixels)
        radius = np.random.randint(5, 25)
        
        # Draw circle
        cv2.circle(mask, (center_x, center_y), radius, 255, -1)
    
    return mask


def create_sample_dataset(num_samples=20, output_dir="dataset"):
    """
    Create a sample dataset for testing.
    
    Args:
        num_samples: Number of image-mask pairs to generate
        output_dir: Directory to save dataset
    """
    
    # Create directories
    image_dir = os.path.join(output_dir, "images")
    mask_dir = os.path.join(output_dir, "masks")
    
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    
    print(f"Generating {num_samples} synthetic images and masks...")
    
    for i in range(num_samples):
        # Generate image and mask
        image = generate_synthetic_ct_image()
        mask = generate_synthetic_mask(tumor_count=np.random.randint(1, 3))
        
        # Create filenames
        filename = f"sample_{i:04d}.png"
        image_path = os.path.join(image_dir, filename)
        mask_path = os.path.join(mask_dir, filename)
        
        # Save files
        cv2.imwrite(image_path, image)
        cv2.imwrite(mask_path, mask)
        
        if (i + 1) % 5 == 0:
            print(f"Generated {i + 1}/{num_samples} samples")
    
    print(f"\n✓ Sample dataset created successfully!")
    print(f"  Images: {image_dir}")
    print(f"  Masks: {mask_dir}")
    print(f"  Total samples: {num_samples}")
    
    return image_dir, mask_dir


if __name__ == "__main__":
    print("=" * 60)
    print("SAMPLE DATA GENERATOR")
    print("=" * 60 + "\n")
    
    # Generate sample dataset
    create_sample_dataset(num_samples=20)
    
    print("\n" + "=" * 60)
    print("You can now train the model with:")
    print("  cd model")
    print("  python train.py")
    print("=" * 60)
