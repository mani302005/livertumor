"""
Utility functions for data loading, preprocessing, and evaluation.
"""

import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.metrics import jaccard_score


def load_image(image_path, target_size=(128, 128)):
    """
    Load and preprocess a single image.
    
    Args:
        image_path: Path to image file
        target_size: Target size for resizing
    
    Returns:
        Normalized image array
    """
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Resize image to target size
    image = cv2.resize(image, target_size)
    
    # Normalize pixel values to [0, 1]
    image = image.astype(np.float32) / 255.0
    
    # Add channel dimension for grayscale
    image = np.expand_dims(image, axis=-1)
    
    return image


def load_mask(mask_path, target_size=(128, 128)):
    """
    Load and preprocess a segmentation mask.
    
    Args:
        mask_path: Path to mask file
        target_size: Target size for resizing
    
    Returns:
        Binary mask array
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if mask is None:
        raise ValueError(f"Failed to load mask: {mask_path}")
    
    # Resize mask to target size
    mask = cv2.resize(mask, target_size)
    
    # Normalize to [0, 1]
    mask = mask.astype(np.float32) / 255.0
    
    # Ensure binary values (0 and 1)
    mask = (mask > 0.5).astype(np.float32)
    
    # Add channel dimension
    mask = np.expand_dims(mask, axis=-1)
    
    return mask


def load_data(image_dir, mask_dir, target_size=(128, 128)):
    """
    Load all images and masks from directories.
    
    Args:
        image_dir: Directory containing images
        mask_dir: Directory containing masks
        target_size: Target size for resizing
    
    Returns:
        Two arrays: images and masks
    """
    images = []
    masks = []
    
    # Get list of image files
    image_files = sorted([f for f in os.listdir(image_dir) 
                         if f.endswith(('.png', '.jpg', '.jpeg'))])
    
    print(f"Found {len(image_files)} images")
    
    for idx, image_file in enumerate(image_files):
        image_path = os.path.join(image_dir, image_file)
        
        # Construct corresponding mask file name
        mask_file = image_file  # Assume same filename
        mask_path = os.path.join(mask_dir, mask_file)
        
        try:
            # Load image and mask
            image = load_image(image_path, target_size)
            mask = load_mask(mask_path, target_size)
            
            images.append(image)
            masks.append(mask)
            
            if (idx + 1) % 10 == 0:
                print(f"Loaded {idx + 1}/{len(image_files)} samples")
        
        except Exception as e:
            print(f"Error loading {image_file}: {str(e)}")
            continue
    
    return np.array(images), np.array(masks)


def split_data(X, y, test_size=0.2, val_size=0.1, random_state=42):
    """
    Split data into training, validation, and testing sets.
    
    Args:
        X: Input images
        y: Target masks
        test_size: Proportion of test set
        val_size: Proportion of validation set from training set
        random_state: Random seed
    
    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Second split: separate validation from training
    val_split = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_split, random_state=random_state
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Testing samples: {len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def dice_coefficient(y_true, y_pred, smooth=1):
    """
    Calculate Dice coefficient (F1 score) for segmentation.
    
    Args:
        y_true: Ground truth mask
        y_pred: Predicted mask
        smooth: Smoothing constant to avoid division by zero
    
    Returns:
        Dice coefficient value
    """
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    
    intersection = np.sum(y_true_flat * y_pred_flat)
    union = np.sum(y_true_flat) + np.sum(y_pred_flat)
    
    dice = (2 * intersection + smooth) / (union + smooth)
    
    return dice


def iou_score(y_true, y_pred, smooth=1):
    """
    Calculate Intersection over Union (IoU) score.
    
    Args:
        y_true: Ground truth mask
        y_pred: Predicted mask
        smooth: Smoothing constant
    
    Returns:
        IoU score value
    """
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    
    intersection = np.sum(y_true_flat * y_pred_flat)
    union = np.sum(y_true_flat) + np.sum(y_pred_flat) - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    
    return iou


def calculate_tumor_area(mask, pixel_height=2.0, pixel_width=2.0):
    """
    Calculate tumor area from segmentation mask.
    
    Args:
        mask: Binary segmentation mask
        pixel_height: Physical height of each pixel in mm
        pixel_width: Physical width of each pixel in mm
    
    Returns:
        Tumor area in mm²
    """
    # Count pixels with positive value (tumor)
    tumor_pixels = np.sum(mask > 0.5)
    
    # Calculate area
    area = tumor_pixels * pixel_height * pixel_width
    
    return area


def classify_tumor_stage(area_mm2):
    """
    Classify tumor stage based on area.
    
    Args:
        area_mm2: Tumor area in mm²
    
    Returns:
        Tuple of (stage, stage_name, area_cm2)
    """
    area_cm2 = area_mm2 / 100  # Convert to cm²
    
    # If area is essentially zero, no tumor detected
    if area_mm2 < 1.0:  # Less than 1 mm² = no tumor
        stage = 0
        stage_name = "No Tumor Detected"
        return stage, stage_name, area_cm2
    
    if area_cm2 < 10:
        stage = 1
        stage_name = "Stage 1 - Small Tumor"
    elif area_cm2 < 25:
        stage = 2
        stage_name = "Stage 2 - Medium Tumor"
    elif area_cm2 < 50:
        stage = 3
        stage_name = "Stage 3 - Large Tumor"
    else:
        stage = 4
        stage_name = "Stage 4 - Critical"
    
    return stage, stage_name, area_cm2


def get_treatment_recommendation(stage):
    """
    Get comprehensive clinical decision support recommendation based on tumor stage.
    
    Args:
        stage: Tumor stage (0-4, where 0=no tumor)
    
    Returns:
        Dictionary with detailed recommendations, causes, diet plans, and surgery details
    """
    # Handle no tumor case
    if stage == 0:
        return {
            "stage": "No Tumor Detected",
            "treatment": "No Tumor Detected - Regular Health Monitoring",
            "additional": "Continue regular health check-ups and maintain healthy lifestyle",
            "urgency": "Low - Routine medical follow-up",
            "causes": [
                "No tumor currently detected in this scan"
            ],
            "diet_plan": {
                "recommended": [
                    "Regular balanced diet with vegetables and fruits",
                    "Low-fat dairy products",
                    "Lean proteins (chicken, fish, tofu)",
                    "Whole grains and fiber-rich foods",
                    "Adequate hydration (2-3 liters water daily)"
                ],
                "avoid": [
                    "Excessive alcohol",
                    "High-fat processed foods",
                    "Excessive salt and sugar",
                    "Raw or undercooked seafood"
                ]
            },
            "surgery_details": {
                "type": "No Surgery Required",
                "approach": "Preventive care and monitoring",
                "duration": "N/A",
                "hospital_stay": "Outpatient",
                "recovery_time": "N/A",
                "success_rate": "100% - No intervention needed",
                "processes": [
                    "Continue regular health monitoring",
                    "Annual or biennial imaging follow-up",
                    "Liver function tests as recommended",
                    "Maintain healthy lifestyle"
                ]
            },
            "follow_up": [
                "Regular annual liver imaging (ultrasound or CT)",
                "Routine liver function tests",
                "Maintain healthy diet and exercise",
                "Limit alcohol consumption",
                "Regular medical check-ups"
            ],
            "disclaimer": "AI-generated result. Please consult a medical professional for diagnosis confirmation."
        }
    
    recommendations = {
        1: {
            "stage": "Stage 1 - Small Tumor",
            "treatment": "Surgical Resection Recommended",
            "additional": "Minimally invasive surgery with excellent prognosis",
            "urgency": "Low - Non-urgent consultation",
            "causes": [
                "Hepatitis B or C infection",
                "Excessive alcohol consumption",
                "Non-alcoholic fatty liver disease (NAFLD)",
                "Genetic predisposition",
                "Exposure to aflatoxins"
            ],
            "diet_plan": {
                "recommended": [
                    "Low-fat diet with emphasis on vegetables and fruits",
                    "Lean proteins (chicken, fish, tofu)",
                    "Whole grains and complex carbohydrates",
                    "Limit red meat and processed foods",
                    "Adequate hydration (2-3 liters water daily)"
                ],
                "avoid": [
                    "Alcohol consumption",
                    "High-fat foods and fried items",
                    "Raw or undercooked seafood",
                    "Excessive salt and preserved foods",
                    "Artificial sweeteners and processed sugars"
                ]
            },
            "surgery_details": {
                "type": "Hepatic Resection (Liver Resection)",
                "approach": "Laparoscopic (minimally invasive)",
                "duration": "2-4 hours",
                "hospital_stay": "3-5 days",
                "recovery_time": "4-6 weeks",
                "success_rate": "90-95%",
                "processes": [
                    "Pre-operative assessment and imaging",
                    "General anesthesia administration",
                    "Small incisions for laparoscopic instruments",
                    "Tumor identification and resection",
                    "Hemostasis and wound closure",
                    "Post-operative monitoring in ICU",
                    "Pain management and gradual recovery"
                ]
            },
            "follow_up": [
                "Regular liver function tests",
                "Imaging studies every 3-6 months",
                "Alpha-fetoprotein (AFP) monitoring",
                "Lifestyle counseling",
                "Vaccination against hepatitis if not immune"
            ]
        },
        2: {
            "stage": "Stage 2 - Medium Tumor",
            "treatment": "Medication + Monitoring or Surgical Intervention",
            "additional": "Regular follow-up imaging recommended",
            "urgency": "Medium - Schedule consultation within 2 weeks",
            "causes": [
                "Chronic hepatitis B/C infection",
                "Cirrhosis of the liver",
                "Alcohol-related liver disease",
                "Metabolic syndrome and obesity",
                "Diabetes mellitus",
                "Hemochromatosis (iron overload)",
                "Wilson's disease",
                "Exposure to certain chemicals and toxins"
            ],
            "diet_plan": {
                "recommended": [
                    "Mediterranean diet pattern",
                    "High-fiber foods (vegetables, fruits, whole grains)",
                    "Omega-3 rich foods (fish, nuts, seeds)",
                    "Antioxidant-rich foods (berries, green tea)",
                    "Probiotics and fermented foods",
                    "Adequate protein intake (1.2-1.5g/kg body weight)"
                ],
                "avoid": [
                    "Excessive alcohol and caffeine",
                    "High-sodium processed foods",
                    "Trans fats and hydrogenated oils",
                    "Artificial food additives",
                    "Excessive sugar and refined carbohydrates",
                    "Raw shellfish and potentially contaminated foods"
                ]
            },
            "surgery_details": {
                "type": "Partial Hepatectomy or Radiofrequency Ablation",
                "approach": "Laparoscopic or open surgery",
                "duration": "3-6 hours",
                "hospital_stay": "5-7 days",
                "recovery_time": "6-8 weeks",
                "success_rate": "80-90%",
                "processes": [
                    "Comprehensive pre-operative evaluation",
                    "Liver function optimization",
                    "Anesthesia and surgical positioning",
                    "Precise tumor localization",
                    "Resection or ablation procedure",
                    "Intraoperative ultrasound guidance",
                    "Bile duct and vascular reconstruction if needed",
                    "Post-operative imaging confirmation",
                    "Multi-disciplinary care coordination"
                ]
            },
            "follow_up": [
                "Monthly clinical visits initially",
                "CT/MRI imaging every 3 months",
                "Tumor marker monitoring",
                "Liver biopsy if indicated",
                "Nutritional assessment and support",
                "Psychological counseling if needed"
            ]
        },
        3: {
            "stage": "Stage 3 - Large Tumor",
            "treatment": "Chemotherapy + Surgical Intervention",
            "additional": "Aggressive treatment with regular monitoring",
            "urgency": "High - Urgent consultation needed",
            "causes": [
                "Advanced cirrhosis",
                "Long-standing hepatitis infection",
                "Alcohol abuse over many years",
                "Non-alcoholic steatohepatitis (NASH)",
                "Primary biliary cirrhosis",
                "Autoimmune hepatitis",
                "Exposure to radiation or chemotherapy",
                "Genetic liver diseases",
                "Chronic inflammation and fibrosis"
            ],
            "diet_plan": {
                "recommended": [
                    "Calorie-controlled diet for weight management",
                    "High-quality protein sources",
                    "Complex carbohydrates for energy",
                    "Essential fatty acids",
                    "Vitamin and mineral supplementation",
                    "Small frequent meals to maintain nutrition",
                    "Hydration with electrolyte balance"
                ],
                "avoid": [
                    "Alcohol in any form",
                    "Raw or undercooked foods",
                    "High-fat dairy products",
                    "Excessive spices and irritants",
                    "Carbonated beverages",
                    "Foods causing gastrointestinal distress",
                    "Over-the-counter supplements without medical approval"
                ]
            },
            "surgery_details": {
                "type": "Major Hepatectomy or Liver Transplant Evaluation",
                "approach": "Open surgery with advanced techniques",
                "duration": "6-10 hours",
                "hospital_stay": "10-14 days",
                "recovery_time": "8-12 weeks",
                "success_rate": "60-80%",
                "processes": [
                    "Extensive pre-operative preparation",
                    "Portal vein embolization if needed",
                    "Multidisciplinary team consultation",
                    "Advanced anesthesia management",
                    "Complex resection techniques",
                    "Vascular and biliary reconstruction",
                    "Temporary liver support if required",
                    "Extended ICU monitoring",
                    "Nutritional and rehabilitation support",
                    "Long-term follow-up care coordination"
                ]
            },
            "follow_up": [
                "Weekly clinical assessments initially",
                "Advanced imaging studies",
                "Comprehensive blood work",
                "Cardiac and pulmonary evaluation",
                "Nutritional optimization",
                "Pain management protocols",
                "Rehabilitation therapy",
                "Support group participation"
            ]
        },
        4: {
            "stage": "Stage 4 - Critical/Metastatic",
            "treatment": "Immediate Specialist Consultation + Palliative Care",
            "additional": "Multi-disciplinary approach required",
            "urgency": "Critical - Immediate medical attention",
            "causes": [
                "Metastatic spread from other cancers",
                "Advanced hepatocellular carcinoma",
                "Untreated chronic liver diseases",
                "Multiple risk factor accumulation",
                "Delayed diagnosis and treatment",
                "Poor response to initial therapies",
                "Underlying severe liver dysfunction",
                "Immune system compromise"
            ],
            "diet_plan": {
                "recommended": [
                    "Easy-to-digest, nutrient-dense foods",
                    "Soft foods if swallowing difficulties",
                    "Protein supplementation",
                    "Calorie-dense foods for weight maintenance",
                    "Frequent small meals",
                    "Oral nutritional supplements",
                    "Fluid intake monitoring"
                ],
                "avoid": [
                    "Hard-to-digest foods",
                    "Foods causing nausea or discomfort",
                    "Excessive fiber if gastrointestinal issues",
                    "Strong odors that trigger nausea",
                    "Foods requiring extensive chewing",
                    "Alcohol and caffeine",
                    "Raw fruits and vegetables if immunocompromised"
                ]
            },
            "surgery_details": {
                "type": "Palliative Procedures or Hospice Care",
                "approach": "Minimally invasive palliative interventions",
                "duration": "1-3 hours",
                "hospital_stay": "Variable - outpatient to extended",
                "recovery_time": "Variable based on procedure",
                "success_rate": "Variable - palliative goals",
                "processes": [
                    "Symptom assessment and management",
                    "Palliative care consultation",
                    "Minimally invasive procedures (RFA, TACE)",
                    "Pain and symptom control",
                    "Nutritional support planning",
                    "Family and patient counseling",
                    "Hospice care coordination",
                    "Quality of life optimization",
                    "End-of-life care planning"
                ]
            },
            "follow_up": [
                "Regular palliative care visits",
                "Symptom management monitoring",
                "Quality of life assessments",
                "Family support and counseling",
                "Nutritional status monitoring",
                "Medication adjustment and review",
                "Advance care planning discussions",
                "Spiritual and emotional support"
            ]
        }
    }
    
    recommendation = recommendations.get(stage, recommendations[1])
    
    # Add disclaimer
    recommendation["disclaimer"] = "AI-generated result. Please consult a medical professional for diagnosis and treatment decisions."
    
    return recommendation
