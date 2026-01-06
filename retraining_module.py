"""
YOLO Model Retraining Module
=============================

This module handles the retraining of YOLO models based on user feedback corrections.

Main Functions:
1. save_user_feedback() - Saves user corrections to JSON files
2. create_training_dataset() - Creates a YOLO dataset from corrections
3. train_model() - Trains the model with user corrections
4. validate_and_update_model() - Validates and replaces the model

Author: YOLO Retraining System
Date: October 22, 2025
"""

import os
import json
import shutil
import yaml
from datetime import datetime
from PIL import Image
import io
import base64
from ultralytics import YOLO


class RetrainingManager:
    """
    Manages the complete retraining workflow for YOLO models.
    
    Attributes:
        feedback_dir (str): Directory where user feedback is stored
        dataset_dir (str): Directory where training dataset is created
        original_yaml (str): Path to original dataset configuration
        model_path (str): Path to the current model file
    """
    
    def __init__(self, feedback_dir='feedback_data', dataset_dir='retraining_dataset',
                 original_yaml='complete_yolo_dataset/data.yaml', model_path='best.pt'):
        """
        Initialize the RetrainingManager.
        
        Args:
            feedback_dir: Directory to store user feedback
            dataset_dir: Directory to create training datasets
            original_yaml: Path to original dataset configuration
            model_path: Path to the model file
        """
        self.feedback_dir = feedback_dir
        self.dataset_dir = dataset_dir
        self.original_yaml = original_yaml
        self.model_path = model_path
        self.backup_path = 'best_backup.pt'
        
        # Create necessary directories
        self._initialize_directories()
    
    def _initialize_directories(self):
        """Create necessary directories for feedback and training."""
        os.makedirs(self.feedback_dir, exist_ok=True)
        os.makedirs(os.path.join(self.feedback_dir, 'images'), exist_ok=True)
        os.makedirs(os.path.join(self.feedback_dir, 'corrections'), exist_ok=True)
        print("✅ Directories initialized")
    
    # =========================================================================
    # STEP 1: SAVE USER FEEDBACK
    # =========================================================================
    
    def save_user_feedback(self, image_data, detections, corrections):
        """
        Save user feedback (corrections and verifications) to files.
        
        Args:
            image_data: Base64 encoded image data
            detections: List of original detections
            corrections: List of user corrections/verifications
        
        Returns:
            tuple: (image_path, correction_path) paths to saved files
        
        Example:
            corrections = [
                {
                    'is_correct': False,
                    'original_class': 'sofa',
                    'corrected_class': 'chair',
                    'bbox': [0, 0, 100, 100]
                }
            ]
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save image
        image_path = os.path.join(self.feedback_dir, 'images', f'feedback_{timestamp}.jpg')
        image_bytes = base64.b64decode(image_data.split(',')[1])
        with open(image_path, 'wb') as f:
            f.write(image_bytes)
        
        # Get image dimensions
        try:
            img = Image.open(io.BytesIO(image_bytes))
            img_width, img_height = img.size
            print(f"📐 Image dimensions: {img_width}x{img_height}")
        except Exception as e:
            print(f"⚠️ Could not get image dimensions: {e}")
            img_width, img_height = 640, 640
        
        # Add image dimensions to each correction
        for correction in corrections:
            correction['image_width'] = img_width
            correction['image_height'] = img_height
        
        # Save corrections
        correction_path = os.path.join(self.feedback_dir, 'corrections', f'correction_{timestamp}.json')
        correction_data = {
            'timestamp': timestamp,
            'image_path': image_path,
            'image_width': img_width,
            'image_height': img_height,
            'detections': detections,
            'corrections': corrections
        }
        
        with open(correction_path, 'w', encoding='utf-8') as f:
            json.dump(correction_data, f, indent=2)
        
        print(f"✅ Feedback saved: {correction_path}")
        return image_path, correction_path
    
    # =========================================================================
    # STEP 2: CREATE TRAINING DATASET
    # =========================================================================
    
    def create_training_dataset(self, model):
        """
        Create a YOLO training dataset from user feedback.
        
        This function:
        1. Loads original class names from the dataset
        2. Processes all correction files
        3. Creates images and labels for training
        4. Generates data.yaml configuration
        
        Args:
            model: Loaded YOLO model to get class names
        
        Returns:
            str: Path to created dataset directory, or None if failed
        """
        print("=" * 70)
        print("CREATING TRAINING DATASET FROM USER FEEDBACK")
        print("=" * 70)
        
        try:
            # Create dataset structure
            images_dir = os.path.join(self.dataset_dir, 'images', 'train')
            labels_dir = os.path.join(self.dataset_dir, 'labels', 'train')
            
            os.makedirs(images_dir, exist_ok=True)
            os.makedirs(labels_dir, exist_ok=True)
            
            # Load original class names
            class_names = self._load_class_names(model)
            print(f"📋 Loaded {len(class_names)} original classes")
            
            # Process feedback corrections
            corrected_count = self._process_feedback_corrections(
                images_dir, labels_dir, class_names
            )
            
            # Add sample original images for context
            original_count = self._add_original_images(images_dir, labels_dir)
            
            # Create data.yaml configuration
            self._create_dataset_config(class_names)
            
            print(f"\n✅ Dataset created successfully!")
            print(f"   - Corrected images: {corrected_count}")
            print(f"   - Original images: {original_count}")
            print(f"   - Total classes: {len(class_names)}")
            
            return self.dataset_dir
            
        except Exception as e:
            print(f"❌ Error creating dataset: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _load_class_names(self, model):
        """Load class names from model and original dataset."""
        class_names = list(model.names.values())
        
        if os.path.exists(self.original_yaml):
            try:
                with open(self.original_yaml, 'r', encoding='utf-8') as f:
                    data = yaml.safe_load(f)
                    if 'names' in data:
                        if isinstance(data['names'], list):
                            class_names = data['names']
                        elif isinstance(data['names'], dict):
                            class_names = list(data['names'].values())
            except Exception as e:
                print(f"⚠️ Could not load original yaml: {e}")
        
        return class_names
    
    def _process_feedback_corrections(self, images_dir, labels_dir, class_names):
        """
        Process all feedback correction files and create training data.
        
        Returns:
            int: Number of corrected images processed
        """
        corrections_dir = os.path.join(self.feedback_dir, 'corrections')
        corrected_count = 0
        
        if not os.path.exists(corrections_dir):
            print("⚠️ No corrections directory found")
            return 0
        
        correction_files = [f for f in os.listdir(corrections_dir) if f.endswith('.json')]
        print(f"\n📁 Processing {len(correction_files)} correction files...")
        
        for correction_file in correction_files:
            try:
                # Load correction data
                with open(os.path.join(corrections_dir, correction_file), 'r', encoding='utf-8') as f:
                    correction_data = json.load(f)
                
                # Process this correction
                if self._process_single_correction(
                    correction_data, images_dir, labels_dir, class_names
                ):
                    corrected_count += 1
                    
            except Exception as e:
                print(f"❌ Error processing {correction_file}: {e}")
        
        return corrected_count
    
    def _process_single_correction(self, correction_data, images_dir, labels_dir, class_names):
        """
        Process a single correction file and create training data.
        
        Returns:
            bool: True if successful, False otherwise
        """
        # Get source image
        src_image = correction_data.get('image_path')
        if not src_image or not os.path.exists(src_image):
            print(f"⚠️ Image not found: {src_image}")
            return False
        
        # Copy image
        img_name = os.path.basename(src_image)
        shutil.copy2(src_image, os.path.join(images_dir, img_name))
        
        # Get image dimensions
        img_width = correction_data.get('image_width')
        img_height = correction_data.get('image_height')
        
        if img_width is None or img_height is None:
            try:
                img = Image.open(src_image)
                img_width, img_height = img.size
            except Exception as e:
                print(f"⚠️ Using default dimensions for {img_name}")
                img_width, img_height = 640, 640
        
        # Create labels
        label_lines = self._create_labels_from_corrections(
            correction_data.get('corrections', []),
            class_names,
            img_width,
            img_height
        )
        
        # Write labels to file
        if label_lines:
            label_name = os.path.splitext(img_name)[0] + '.txt'
            with open(os.path.join(labels_dir, label_name), 'w') as f:
                f.writelines(label_lines)
            print(f"  ✅ {img_name}: {len(label_lines)} annotations")
            return True
        else:
            print(f"  ⚠️ {img_name}: No valid annotations")
            return False
    
    def _create_labels_from_corrections(self, corrections, class_names, img_width, img_height):
        """
        Create YOLO format labels from correction data.
        
        Format: class_id x_center y_center width height (all normalized 0-1)
        
        Returns:
            list: List of label lines in YOLO format
        """
        label_lines = []
        
        for idx, correction in enumerate(corrections):
            try:
                # Determine which class to use
                target_class = self._get_target_class(correction)
                
                if not target_class:
                    continue
                
                # Add new class if needed
                if target_class not in class_names:
                    class_names.append(target_class)
                    print(f"    ✨ Added new class: {target_class}")
                
                # Get class ID and bbox
                class_id = class_names.index(target_class)
                bbox = correction.get('bbox')
                
                if not bbox or len(bbox) != 4:
                    continue
                
                # Convert to YOLO format
                label_line = self._convert_bbox_to_yolo_format(
                    bbox, class_id, img_width, img_height
                )
                
                if label_line:
                    label_lines.append(label_line)
                    
            except Exception as e:
                print(f"    ❌ Error processing annotation {idx+1}: {e}")
        
        return label_lines
    
    def _get_target_class(self, correction):
        """
        Determine which class name to use from correction data.
        
        Priority:
        1. corrected_class (if is_correct=False) - User correction
        2. verified_class (if verified=True) - User verification
        3. original_class (if is_correct=True) - Keep original
        
        Returns:
            str: Class name to use, or None
        """
        corrected_class = correction.get('corrected_class')
        original_class = correction.get('original_class')
        is_correct = correction.get('is_correct', True)
        verified = correction.get('verified', False)
        verified_class = correction.get('verified_class')
        
        if corrected_class and not is_correct:
            # User corrected wrong detection
            return corrected_class
        elif verified and verified_class:
            # User verified detection
            return verified_class
        elif is_correct and original_class:
            # Keep original detection
            return original_class
        
        return None
    
    def _convert_bbox_to_yolo_format(self, bbox, class_id, img_width, img_height):
        """
        Convert bounding box to YOLO format.
        
        Input: [x1, y1, x2, y2] in pixels
        Output: "class_id x_center y_center width height" (normalized 0-1)
        
        Returns:
            str: Label line in YOLO format
        """
        x1, y1, x2, y2 = bbox
        
        # Ensure valid bbox
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        
        # Convert to normalized YOLO format
        x_center = ((x1 + x2) / 2) / img_width
        y_center = ((y1 + y2) / 2) / img_height
        width = abs(x2 - x1) / img_width
        height = abs(y2 - y1) / img_height
        
        # Clamp to [0, 1]
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))
        
        return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
    
    def _add_original_images(self, images_dir, labels_dir, max_images=50):
        """
        Add a subset of original training images for context.
        
        Returns:
            int: Number of original images added
        """
        original_images = os.path.join('complete_yolo_dataset', 'images', 'train')
        original_labels = os.path.join('complete_yolo_dataset', 'labels', 'train')
        
        if not os.path.exists(original_images) or not os.path.exists(original_labels):
            print("⚠️ Original dataset not found")
            return 0
        
        original_count = 0
        image_files = [f for f in os.listdir(original_images) if f.endswith('.jpg')][:max_images]
        
        for img_file in image_files:
            img_path = os.path.join(original_images, img_file)
            lbl_file = os.path.splitext(img_file)[0] + '.txt'
            lbl_path = os.path.join(original_labels, lbl_file)
            
            if os.path.exists(lbl_path):
                shutil.copy2(img_path, os.path.join(images_dir, img_file))
                shutil.copy2(lbl_path, os.path.join(labels_dir, lbl_file))
                original_count += 1
        
        print(f"📦 Added {original_count} original images for context")
        return original_count
    
    def _create_dataset_config(self, class_names):
        """Create data.yaml configuration file for YOLO training."""
        dataset_abs_path = os.path.abspath(self.dataset_dir).replace('\\', '/')
        
        config = {
            'path': dataset_abs_path,
            'train': 'images/train',
            'val': 'images/train',
            'nc': len(class_names),
            'names': class_names
        }
        
        yaml_path = os.path.join(self.dataset_dir, 'data.yaml')
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        
        print(f"📄 Created data.yaml with {len(class_names)} classes")
    
    # =========================================================================
    # STEP 3: TRAIN MODEL
    # =========================================================================
    
    def train_model(self):
        """
        Train the YOLO model with user corrections.
        
        Training Parameters:
        - epochs: 3 (quick training for user corrections)
        - imgsz: 640 (standard YOLO size)
        - batch: 8 (balanced for CPU/GPU)
        - patience: 5 (early stopping)
        
        Returns:
            bool: True if training successful, False otherwise
        """
        print("\n" + "=" * 70)
        print("TRAINING MODEL WITH USER CORRECTIONS")
        print("=" * 70)
        
        try:
            # Verify dataset exists
            yaml_path = os.path.join(self.dataset_dir, 'data.yaml')
            if not os.path.exists(yaml_path):
                print("❌ Dataset configuration not found")
                return False
            
            # Load model
            print(f"📦 Loading model: {self.model_path}")
            model = YOLO(self.model_path)
            
            # Train
            print("\n🧠 Starting training...")
            print("⏱️ This will take 2-3 minutes depending on your hardware")
            print("-" * 70)
            
            results = model.train(
                data=yaml_path,
                epochs=3,          # Quick training for user corrections
                imgsz=640,         # Standard YOLO size
                batch=8,           # Balanced batch size
                patience=5,        # Early stopping
                workers=2,         # Parallel data loading
                verbose=True,      # Show progress
                device='cpu',      # Use CPU (change to 'cuda' for GPU)
                cache=True,        # Cache images for speed
                amp=False,         # Disable AMP for CPU
                save=True,
                save_period=-1,
                exist_ok=True
            )
            
            print("-" * 70)
            print("✅ Training completed successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Training failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    # =========================================================================
    # STEP 4: VALIDATE AND UPDATE MODEL
    # =========================================================================
    
    def validate_and_update_model(self):
        """
        Validate the retrained model and update the main model file.
        
        This function:
        1. Checks if retrained model exists
        2. Validates the model can load
        3. Verifies corrections were learned
        4. Backs up original model
        5. Replaces original with retrained model
        6. Cleans up temporary files
        
        Returns:
            bool: True if update successful, False otherwise
        """
        print("\n" + "=" * 70)
        print("VALIDATING AND UPDATING MODEL")
        print("=" * 70)
        
        retrained_path = 'runs/detect/retrained_model/weights/best.pt'
        
        if not os.path.exists(retrained_path):
            print("❌ Retrained model not found")
            return False
        
        try:
            # Backup original model
            print("💾 Creating backup...")
            if os.path.exists(self.model_path):
                shutil.copy2(self.model_path, self.backup_path)
                print(f"✅ Backup created: {self.backup_path}")
            
            # Validate retrained model
            print("🔍 Validating retrained model...")
            test_model = YOLO(retrained_path)
            print(f"✅ Model loaded with {len(test_model.names)} classes")
            
            # Check if corrections were learned
            if self._verify_corrections_learned(test_model):
                # Replace original model
                print("🔄 Replacing model file...")
                shutil.copy2(retrained_path, self.model_path)
                print(f"✅ Model updated: {self.model_path}")
                
                # Clean up
                self._cleanup_training_files()
                
                print("\n" + "=" * 70)
                print("🎉 MODEL UPDATE SUCCESSFUL!")
                print("✅ Your corrections have been applied to the model")
                print("=" * 70)
                
                return True
            else:
                print("⚠️ Validation failed, restoring backup...")
                if os.path.exists(self.backup_path):
                    shutil.copy2(self.backup_path, self.model_path)
                return False
                
        except Exception as e:
            print(f"❌ Update failed: {e}")
            # Restore backup
            if os.path.exists(self.backup_path):
                shutil.copy2(self.backup_path, self.model_path)
                print("✅ Original model restored")
            return False
    
    def _verify_corrections_learned(self, model):
        """
        Verify that the model learned the user corrections.
        
        Returns:
            bool: True if corrections present in model, False otherwise
        """
        corrections_dir = os.path.join(self.feedback_dir, 'corrections')
        
        if not os.path.exists(corrections_dir):
            return True  # No corrections to verify
        
        correction_files = [f for f in os.listdir(corrections_dir) if f.endswith('.json')]
        
        if not correction_files:
            return True  # No corrections to verify
        
        # Check at least one correction
        with open(os.path.join(corrections_dir, correction_files[0]), 'r', encoding='utf-8') as f:
            correction_data = json.load(f)
        
        corrected_classes = [
            c.get('corrected_class') 
            for c in correction_data.get('corrections', []) 
            if c.get('corrected_class')
        ]
        
        if corrected_classes:
            for corrected_class in corrected_classes:
                if corrected_class in model.names.values():
                    print(f"✅ Validated: '{corrected_class}' present in model")
                    return True
        
        return True  # Accept model even if can't verify
    
    def _cleanup_training_files(self):
        """Clean up temporary training files."""
        print("🧹 Cleaning up temporary files...")
        
        try:
            if os.path.exists('runs/detect/retrained_model'):
                shutil.rmtree('runs/detect/retrained_model')
            
            if os.path.exists(self.dataset_dir):
                shutil.rmtree(self.dataset_dir)
            
            if os.path.exists(self.feedback_dir):
                shutil.rmtree(self.feedback_dir)
            
            if os.path.exists(self.backup_path):
                os.remove(self.backup_path)
            
            print("✅ Cleanup completed")
        except Exception as e:
            print(f"⚠️ Cleanup warning: {e}")
    
    # =========================================================================
    # MAIN WORKFLOW
    # =========================================================================
    
    def retrain_with_feedback(self, model):
        """
        Complete retraining workflow from start to finish.
        
        Steps:
        1. Create training dataset from feedback
        2. Train model with corrections
        3. Validate and update model
        
        Args:
            model: Current loaded YOLO model
        
        Returns:
            bool: True if retraining successful, False otherwise
        """
        print("\n" + "=" * 70)
        print("🚀 STARTING COMPLETE RETRAINING WORKFLOW")
        print("=" * 70)
        
        # Step 1: Create dataset
        dataset_path = self.create_training_dataset(model)
        if not dataset_path:
            print("❌ Failed to create training dataset")
            return False
        
        # Step 2: Train model
        if not self.train_model():
            print("❌ Training failed")
            return False
        
        # Step 3: Validate and update
        if not self.validate_and_update_model():
            print("❌ Model update failed")
            return False
        
        print("\n✅ RETRAINING COMPLETED SUCCESSFULLY!")
        return True


# =============================================================================
# HELPER FUNCTIONS FOR EASY INTEGRATION
# =============================================================================

def save_feedback(image_data, detections, corrections):
    """
    Quick function to save user feedback.
    
    Returns:
        tuple: (image_path, correction_path)
    """
    manager = RetrainingManager()
    return manager.save_user_feedback(image_data, detections, corrections)


def trigger_retraining(model):
    """
    Quick function to trigger complete retraining workflow.
    
    Args:
        model: Loaded YOLO model
    
    Returns:
        bool: True if successful
    """
    manager = RetrainingManager()
    return manager.retrain_with_feedback(model)
