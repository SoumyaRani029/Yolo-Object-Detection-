#!/usr/bin/env python3
"""
Indoor Object Detection Web Application with Built-in Retraining
Using trained YOLOv8 model for real-time object detection
"""

import os
import io
import base64
import webbrowser
import threading
import time
import json
import shutil
import yaml
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np
import sys
import subprocess

# Fix Windows console encoding issues
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())
    sys.stderr = codecs.getwriter("utf-8")(sys.stderr.detach())

app = Flask(__name__)

# Global model variable
model = None

# Feedback system variables
feedback_data = {}
feedback_dir = 'feedback_data'

def initialize_feedback_system():
    """Initialize feedback data directories"""
    global feedback_dir
    os.makedirs(feedback_dir, exist_ok=True)
    os.makedirs(os.path.join(feedback_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(feedback_dir, 'corrections'), exist_ok=True)
    print("Feedback system initialized")

def save_feedback_data(image_data, detections, corrections):
    """Save feedback data to files"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save image
    image_path = os.path.join(feedback_dir, 'images', f'feedback_{timestamp}.jpg')
    image_bytes = base64.b64decode(image_data.split(',')[1])
    with open(image_path, 'wb') as f:
        f.write(image_bytes)
    
    # Save corrections
    correction_path = os.path.join(feedback_dir, 'corrections', f'correction_{timestamp}.json')
    correction_data = {
        'timestamp': timestamp,
        'image_path': image_path,
        'detections': detections,
        'corrections': corrections
    }
    
    with open(correction_path, 'w') as f:
        json.dump(correction_data, f, indent=2)
    
    return image_path, correction_path

def process_feedback_corrections(correction_files, corrections_dir):
    """Process feedback corrections and convert them to YOLO format for smart learning"""
    print("Processing feedback corrections for smart learning...")
    print("Note: These are NEW images uploaded by users, not from the original dataset")
    
    feedback_images = []
    feedback_labels = []
    learning_insights = []
    
    for correction_file in correction_files:
        try:
            with open(os.path.join(corrections_dir, correction_file), 'r') as f:
                correction_data = json.load(f)
            
            image_path = correction_data['image_path']
            corrections = correction_data['corrections']
            
            # Check if image file exists (this is a NEW user-uploaded image)
            if not os.path.exists(image_path):
                print(f"Warning: User-uploaded image not found: {image_path}")
                print(f"This is expected - user images are temporary and may be cleaned up")
                print(f"Skipping correction file: {correction_file}")
                continue
            
            # Create YOLO format labels for this image
            yolo_labels = []
            image_insights = []
            
            for correction in corrections:
                if correction.get('corrected_class'):
                    # User provided a correction - this is valuable learning data!
                    bbox = correction['bbox']
                    original_class = correction.get('original_class', 'unknown')
                    corrected_class = correction['corrected_class']
                    
                    print(f"Learning from correction: '{original_class}' → '{corrected_class}'")
                    
                    # Store learning insight
                    image_insights.append({
                        'original_class': original_class,
                        'corrected_class': corrected_class,
                        'learning_type': 'correction'
                    })
                    
                    # Convert bbox to YOLO format (normalized coordinates)
                    try:
                        from PIL import Image
                        with Image.open(image_path) as img:
                            img_width, img_height = img.size
                        
                        # Convert to YOLO format
                        x1, y1, x2, y2 = bbox
                        x_center = (x1 + x2) / 2 / img_width
                        y_center = (y1 + y2) / 2 / img_height
                        width = (x2 - x1) / img_width
                        height = (y2 - y1) / img_height
                        
                        # Clamp to [0, 1]
                        x_center = max(0, min(1, x_center))
                        y_center = max(0, min(1, y_center))
                        width = max(0, min(1, width))
                        height = max(0, min(1, height))
                        
                        # Get class ID for corrected class
                        class_id = get_class_id_for_name(corrected_class)
                        
                        yolo_labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
                        
                        print(f"  → Added training sample: {corrected_class} (class_id: {class_id})")
                        
                    except Exception as e:
                        print(f"Error processing correction for {image_path}: {e}")
                        continue
                
                elif correction.get('verified'):
                    # User verified this detection as correct - also valuable!
                    bbox = correction['bbox']
                    verified_class = correction.get('verified_class', correction.get('original_class'))
                    
                    print(f"Learning from verification: '{verified_class}' is correct")
                    
                    # Store learning insight
                    image_insights.append({
                        'verified_class': verified_class,
                        'learning_type': 'verification'
                    })
                    
                    try:
                        from PIL import Image
                        with Image.open(image_path) as img:
                            img_width, img_height = img.size
                        
                        # Convert to YOLO format
                        x1, y1, x2, y2 = bbox
                        x_center = (x1 + x2) / 2 / img_width
                        y_center = (y1 + y2) / 2 / img_height
                        width = (x2 - x1) / img_width
                        height = (y2 - y1) / img_height
                        
                        # Clamp to [0, 1]
                        x_center = max(0, min(1, x_center))
                        y_center = max(0, min(1, y_center))
                        width = max(0, min(1, width))
                        height = max(0, min(1, height))
                        
                        class_id = get_class_id_for_name(verified_class)
                        yolo_labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
                        
                        print(f"  → Added training sample: {verified_class} (class_id: {class_id})")
                        
                    except Exception as e:
                        print(f"Error processing verification for {image_path}: {e}")
                        continue
            
            if yolo_labels:
                feedback_images.append(image_path)
                feedback_labels.append(yolo_labels)
                learning_insights.append({
                    'image_path': image_path,
                    'insights': image_insights
                })
                print(f"✓ Processed {len(yolo_labels)} learning samples from {correction_file}")
            else:
                print(f"No valid corrections found in {correction_file}")
        
        except Exception as e:
            print(f"Error processing {correction_file}: {e}")
            continue
    
    # Print learning summary
    if learning_insights:
        print(f"\n📚 Learning Summary:")
        print(f"  - Total images with feedback: {len(learning_insights)}")
        print(f"  - Total learning samples: {sum(len(insight['insights']) for insight in learning_insights)}")
        
        # Count correction types
        corrections_count = sum(1 for insight in learning_insights 
                               for i in insight['insights'] 
                               if i.get('learning_type') == 'correction')
        verifications_count = sum(1 for insight in learning_insights 
                                 for i in insight['insights'] 
                                 if i.get('learning_type') == 'verification')
        
        print(f"  - Corrections: {corrections_count}")
        print(f"  - Verifications: {verifications_count}")
        print(f"  - Model will learn to better distinguish between similar objects!")
    
    return feedback_images, feedback_labels

def get_class_id_for_name(class_name):
    """Get class ID for a given class name"""
    # Load the class mapping from the original dataset
    try:
        with open('complete_yolo_dataset/data.yaml', 'r') as f:
            import yaml
            data_config = yaml.safe_load(f)
        
        class_names = data_config.get('names', [])
        if isinstance(class_names, dict):
            # Convert dict to list if needed
            class_names = list(class_names.values())
        
        if class_name in class_names:
            return class_names.index(class_name)
        else:
            # If class not found, add it to the end
            print(f"Warning: Class '{class_name}' not found in dataset. Adding as new class.")
            return len(class_names)
    
    except Exception as e:
        print(f"Error loading class mapping: {e}")
        # Fallback: return 0 for unknown classes
        return 0

def create_enhanced_dataset(feedback_images, feedback_labels):
    """Create enhanced dataset with smart feedback corrections for better learning"""
    print("Creating enhanced dataset with smart feedback corrections...")
    print("Note: Adding NEW user-uploaded images with corrections to training dataset")
    
    # Create temporary enhanced dataset directory
    enhanced_data_dir = 'enhanced_dataset'
    os.makedirs(enhanced_data_dir, exist_ok=True)
    os.makedirs(os.path.join(enhanced_data_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(enhanced_data_dir, 'labels'), exist_ok=True)
    
    # Copy original dataset
    original_data_dir = 'complete_yolo_dataset'
    if os.path.exists(original_data_dir):
        print("Copying original dataset...")
        for item in os.listdir(original_data_dir):
            src = os.path.join(original_data_dir, item)
            dst = os.path.join(enhanced_data_dir, item)
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
    
    # Add NEW user-uploaded images with corrections
    print("Adding NEW user-uploaded images with corrections to dataset...")
    feedback_count = 0
    
    for i, (image_path, labels) in enumerate(zip(feedback_images, feedback_labels)):
        try:
            # Check if source image exists (this is a NEW user-uploaded image)
            if not os.path.exists(image_path):
                print(f"Warning: User-uploaded image not found: {image_path}")
                print(f"This is expected - user images may be temporary")
                print(f"Skipping feedback correction {i}")
                continue
            
            # Copy image with descriptive name
            image_filename = f"user_correction_{i:06d}.jpg"
            dst_image = os.path.join(enhanced_data_dir, 'images', image_filename)
            shutil.copy2(image_path, dst_image)
            
            # Create label file with enhanced annotations
            label_filename = f"user_correction_{i:06d}.txt"
            label_path = os.path.join(enhanced_data_dir, 'labels', label_filename)
            
            with open(label_path, 'w') as f:
                for label in labels:
                    f.write(label + '\n')
            
            feedback_count += 1
            print(f"✓ Added user correction: {image_filename} ({len(labels)} annotations)")
        
        except Exception as e:
            print(f"Error adding feedback correction {i}: {e}")
            continue
    
    # Update data.yaml with enhanced configuration
    try:
        with open(os.path.join(enhanced_data_dir, 'data.yaml'), 'r') as f:
            import yaml
            data_config = yaml.safe_load(f)
        
        # Update paths
        data_config['path'] = os.path.abspath(enhanced_data_dir)
        data_config['train'] = 'images'
        data_config['val'] = 'images'
        
        # Add metadata about feedback
        data_config['feedback_info'] = {
            'user_corrections': feedback_count,
            'enhanced_learning': True,
            'description': 'Dataset enhanced with user feedback corrections'
        }
        
        with open(os.path.join(enhanced_data_dir, 'data.yaml'), 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
        
        print(f"\n🎯 Enhanced Dataset Summary:")
        print(f"  - Original dataset: {len(os.listdir(os.path.join(enhanced_data_dir, 'images'))) - feedback_count} images")
        print(f"  - User corrections: {feedback_count} images")
        print(f"  - Total training images: {len(os.listdir(os.path.join(enhanced_data_dir, 'images')))}")
        print(f"  - Model will learn from user feedback to improve similar object detection!")
        
        print("Enhanced dataset created successfully!")
        return enhanced_data_dir
    
    except Exception as e:
        print(f"Error updating data.yaml: {e}")
        return None

def simple_retrain():
    """Simple retraining on original dataset without feedback"""
    try:
        print("Starting simple retraining on original dataset...")
        
        # Load current model for retraining
        retrain_model = YOLO('best.pt')
        print(f"Model loaded with {len(retrain_model.names)} classes")
        
        # Use original dataset for retraining
        data_yaml = 'complete_yolo_dataset/data.yaml'
        if not os.path.exists(data_yaml):
            print(f"Original dataset not found at {data_yaml}")
            return False
        
        print(f"Starting retraining on original dataset: {data_yaml}")
        
        # Perform ultra-fast retraining with minimal parameters
        print("🚀 Using ultra-fast retraining mode to avoid timeouts...")
        results = retrain_model.train(
            data=data_yaml,
            epochs=1,  # Single epoch
            imgsz=416,  # Smaller image size for speed
            batch=16,  # Larger batch for speed
            device='cpu',
            project='simple_retrain',
            name='basic_retrain',
            exist_ok=True,
            save=True,
            verbose=False,  # Less verbose for speed
            # Ultra-fast settings
            patience=0,  # No patience - finish immediately
            augment=False,  # No augmentation
            mixup=0.0,  # No mixup
            copy_paste=0.0,  # No copy-paste
            # Additional speed optimizations
            cache=True,  # Cache dataset for speed
            workers=1,  # Single worker for stability
            close_mosaic=0,  # No mosaic augmentation
            # Skip validation for speed
            val=False
        )
        
        print("Simple retraining completed!")
        
        # Copy the new model
        new_model_path = 'simple_retrain/basic_retrain/weights/best.pt'
        if os.path.exists(new_model_path):
            shutil.copy2(new_model_path, 'best.pt')
            print("Model updated successfully!")
            
            # Create flag file
            with open('model_updated.flag', 'w') as f:
                f.write('model_updated')
            
            # Clean up
            if os.path.exists('simple_retrain'):
                shutil.rmtree('simple_retrain')
            
            return True
        else:
            print("New model not found!")
            return False
            
    except Exception as e:
        print(f"Error during simple retraining: {e}")
        return False

def apply_learned_corrections(detections, image_path):
    """Apply learned corrections from user feedback to current detections"""
    try:
        # Load feedback history
        feedback_file = os.path.join(feedback_dir, 'feedback.json')
        if not os.path.exists(feedback_file):
            return detections
        
        with open(feedback_file, 'r') as f:
            all_feedback = json.load(f)
        
        # Build correction rules from feedback
        correction_rules = {}  # Format: {wrong_class: {correct_class: count}}
        
        for feedback in all_feedback:
            if not feedback['is_correct'] and feedback['correct_class']:
                original_class = feedback.get('class_name', '')
                correct_class = feedback['correct_class']
                
                if original_class and correct_class:
                    if original_class not in correction_rules:
                        correction_rules[original_class] = {}
                    
                    if correct_class not in correction_rules[original_class]:
                        correction_rules[original_class][correct_class] = 0
                    
                    correction_rules[original_class][correct_class] += 1
        
        # Apply corrections to current detections
        corrected_detections = []
        for detection in detections:
            original_class = detection['class_name']
            
            # Check if we have learned corrections for this class
            if original_class in correction_rules:
                corrections = correction_rules[original_class]
                most_common_correction = max(corrections.items(), key=lambda x: x[1])
                correct_class, count = most_common_correction
                
                # Apply correction if we have enough evidence (at least 2 corrections)
                if count >= 2:
                    print(f"✨ CORRECTION APPLIED: {original_class} → {correct_class} (based on {count} user corrections)")
                    detection['class_name'] = correct_class
                    detection['corrected'] = True
                    detection['correction_confidence'] = count
            
            corrected_detections.append(detection)
        
        return corrected_detections
        
    except Exception as e:
        print(f"❌ Error applying corrections: {e}")
        return detections

def create_retraining_dataset():
    """Creates YOLO dataset structure for retraining"""
    try:
        # Create retraining dataset structure
        retraining_dir = 'retraining_dataset'
        images_dir = os.path.join(retraining_dir, 'images', 'train')
        labels_dir = os.path.join(retraining_dir, 'labels', 'train')
        
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(labels_dir, exist_ok=True)
        
        # Copy original dataset
        original_images = os.path.join('complete_yolo_dataset', 'images', 'train')
        original_labels = os.path.join('complete_yolo_dataset', 'labels', 'train')
        
        if os.path.exists(original_images):
            for img_file in os.listdir(original_images):
                if img_file.endswith('.jpg'):
                    shutil.copy2(os.path.join(original_images, img_file), 
                               os.path.join(images_dir, img_file))
        
        if os.path.exists(original_labels):
            for lbl_file in os.listdir(original_labels):
                if lbl_file.endswith('.txt'):
                    shutil.copy2(os.path.join(original_labels, lbl_file), 
                               os.path.join(labels_dir, lbl_file))
        
        # Add feedback corrections
        corrections_dir = os.path.join(feedback_dir, 'corrections')
        if os.path.exists(corrections_dir):
            for correction_file in os.listdir(corrections_dir):
                if correction_file.endswith('.json'):
                    with open(os.path.join(corrections_dir, correction_file), 'r') as f:
                        correction_data = json.load(f)
                    
                    # Copy corrected image
                    src_image = correction_data['image_path']
                    if os.path.exists(src_image):
                        img_name = os.path.basename(src_image)
                        shutil.copy2(src_image, os.path.join(images_dir, img_name))
                        
                        # Create corrected labels
                        label_name = os.path.splitext(img_name)[0] + '.txt'
                        with open(os.path.join(labels_dir, label_name), 'w') as f:
                            for correction in correction_data['corrections']:
                                if correction.get('is_correct', True):
                                    # Use original detection
                                    bbox = correction['bbox']
                                    class_id = correction['class_id']
                                    f.write(f"{class_id} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n")
                                else:
                                    # Use corrected detection if available
                                    if 'corrected_bbox' in correction and 'corrected_class_id' in correction:
                                        bbox = correction['corrected_bbox']
                                        class_id = correction['corrected_class_id']
                                        f.write(f"{class_id} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n")
                                    else:
                                        # Fallback to original detection
                                        bbox = correction['bbox']
                                        class_id = correction['class_id']
                                        f.write(f"{class_id} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n")
        
        # Create data.yaml
        data_yaml_content = f'''path: {os.path.abspath(retraining_dir)}
train: images/train
val: images/train
nc: {len(model.names)}
names: {list(model.names.values())}'''
        
        with open(os.path.join(retraining_dir, 'data.yaml'), 'w') as f:
            f.write(data_yaml_content)
        
        print(f"✅ Retraining dataset created at: {retraining_dir}")
        return retraining_dir
        
    except Exception as e:
        print(f"❌ Error creating retraining dataset: {e}")
        return None

def trigger_retraining():
    """Trigger model retraining with learned corrections"""
    try:
        print("🚀 Starting smart retraining with learned corrections...")
        
        # Create retraining dataset
        dataset_path = create_retraining_dataset()
        if not dataset_path:
            print("❌ Failed to create retraining dataset")
            return False
        
        # Load current model
        training_model = YOLO('best.pt')
        print(f"Model loaded with {len(training_model.names)} classes")
        
        # Perform retraining with learned corrections
        print("🧠 Training with learned corrections...")
        results = training_model.train(
            data=os.path.join(dataset_path, 'data.yaml'),
            epochs=5,           # Fixed 5 epochs
            imgsz=640,         # Image size
            batch=8,           # Batch size
            name='retrained_model',
            project='runs/detect',
            patience=3,        # Early stopping
            workers=1,         # Single worker
            verbose=True,
            device='cpu'       # Use CPU for compatibility
        )
        
        # Validate and update model
        retrained_model_path = 'runs/detect/retrained_model/weights/best.pt'
        original_model_path = 'best.pt'
        
        if os.path.exists(retrained_model_path):
            # Test the retrained model on a few images
            test_model = YOLO(retrained_model_path)
            
            # Test on feedback images if available
            test_images = []
            corrections_dir = os.path.join(feedback_dir, 'corrections')
            if os.path.exists(corrections_dir):
                for correction_file in os.listdir(corrections_dir):
                    if correction_file.endswith('.json'):
                        with open(os.path.join(corrections_dir, correction_file), 'r') as f:
                            correction_data = json.load(f)
                        test_images.append(correction_data['image_path'])
            
            # Validation logic
            if test_images:
                total_detections = 0
                for test_img in test_images[:2]:  # Test on 2 images
                    if os.path.exists(test_img):
                        test_results = test_model(test_img, conf=0.15)
                        detections = len(test_results[0].boxes) if test_results[0].boxes is not None else 0
                        total_detections += detections
                
                if total_detections > 0:
                    # Use retrained model
                    shutil.copy2(retrained_model_path, original_model_path)
                    print("✅ Model updated with learned corrections!")
                    
                    # Create flag file
                    with open('model_updated.flag', 'w') as f:
                        f.write('model_updated')
                    
                    # Clean up
                    shutil.rmtree('runs/detect/retrained_model')
                    shutil.rmtree(dataset_path)
                    if os.path.exists('feedback_data'):
                        shutil.rmtree('feedback_data')
                    
                    return True
                else:
                    # Remove corrupted model, use original
                    shutil.rmtree('runs/detect/retrained_model')
                    print("⚠️ Retrained model validation failed, keeping original model")
                    return False
            else:
                # No test images, use retrained model
                shutil.copy2(retrained_model_path, original_model_path)
                print("✅ Model updated with learned corrections!")
                
                # Create flag file
                with open('model_updated.flag', 'w') as f:
                    f.write('model_updated')
                
                # Clean up
                shutil.rmtree('runs/detect/retrained_model')
                shutil.rmtree(dataset_path)
                if os.path.exists('feedback_data'):
                    shutil.rmtree('feedback_data')
                
                return True
        else:
            print("❌ Retrained model not found")
            return False
            
    except Exception as e:
        print(f"❌ Error during retraining: {e}")
        return False

def reload_model():
    """Reload the model after retraining"""
    global model
    try:
        model = YOLO('best.pt')
        print("Model reloaded successfully")
        return True
    except Exception as e:
        print(f"Error reloading model: {e}")
        return False

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    """Handle image upload and detection"""
    global model
    
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image provided'})
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No image selected'})
        
        # Get confidence threshold
        confidence = float(request.form.get('confidence', 0.25))
        
        # Read image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to OpenCV format
        img_array = np.array(image)
        if len(img_array.shape) == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Run detection
        if model is None:
            return jsonify({'success': False, 'error': 'Model not loaded'})
        
        results = model(img_array, conf=confidence)
        
        # Process results and apply learned corrections
        detections = []
        img_with_boxes = img_array.copy()
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    class_name = model.names[cls]
                    
                    # Store detection info
                    detection = {
                        'class': class_name,
                        'class_name': class_name,  # Add for learned corrections
                        'confidence': float(conf),
                        'bbox': [float(x1), float(y1), float(x2), float(y2)]
                    }
                    detections.append(detection)
        
        # Apply learned corrections to detections
        corrected_detections = apply_learned_corrections(detections, str(file.filename))
        
        # Draw corrected detections
        for detection in corrected_detections:
            bbox = detection['bbox']
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            
            # Choose color based on whether correction was applied
            if detection.get('corrected', False):
                color = (0, 255, 255)  # Yellow for corrected
                label = f"{detection['class_name']}: {detection['confidence']:.2f} (CORRECTED)"
            else:
                color = (0, 255, 0)  # Green for original
                label = f"{detection['class_name']}: {detection['confidence']:.2f}"
            
            # Draw bounding box
            cv2.rectangle(img_with_boxes, (x1, y1), (x2, y2), color, 2)
            
            # Draw label with confidence
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            # Draw label background
            cv2.rectangle(img_with_boxes, (x1, y1 - label_size[1] - 10), 
                        (x1 + label_size[0], y1), color, -1)
            
            # Draw label text
            cv2.putText(img_with_boxes, label, (x1, y1 - 5), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Convert image with bounding boxes back to base64 for display
        _, buffer = cv2.imencode('.jpg', img_with_boxes)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image': img_base64,
            'detections': corrected_detections,
            'count': len(corrected_detections)
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/feedback', methods=['POST'])
def submit_feedback():
    """Handle feedback submission"""
    try:
        data = request.json
        
        image_data = data.get('image_data')
        detections = data.get('detections', [])
        corrections = data.get('corrections', [])
        
        if not image_data or not corrections:
            return jsonify({'success': False, 'error': 'Missing required data'})
        
        # Save feedback data
        image_path, correction_path = save_feedback_data(image_data, detections, corrections)
        
        # Check if corrections were provided and trigger retraining
        has_corrections = any(correction.get('corrected_class') for correction in corrections)
        has_verified = any(correction.get('verified') for correction in corrections)
        feedback_count = len([f for f in os.listdir(os.path.join(feedback_dir, 'corrections')) if f.endswith('.json')])
        
        print(f"Has corrections: {has_corrections}")
        print(f"Has verified detections: {has_verified}")
        print(f"Corrections details: {[c.get('corrected_class') for c in corrections]}")
        print(f"Verified details: {[c.get('verified_class') for c in corrections]}")
        print(f"Full corrections data: {corrections}")
        
        if has_corrections:
            # Trigger immediate retraining for corrections
            retrain_status = trigger_retraining()
            
            message = f'Feedback saved. Retraining started immediately due to corrections.'
            if has_verified:
                message += f' Also saved {sum(1 for c in corrections if c.get("verified"))} verified detections.'
            
            return jsonify({
                'success': True,
                'message': message,
                'retraining_triggered': retrain_status,
                'image_path': image_path,
                'correction_path': correction_path,
                'feedback_count': feedback_count,
                'verified_count': sum(1 for c in corrections if c.get('verified'))
            })
        else:
            # Just save feedback without retraining
            message = f'Feedback saved.'
            if has_verified:
                message += f' Saved {sum(1 for c in corrections if c.get("verified"))} verified detections.'
            else:
                message += ' No corrections or verifications provided.'
            
            return jsonify({
                'success': True,
                'message': message,
                'retraining_triggered': False,
                'image_path': image_path,
                'correction_path': correction_path,
                'feedback_count': feedback_count,
                'verified_count': sum(1 for c in corrections if c.get('verified'))
            })
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/reload_model', methods=['POST'])
def reload_model_endpoint():
    """Reload model endpoint"""
    success = reload_model()
    return jsonify({'success': success})

@app.route('/health')
def health_check():
    """Health check endpoint"""
    model_loaded = model is not None
    
    # Check if model was updated
    model_updated = os.path.exists('model_updated.flag')
    if model_updated:
        os.remove('model_updated.flag')
    
    return jsonify({
        'status': 'healthy' if model_loaded else 'model_not_loaded',
        'model_loaded': model_loaded,
        'model_updated': model_updated
    })

@app.route('/test')
def test_endpoint():
    """Test endpoint to verify server is working"""
    return jsonify({
        'success': True,
        'message': 'Server is working correctly',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/retrain', methods=['POST'])
def manual_retrain():
    """Manual retraining endpoint triggered by user"""
    try:
        # Check if we have feedback data
        feedback_dir = 'feedback_data'
        corrections_dir = os.path.join(feedback_dir, 'corrections')
        
        if not os.path.exists(corrections_dir):
            return jsonify({
                'success': False, 
                'message': 'No feedback data found. Please provide feedback first.'
            })
        
        correction_files = [f for f in os.listdir(corrections_dir) if f.endswith('.json')]
        if len(correction_files) == 0:
            return jsonify({
                'success': False, 
                'message': 'No correction files found. Please provide feedback first.'
            })
        
        # Trigger retraining directly in Flask
        print("Manual retraining triggered by user...")
        retrain_success = trigger_retraining()
        
        if retrain_success:
            return jsonify({
                'success': True,
                'message': f'Retraining completed successfully! Processed {len(correction_files)} feedback files.',
                'retraining_triggered': True
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Retraining failed. Check server logs for details.',
                'retraining_triggered': False
            })
            
    except Exception as e:
        return jsonify({
            'success': False, 
            'message': f'Error during retraining: {str(e)}'
        })

@app.route('/test-feedback', methods=['POST'])
def test_feedback():
    """Test feedback endpoint"""
    try:
        data = request.json
        print(f"Test feedback received: {data}")
        return jsonify({
            'success': True, 
            'message': 'Feedback endpoint is working', 
            'received_data': data
        })
    except Exception as e:
        print(f"Test feedback error: {e}")
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    # Initialize feedback system
    initialize_feedback_system()
    
    # Load model
    try:
        model = YOLO('best.pt')
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None
    
    # Start Flask app
    print("Starting Flask app...")
    print("Open your browser and go to: http://127.0.0.1:5000")
    
    # Auto-open browser
    def open_browser():
        time.sleep(1)
        webbrowser.open('http://127.0.0.1:5000')
    
    threading.Thread(target=open_browser).start()
    
    app.run(debug=True, host='127.0.0.1', port=5000)
