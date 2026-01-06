#!/usr/bin/env python3
"""
Indoor Object Detection Web Application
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
feedback_data = []
feedback_dir = 'feedback_data'

def load_model():
    """Load the trained YOLOv8 model"""
    global model
    try:
        model_path = 'best.pt'  # Update this path to your model file
        if os.path.exists(model_path):
            model = YOLO(model_path)
            print(f"✓ Model loaded successfully: {model_path}")
            return True
        else:
            print(f"❌ Model file not found: {model_path}")
            return False
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def initialize_feedback_system():
    """Initialize feedback data collection system"""
    global feedback_dir
    if not os.path.exists(feedback_dir):
        os.makedirs(feedback_dir)
        os.makedirs(os.path.join(feedback_dir, 'images'))
        os.makedirs(os.path.join(feedback_dir, 'labels'))
        os.makedirs(os.path.join(feedback_dir, 'corrections'))
    print(f"✓ Feedback system initialized: {feedback_dir}")

def save_feedback_data(image_data, detections, corrections):
    """Save feedback data for retraining"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save image
    image_filename = f"feedback_{timestamp}.jpg"
    image_path = os.path.join(feedback_dir, 'images', image_filename)
    
    # Decode and save image
    image_bytes = base64.b64decode(image_data.split(',')[1])
    with open(image_path, 'wb') as f:
        f.write(image_bytes)
    
    # Save corrections
    correction_data = {
        'timestamp': timestamp,
        'image_path': image_path,
        'original_detections': detections,
        'corrections': corrections
    }
    
    correction_filename = f"correction_{timestamp}.json"
    correction_path = os.path.join(feedback_dir, 'corrections', correction_filename)
    
    with open(correction_path, 'w') as f:
        json.dump(correction_data, f, indent=2)
    
    return image_path, correction_path

def process_image(image_file, conf_threshold=0.25):
    """Process uploaded image and return detection results with learned corrections"""
    try:
        # Read image
        image = Image.open(image_file)
        
        # Convert PIL to OpenCV format
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Run inference
        results = model.predict(source=img_cv, conf=conf_threshold, verbose=False)
        
        # Process results
        detections = []
        annotated_img = img_cv.copy()
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            
            for i, box in enumerate(boxes):
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = box.conf[0].cpu().numpy()
                class_id = int(box.cls[0].cpu().numpy())
                class_name = model.names[class_id]
                
                # Store detection info
                detection = {
                    'class': class_name,
                    'class_name': class_name,  # Add for learned corrections
                    'confidence': float(confidence),
                    'bbox': [int(x1), int(y1), int(x2-x1), int(y2-y1)]  # [x, y, width, height]
                }
                detections.append(detection)
        
        # Apply learned corrections to detections
        corrected_detections = apply_learned_corrections(detections, str(image_file))
        
        # Draw corrected detections
        for i, detection in enumerate(corrected_detections):
            bbox = detection['bbox']
            x, y, w, h = bbox
            x1, y1, x2, y2 = x, y, x + w, y + h
            
            # Choose color based on whether correction was applied
            if detection.get('corrected', False):
                color = (0, 255, 255)  # Yellow for corrected
                label = f"{detection['class_name']}: {detection['confidence']:.2f} (CORRECTED)"
            else:
                color = (0, 255, 0)  # Green for original
                label = f"{detection['class_name']}: {detection['confidence']:.2f}"
            
            # Draw bounding box
            cv2.rectangle(annotated_img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            
            # Draw label
            cv2.putText(annotated_img, label, (int(x1), int(y1-10)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Convert annotated image back to PIL
        annotated_pil = Image.fromarray(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB))
        
        # Convert to base64 for web display
        buffer = io.BytesIO()
        annotated_pil.save(buffer, format='JPEG')
        img_str = base64.b64encode(buffer.getvalue()).decode()
        
        return {
            'success': True,
            'image': img_str,
            'detections': corrected_detections,
            'count': len(corrected_detections)
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    """Handle image upload and detection"""
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image file provided'})
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No image selected'})
        
        # Get confidence threshold
        conf_threshold = float(request.form.get('confidence', 0.25))
        
        # Process image
        result = process_image(file, conf_threshold)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/model_info')
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({'success': False, 'error': 'Model not loaded'})
    
    try:
        # Get class names
        class_names = list(model.names.values())
        
        return jsonify({
            'success': True,
            'classes': class_names,
            'num_classes': len(class_names)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/feedback', methods=['POST'])
def submit_feedback():
    """Handle user feedback and corrections"""
    try:
        print("=" * 50)
        print("FEEDBACK ENDPOINT CALLED")
        print("=" * 50)
        print(f"Request method: {request.method}")
        print(f"Content-Type: {request.content_type}")
        print(f"Request data type: {type(request.get_json())}")
        
        data = request.json
        print(f"Received data keys: {list(data.keys()) if data else 'None'}")
        
        image_data = data.get('image_data')
        detections = data.get('detections', [])
        corrections = data.get('corrections', [])
        
        print(f"Image data length: {len(image_data) if image_data else 0}")
        print(f"Detections count: {len(detections)}")
        print(f"Corrections count: {len(corrections)}")
        
        if not image_data or not corrections:
            print("ERROR: Missing required data")
            return jsonify({'success': False, 'error': 'Missing required data'})
        
        # Save feedback data
        image_path, correction_path = save_feedback_data(image_data, detections, corrections)
        
        # Check if corrections were provided and trigger retraining
        # Look for corrections that have corrected_class (meaning user provided a correction)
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

@app.route('/retrain', methods=['POST'])
def manual_retrain():
    """Manual retraining endpoint triggered by user"""
    try:
        # Check if we have feedback data
        corrections_dir = os.path.join(feedback_dir, 'corrections')
        if not os.path.exists(corrections_dir):
            return jsonify({
                'success': False,
                'error': 'No feedback data found. Please provide corrections first.'
            })
        
        correction_files = [f for f in os.listdir(corrections_dir) if f.endswith('.json')]
        if len(correction_files) == 0:
            return jsonify({
                'success': False,
                'error': 'No correction data found. Please provide corrections first.'
            })
        
        # Start retraining in background
        retrain_status = trigger_retraining()
        
        if retrain_status:
            return jsonify({
                'success': True,
                'message': f'Retraining started with {len(correction_files)} feedback entries.',
                'feedback_count': len(correction_files)
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to start retraining. Please check the logs.'
            })
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/reload_model', methods=['POST'])
def reload_model_endpoint():
    """Reload model after retraining"""
    try:
        if reload_model():
            return jsonify({
                'success': True,
                'message': 'Model reloaded successfully'
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to reload model'
            })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/test')
def test_endpoint():
    """Test endpoint to verify server is working"""
    return jsonify({
        'success': True,
        'message': 'Server is working correctly',
        'timestamp': datetime.now().isoformat()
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

def open_browser():
    """Open web browser after a short delay"""
    time.sleep(1.5)  # Wait for server to start
    webbrowser.open('http://localhost:5000')

if __name__ == '__main__':
    print("=" * 60)
    print("Indoor Object Detection Web Application")
    print("=" * 60)
    
    # Load model
    if load_model():
        # Initialize feedback system
        initialize_feedback_system()
        
        print("🚀 Starting web application...")
        print("🌐 Browser will open automatically...")
        print("🔍 Upload images to detect indoor objects!")
        print("📝 Provide feedback to improve the model!")
        print("\nPress Ctrl+C to stop the server")
        print("=" * 60)
        
        # Start browser opening in a separate thread
        browser_thread = threading.Thread(target=open_browser)
        browser_thread.daemon = True
        browser_thread.start()
        
        # Start Flask app
        app.run(debug=False, host='0.0.0.0', port=5000)
    else:
        print("❌ Failed to load model. Please check if 'best.pt' exists.")
        print("📁 Make sure the model file is in the same directory as app.py")
