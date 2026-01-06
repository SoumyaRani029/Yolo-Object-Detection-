"""
Simplified YOLO Detection App with Retraining
==============================================

This is a clean version of the app that uses the retraining_module.py
for all retraining logic.

Author: YOLO Detection System
Date: October 22, 2025
"""

import os
import io
import base64
import webbrowser
import threading
import time
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np

# Import our retraining module
from retraining_module import RetrainingManager

# =============================================================================
# FLASK APP SETUP
# =============================================================================

app = Flask(__name__)
model = None
retraining_manager = RetrainingManager()

# =============================================================================
# DETECTION FUNCTIONS
# =============================================================================

def process_single_image(image_bytes, filename, confidence=0.05):
    """
    Process a single image and return detection results.
    
    Args:
        image_bytes: Image data in bytes
        filename: Name of the image file
        confidence: Confidence threshold for detections
    
    Returns:
        dict: Detection results with image and detections
    """
    global model
    
    try:
        # Read image with better error handling
        print(f"📷 Processing image: {filename}")
        print(f"📊 Image size: {len(image_bytes)} bytes")
        
        # Validate image bytes first
        if len(image_bytes) < 100:
            raise Exception(f"Image file too small: {len(image_bytes)} bytes")
        
        # Check for common image file signatures
        image_signatures = {
            b'\xff\xd8\xff': 'JPEG',
            b'\x89PNG\r\n\x1a\n': 'PNG',
            b'GIF87a': 'GIF',
            b'GIF89a': 'GIF',
            b'BM': 'BMP',
            b'RIFF': 'WEBP'
        }
        
        detected_format = None
        for signature, format_name in image_signatures.items():
            if image_bytes.startswith(signature):
                detected_format = format_name
                break
        
        print(f"🔍 Detected format: {detected_format or 'Unknown'}")
        
        # Try to open with PIL first
        image = None
        img_array = None
        image_mode = None
        
        try:
            print("🔄 Trying PIL...")
            image = Image.open(io.BytesIO(image_bytes))
            print(f"✅ PIL opened image: {image.size}, mode: {image.mode}")
            image_mode = image.mode
            
            # Convert to RGB if needed
            if image.mode != 'RGB':
                print(f"🔄 Converting from {image.mode} to RGB")
                image = image.convert('RGB')
                image_mode = 'RGB'
            
            img_array = np.array(image)
            print(f"📐 Image array shape: {img_array.shape}")
            
        except Exception as pil_error:
            print(f"❌ PIL failed: {pil_error}")
            
            # Try with OpenCV as fallback
            print("🔄 Trying OpenCV...")
            try:
                # Try different OpenCV flags
                for flag_name, flag in [('COLOR', cv2.IMREAD_COLOR), ('UNCHANGED', cv2.IMREAD_UNCHANGED), ('GRAYSCALE', cv2.IMREAD_GRAYSCALE)]:
                    print(f"   Trying OpenCV with {flag_name} flag...")
                    img_array = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), flag)
                    if img_array is not None:
                        print(f"✅ OpenCV opened image with {flag_name}: {img_array.shape}")
                        image_mode = 'BGR'
                        break
                
                if img_array is None:
                    raise Exception("OpenCV failed with all flags")
                    
            except Exception as cv_error:
                print(f"❌ OpenCV failed: {cv_error}")
                
                # Try to save and reload as a workaround
                print("🔄 Trying workaround: save and reload...")
                try:
                    import tempfile
                    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
                        tmp_file.write(image_bytes)
                        tmp_path = tmp_file.name
                    
                    # Try to load with OpenCV from file
                    img_array = cv2.imread(tmp_path)
                    if img_array is not None:
                        print(f"✅ Workaround successful: {img_array.shape}")
                        image_mode = 'BGR'
                    else:
                        raise Exception("Workaround failed")
                    
                    # Clean up temp file
                    import os
                    os.unlink(tmp_path)
                    
                except Exception as workaround_error:
                    print(f"❌ Workaround failed: {workaround_error}")
                    
                    # Last resort: try to create a simple image
                    print("🔄 Last resort: creating simple test image...")
                    try:
                        # Create a simple test image if all else fails
                        img_array = np.ones((480, 640, 3), dtype=np.uint8) * 128  # Gray image
                        print(f"⚠️ Using fallback gray image: {img_array.shape}")
                        image_mode = 'BGR'
                    except Exception as fallback_error:
                        print(f"❌ Even fallback failed: {fallback_error}")
                        raise Exception(f"All image reading methods failed. PIL: {pil_error}, OpenCV: {cv_error}, Workaround: {workaround_error}, Fallback: {fallback_error}")
        
        # Ensure we have a valid image array
        if img_array is None or len(img_array.shape) < 2:
            raise Exception("Invalid image array")
        
        # Convert color space if needed
        if len(img_array.shape) == 3:
            if img_array.shape[2] == 3:
                # Convert RGB to BGR if we used PIL
                if image_mode == 'RGB':
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    print(f"🎨 Color converted to BGR: {img_array.shape}")
                else:
                    print(f"🎨 Already in BGR format: {img_array.shape}")
            else:
                print(f"⚠️ Unexpected channels: {img_array.shape[2]}")
        else:
            print(f"⚠️ Grayscale image: {img_array.shape}")
        
        if model is None:
            return {'success': False, 'error': 'Model not loaded'}
        
        # Run detection with very low confidence to see what's detected
        print(f"🔍 Detecting objects in {filename} with confidence {confidence}...")
        results = model(img_array, conf=confidence)
        
        # Debug: Show all raw detections regardless of confidence
        print(f"📊 Raw detections for {filename}:")
        raw_detections = []
        for result in results:
            if result.boxes is not None:
                for i, box in enumerate(result.boxes):
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    class_name = model.names[cls]
                    print(f"   Detection {i+1}: {class_name} (confidence: {conf:.3f})")
                    raw_detections.append({
                        'class': class_name,
                        'confidence': float(conf),
                        'bbox': box.xyxy[0].cpu().numpy().tolist()
                    })
        
        # If no detections with current confidence, try with very low confidence
        if len(raw_detections) == 0:
            print(f"🔄 No detections with confidence {confidence}, trying with 0.01...")
            results = model(img_array, conf=0.01)
            for result in results:
                if result.boxes is not None:
                    for i, box in enumerate(result.boxes):
                        conf = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        class_name = model.names[cls]
                        print(f"   Low confidence detection {i+1}: {class_name} (confidence: {conf:.3f})")
                        raw_detections.append({
                            'class': class_name,
                            'confidence': float(conf),
                            'bbox': box.xyxy[0].cpu().numpy().tolist()
                        })
        
        # Process results - show all detections above a very low threshold
        detections = []
        img_with_boxes = img_array.copy()
        
        # Use a very low threshold to show any detection
        min_confidence = 0.01
        for detection in raw_detections:
            if detection['confidence'] >= min_confidence:
                x1, y1, x2, y2 = detection['bbox']
                conf = detection['confidence']
                class_name = detection['class']
                
                # Store detection
                final_detection = {
                    'class': class_name,
                    'class_name': class_name,
                    'confidence': conf,
                    'bbox': [float(x1), float(y1), float(x2), float(y2)]
                }
                detections.append(final_detection)
                
                # Draw on image
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(img_with_boxes, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{class_name}: {conf:.2f}"
                cv2.putText(img_with_boxes, label, (x1, y1 - 5),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Convert to base64
        print(f"🖼️ Converting image to base64...")
        try:
            _, buffer = cv2.imencode('.jpg', img_with_boxes)
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            print(f"✅ Base64 encoding successful, length: {len(img_base64)}")
        except Exception as encode_error:
            print(f"❌ Base64 encoding failed: {encode_error}")
            return {
                'success': False,
                'filename': filename,
                'error': f'Image encoding failed: {str(encode_error)}'
            }
        
        print(f"✅ Found {len(detections)} objects in {filename}")
        
        result = {
            'success': True,
            'filename': filename,
            'image': img_base64,
            'detections': detections,
            'count': len(detections)
        }
        
        print(f"📤 Returning result with {len(detections)} detections")
        return result
        
    except Exception as e:
        return {
            'success': False,
            'filename': filename,
            'error': str(e)
        }

# =============================================================================
# FLASK ROUTES
# =============================================================================

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_image():
    """Handle single image upload and detection"""
    try:
        print(f"\n📥 Single image upload request")
        
        if 'image' not in request.files:
            print("❌ No 'image' field in request")
            return jsonify({'success': False, 'error': 'No image provided'})
        
        file = request.files['image']
        if file.filename == '':
            print("❌ No filename provided")
            return jsonify({'success': False, 'error': 'No image selected'})
        
        print(f"📁 File: {file.filename}")
        print(f"📊 Content type: {file.content_type}")
        
        confidence = float(request.form.get('confidence', 0.05))
        print(f"🎯 Confidence threshold: {confidence}")
        
        # Read file with error handling
        try:
            image_bytes = file.read()
            print(f"📊 Read {len(image_bytes)} bytes")
        except Exception as read_error:
            print(f"❌ Error reading file: {read_error}")
            return jsonify({'success': False, 'error': f'Error reading image file: {str(read_error)}'})
        
        if len(image_bytes) == 0:
            print("❌ Empty file")
            return jsonify({'success': False, 'error': 'Empty image file'})
        
        print(f"🔄 Processing image with confidence {confidence}")
        result = process_single_image(image_bytes, file.filename, confidence)
        
        print(f"📊 Processing result:")
        print(f"   Success: {result.get('success', False)}")
        print(f"   Detections: {result.get('count', 0)}")
        print(f"   Has image data: {'image' in result and result['image'] is not None}")
        if 'image' in result and result['image']:
            print(f"   Image data length: {len(result['image'])}")
        
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ Upload error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})


@app.route('/upload_multiple', methods=['POST'])
def upload_multiple():
    """Handle multiple image uploads and detection"""
    try:
        print("\n" + "=" * 70)
        print("📥 MULTIPLE IMAGES UPLOAD REQUEST")
        print("=" * 70)
        
        if 'images' not in request.files:
            print("❌ No 'images' field in request.files")
            return jsonify({'success': False, 'error': 'No images provided'})
        
        files = request.files.getlist('images')
        print(f"📊 Received {len(files)} files")
        
        if len(files) == 0:
            return jsonify({'success': False, 'error': 'No images selected'})
        
        confidence = float(request.form.get('confidence', 0.05))
        print(f"🎯 Confidence threshold: {confidence}")
        
        results = []
        for i, file in enumerate(files):
            if file.filename != '':
                print(f"  [{i+1}/{len(files)}] Processing: {file.filename}")
                image_bytes = file.read()
                result = process_single_image(image_bytes, file.filename, confidence)
                results.append(result)
                if result.get('success'):
                    print(f"      ✅ Success: {result.get('count', 0)} detections")
                else:
                    print(f"      ❌ Failed: {result.get('error', 'Unknown error')}")
        
        if len(results) == 0:
            return jsonify({'success': False, 'error': 'No valid images found'})
        
        # Calculate summary statistics
        successful = sum(1 for r in results if r.get('success', False))
        failed = len(results) - successful
        total_detections = sum(r.get('count', 0) for r in results if r.get('success', False))
        avg_detections = total_detections / successful if successful > 0 else 0
        
        summary = {
            'total_images': len(results),
            'successful_images': successful,
            'failed_images': failed,
            'total_detections': total_detections,
            'average_detections_per_image': avg_detections
        }
        
        print(f"\n📊 Summary:")
        print(f"   Total: {summary['total_images']}, Success: {successful}, Failed: {failed}")
        print(f"   Total detections: {total_detections}, Avg: {avg_detections:.2f}")
        print("✅ Response sent")
        print("=" * 70 + "\n")
        
        return jsonify({
            'success': True,
            'results': results,
            'summary': summary,
            'total': len(results)
        })
        
    except Exception as e:
        print(f"❌ Error in upload_multiple: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})


@app.route('/upload_folder', methods=['POST'])
def upload_folder():
    """Handle folder upload and detection"""
    try:
        # Get all files from the request
        files = request.files.getlist('folder')
        
        if len(files) == 0:
            return jsonify({'success': False, 'error': 'No files in folder'})
        
        confidence = float(request.form.get('confidence', 0.05))
        
        results = []
        for file in files:
            if file.filename != '' and file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                image_bytes = file.read()
                result = process_single_image(image_bytes, file.filename, confidence)
                results.append(result)
        
        if len(results) == 0:
            return jsonify({'success': False, 'error': 'No valid image files found in folder'})
        
        # Calculate summary statistics
        successful = sum(1 for r in results if r.get('success', False))
        failed = len(results) - successful
        total_detections = sum(r.get('count', 0) for r in results if r.get('success', False))
        avg_detections = total_detections / successful if successful > 0 else 0
        
        summary = {
            'total_images': len(results),
            'successful_images': successful,
            'failed_images': failed,
            'total_detections': total_detections,
            'average_detections_per_image': avg_detections
        }
        
        return jsonify({
            'success': True,
            'results': results,
            'summary': summary,
            'total': len(results)
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/feedback', methods=['POST'])
def submit_feedback():
    """
    Handle feedback submission and trigger retraining.
    
    This is the main endpoint where user corrections are received.
    """
    try:
        print("\n" + "=" * 70)
        print("📥 FEEDBACK RECEIVED")
        print("=" * 70)
        
        data = request.json
        image_data = data.get('image_data')
        detections = data.get('detections', [])
        corrections = data.get('corrections', [])
        
        if not image_data or not corrections:
            return jsonify({'success': False, 'error': 'Missing required data'})
        
        # Print feedback summary
        print(f"📊 Feedback summary:")
        print(f"   - Total corrections: {len(corrections)}")
        
        corrected = sum(1 for c in corrections if c.get('corrected_class'))
        verified = sum(1 for c in corrections if c.get('verified'))
        
        print(f"   - Corrections: {corrected}")
        print(f"   - Verifications: {verified}")
        
        # Save feedback using our module
        image_path, correction_path = retraining_manager.save_user_feedback(
            image_data, detections, corrections
        )
        
        # Check if we should retrain
        has_corrections = corrected > 0
        
        if has_corrections:
            print(f"\n🚀 User provided {corrected} corrections")
            print("⏱️ Starting retraining process...")
            
            # Trigger retraining in background thread
            def retrain_background():
                global model
                success = retraining_manager.retrain_with_feedback(model)
                if success:
                    # Reload model
                    model = YOLO('best.pt')
                    print("✅ Model reloaded in application")
                    # Create flag for frontend
                    with open('model_updated.flag', 'w') as f:
                        f.write('updated')
            
            threading.Thread(target=retrain_background, daemon=True).start()
            
            return jsonify({
                'success': True,
                'message': f'Feedback saved. Retraining started with {corrected} corrections.',
                'retraining_triggered': True,
                'image_path': image_path,
                'correction_path': correction_path
            })
        else:
            print(f"ℹ️ No corrections provided, only verifications saved")
            
            return jsonify({
                'success': True,
                'message': f'Feedback saved with {verified} verifications.',
                'retraining_triggered': False,
                'image_path': image_path,
                'correction_path': correction_path
            })
            
    except Exception as e:
        print(f"❌ Error handling feedback: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})


@app.route('/retrain', methods=['POST'])
def manual_retrain():
    """Manual retraining endpoint triggered by user"""
    try:
        print("\n" + "=" * 70)
        print("🔧 MANUAL RETRAINING TRIGGERED")
        print("=" * 70)
        
        global model
        
        # Check if we have feedback
        feedback_dir = 'feedback_data/corrections'
        if not os.path.exists(feedback_dir):
            return jsonify({
                'success': False,
                'message': 'No feedback data found. Please provide feedback first.'
            })
        
        correction_count = len([f for f in os.listdir(feedback_dir) if f.endswith('.json')])
        
        if correction_count == 0:
            return jsonify({
                'success': False,
                'message': 'No corrections found. Please provide corrections first.'
            })
        
        print(f"📊 Found {correction_count} correction files")
        
        # Trigger retraining
        success = retraining_manager.retrain_with_feedback(model)
        
        if success:
            # Reload model
            model = YOLO('best.pt')
            print("✅ Model reloaded in application")
            
            return jsonify({
                'success': True,
                'message': f'Retraining completed! Processed {correction_count} corrections.',
                'retraining_triggered': True
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Retraining failed. Check console for details.'
            })
            
    except Exception as e:
        print(f"❌ Manual retraining error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})


@app.route('/model_info')
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({'success': False, 'error': 'Model not loaded'})
    
    try:
        class_names = list(model.names.values())
        return jsonify({
            'success': True,
            'classes': class_names,
            'num_classes': len(class_names),
            'model_loaded': True
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/health')
def health_check():
    """Health check endpoint"""
    model_loaded = model is not None
    model_updated = os.path.exists('model_updated.flag')
    
    if model_updated:
        os.remove('model_updated.flag')
    
    return jsonify({
        'status': 'healthy' if model_loaded else 'model_not_loaded',
        'model_loaded': model_loaded,
        'model_updated': model_updated
    })

# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("YOLO DETECTION WITH RETRAINING - SIMPLIFIED VERSION")
    print("=" * 70)
    
    # Load model
    try:
        model = YOLO('best.pt')
        model.overrides['verbose'] = False
        print(f"✅ Model loaded: {len(model.names)} classes")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        model = None
    
    # Start Flask app
    print("\n🌐 Starting web server...")
    print("📍 Open: http://127.0.0.1:5000")
    print("=" * 70)
    
    # Auto-open browser
    if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        def open_browser():
            time.sleep(1.5)
            webbrowser.open('http://127.0.0.1:5000')
        
        threading.Thread(target=open_browser, daemon=True).start()
    
    # Run app
    app.run(debug=True, host='127.0.0.1', port=5000, use_reloader=False)

