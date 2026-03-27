from flask import Flask, request, jsonify, render_template, Response
from flask_cors import CORS
import cv2
import numpy as np
import os
import base64
from engine import PatternAnalyzer, create_initial_model

# Initialize Flask app
app = Flask(__name__, 
            static_folder='../frontend/static', 
            template_folder='../frontend/templates')
CORS(app)

# Resource paths
MODEL_PATH = os.path.join(os.path.dirname(__file__), '../models/pattern_model.h5')
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), '../data/uploads')
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Ensure a model exists for demonstration
if not os.path.exists(MODEL_PATH):
    print("Initial model not found. Generating dummy model...")
    create_initial_model(MODEL_PATH)

# Initialize project components
analyzer = PatternAnalyzer(MODEL_PATH)

@app.route('/')
def index():
    """Main route serving the dashboard."""
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze_image():
    """
    API endpoint for image file upload and analysis.
    Uses OpenCV for real-time handling and pattern extraction logic.
    """
    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400
    
    file = request.files['image']
    img_array = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    
    if image is None:
        return jsonify({"error": "Invalid image format"}), 400

    # Process through the PatternSense engine
    annotated_frame, results = analyzer.process_frame(image)
    
    # Encode result image back to base64
    _, buffer = cv2.imencode('.jpg', annotated_frame)
    encoded_image = base64.b64encode(buffer).decode('utf-8')
    
    return jsonify({
        "results": results,
        "processed_image": f"data:image/jpeg;base64,{encoded_image}",
        "metadata": {
            "width": image.shape[1],
            "height": image.shape[0],
            "timestamp": cv2.getTickCount()
        }
    })

def generate_video_feed():
    """
    Generator for real-time MJPEG stream (Real-time image handling).
    Simulates webcam if hardware is not available.
    """
    # For demo environment, we use a camera source (id 0)
    # If it fails, we fall back to a placeholder sequence
    camera = cv2.VideoCapture(0)
    
    while True:
        success, frame = camera.read()
        if not success:
            # Generate a test pattern if no camera is available
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "Camera offline. Simulating feed...", (50, 240), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.rectangle(frame, (100, 100), (200, 200), (0, 255, 0), 2)
        
        # Real-time analysis with the DL model
        frame, _ = analyzer.process_frame(frame)
        
        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret:
            continue
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')

@app.route('/video_feed')
def video_feed():
    """Streaming endpoint for the frontend video element."""
    return Response(generate_video_feed(), 
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def get_status():
    """Returns system status and model metadata."""
    return jsonify({
        "status": "Operational",
        "engine": "OpenCV + TensorFlow",
        "model_path": MODEL_PATH,
        "model_loaded": analyzer.model is not None,
        "input_preprocessing": {
            "grayscale": True,
            "gaussian_blur": True,
            "adaptive_thresholding": True
        }
    })

if __name__ == '__main__':
    # Start the Flask server with manual configuration for multi-threading
    app.run(debug=True, port=5000, threaded=True)
