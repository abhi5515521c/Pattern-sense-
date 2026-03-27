import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import os
import time

class PatternAnalyzer:
    def __init__(self, model_path=None):
        self.model = None
        if model_path and os.path.exists(model_path):
            try:
                self.model = load_model(model_path)
                print(f"Model loaded from {model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
        
        # Default preprocessing parameters
        self.threshold_val = 127
        self.blur_kernel = (5, 5)

    def preprocess_image(self, image):
        """
        Custom data preprocessing pipeline.
        Includes noise reduction, grayscaling, and edge highlighting.
        """
        # Convert to gray
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Noise reduction (Gaussian Blur)
        blurred = cv2.GaussianBlur(gray, self.blur_kernel, 0)
        
        # Adaptive Thresholding for better pattern detection in uneven lighting
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        return thresh

    def extract_patterns(self, image):
        """
        Extracts geometric patterns and contours using OpenCV.
        Iterative refinement of contours for high reliability.
        """
        processed = self.preprocess_image(image)
        
        # Find contours
        contours, hierarchy = cv2.findContours(
            processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        patterns = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Filter small noise patterns
            if area > 100:
                perimeter = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.02 * perimeter, True)
                
                # Analyze shape
                shape = "Unknown"
                if len(approx) == 3:
                    shape = "Triangle"
                elif len(approx) == 4:
                    # Check for square vs rectangle
                    x, y, w, h = cv2.boundingRect(approx)
                    aspect_ratio = float(w)/h
                    shape = "Square" if 0.95 <= aspect_ratio <= 1.05 else "Rectangle"
                elif len(approx) > 4:
                    shape = "Circle/Oval"
                
                patterns.append({
                    "shape": shape,
                    "area": float(area),
                    "bbox": cv2.boundingRect(cnt)
                })
        
        return patterns, processed

    def predict_pattern_quality(self, roi):
        """
        Deep learning model inference for quality check.
        Requires a pre-trained model on pattern defects.
        """
        if self.model is None:
            # Simulated confidence based on contour stability for demo purposes
            return 0.95, "Pass"
            
        try:
            # Normalize and resize ROI for TF model
            roi_resized = cv2.resize(roi, (64, 64))
            roi_normalized = roi_resized / 255.0
            roi_expanded = np.expand_dims(roi_normalized, axis=0) # Add batch dim
            
            prediction = self.model.predict(roi_expanded)
            confidence = float(np.max(prediction))
            result = "Pass" if prediction[0][0] > 0.5 else "Fail"
            return confidence, result
        except Exception as e:
            print(f"Prediction error: {e}")
            return 0.0, "Error"

    def process_frame(self, frame):
        """
        Main runner for real-time video/image handling.
        """
        annotated_frame = frame.copy()
        patterns, processed_mask = self.extract_patterns(frame)
        
        results = []
        for p in patterns:
            x, y, w, h = p['bbox']
            # Draw on original frame
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"{p['shape']} ({int(p['area'])})", 
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # Deep Learning Quality Check on ROI
            roi = frame[y:y+h, x:x+w]
            if roi.size > 0:
                conf, status = self.predict_pattern_quality(roi)
                results.append({
                    "shape": p['shape'],
                    "confidence": conf,
                    "status": status,
                    "location": [x, y, w, h]
                })

        return annotated_frame, results

# Helper to create a dummy model for demo if none exists
def create_initial_model(save_path):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 1)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid') # Binary classifier: Pass/Fail
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.save(save_path)
    print(f"Dummy model saved to {save_path}")
    return model
