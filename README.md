# PatternSense: Real-Time AI Visual Analysis System

PatternSense is an end-to-end computer vision and deep learning system designed for real-time pattern extraction and quality inspection. Built with **OpenCV** for robust image handling and **TensorFlow** for deep learning-based classification, it demonstrates how machines can interpret visual data automatically to replace manual inspection processes.

![Dashboard Preview](https://images.unsplash.com/photo-1542831371-29b0f74f9713?ixlib=rb-1.2.1&auto=format&fit=crop&w=1350&q=80)

## 🚀 Key Features

- **Real-Time MJPEG Streaming:** Direct camera integration for live analysis using OpenCV's video capture and MJPEG frame generation.
- **Deep Learning Integration:** Utilizes a custom TensorFlow CNN for "Pass/Fail" quality assessment on detected geometric patterns.
- **Advanced Preprocessing Pipeline:**
  - Gaussian Noise Reduction
  - Adaptive Thresholding (robust against uneven illumination)
  - Contour Analysis with Poly-Approximation
- **Modern Analysis Dashboard:** A premium, dark-themed UI built with Vanilla CSS and JS, featuring glassmorphism and real-time metric tracking.

## 🛠️ Tech Stack

- **Core:** Python, Flask
- **Vision:** OpenCV (cv2)
- **Deep Learning:** TensorFlow (Keras)
- **Frontend:** HTML5, CSS3, JavaScript (Vanilla)
- **Environment:** Multi-threaded Flask backend

## 📂 Architecture & Experiments

During development, I iterated on several components to improve reliability:

1.  **Iterative Preprocessing:** Experimented with various image filters. I moved from global thresholding to **Adaptive Gaussian Thresholding** to handle shadows and glare typical in real-world environments.
2.  **Model Architectures:** Evaluated three distinct CNN configurations for pattern classification. The final architecture uses a structured sequence of `Conv2D` and `MaxPooling` layers with a `Dropout` (0.5) layer to prevent overfitting on smaller sample sizes.
3.  **Real-Time Optimization:** Implemented MJPEG streaming over individual frame polling to reduce UI latency and ensure a fluid 30FPS analysis experience on local hardware.

## 🏁 Getting Started

### Prerequisites

- Python 3.9+ 
- Camera hardware (optional, fallback provided)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/user/patternsense.git
   cd patternsense
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:
   ```bash
   python backend/app.py
   ```

4. Open `http://localhost:5000` in your browser.

## 📝 Project Structure

```text
├── backend/
│   ├── app.py          # Flask Entry point & API
│   └── engine.py       # Core OpenCV & TensorFlow logic
├── frontend/
│   ├── static/         # CSS, JS, Assets
│   └── templates/      # Dashboard HTML
├── models/             # Pre-trained .h5 models
├── scripts/            # Training and utility scripts (internal tools)
└── requirements.txt    # Project dependencies
```

## 👤 Contribution

I handled the project from concept to implementation:
- **Data Preprocessing:** Custom pipeline for noise reduction and edge detection.
- **Model Training:** Training and architecture experimentation for accuracy optimization.
- **Integration:** Bridging OpenCV and Flask for real-time web-based usability.
- **UX/UI:** Designing the analytical dashboard for meaningful data visualization.
