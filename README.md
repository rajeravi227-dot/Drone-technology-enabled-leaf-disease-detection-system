# Drone-technology-enabled-leaf-disease-detection-system
The Drone Technology-Enabled Leaf Disease Detection System combines UAV imaging, computer vision, and machine learning to identify signs of plant disease. It analyzes leaf patterns, spots, and discoloration to help farmers detect affected areas early, reduce manual inspections, and support precision agriculture.

##  Project Overview

The Drone Technology-Enabled Leaf Disease Detection System is a smart agriculture project designed to identify visible signs of plant leaf diseases using drone imaging, computer vision, and deep learning. The system analyzes images and videos to help farmers detect potentially diseased leaves at an early stage.

##  Objectives

- Detect plant leaf diseases using image analysis.
- Support crop monitoring using drone imagery.
- Reduce manual inspection time.
- Help farmers identify affected areas.
- Provide alerts when disease symptoms are detected, if configured.

## Technologies

- Python – Application development
- TensorFlow/Keras – Deep learning model
- OpenCV – Image and video processing
- CNN – Image classification
- Firebase – Data storage and integration.
- Telegram – Notification alert.

##  How It Works

1. Capture crop images or videos using a drone.
2. Preprocess images for model input.
3. Analyze leaf images using a trained model.
4. Predict whether leaves are healthy or diseased.
5. Display detection results.
6. Send notifications if alert integration is enabled.

##  Project Files

| File | Description |
|------|-------------|

| `pythonmain.py` | Main Python application script |
| `telegram_alert.py` | Telegram notification script |
| `project_model.keras` | Trained Keras model |
| `leaf_model.h5` | Alternative saved model |
| `test.jpg` | Sample leaf image |
| `input.mp4` | Sample input video |
| `video.mp4` | Demonstration video |

##  Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/drone-leaf-disease-detection.git
```

### 2. Open the project folder

```bash
cd drone-leaf-disease-detection
```

### 3. Install dependencies

```bash
pip install tensorflow opencv-python numpy
```

Install any additional libraries required by your scripts.

### 4. Run the project

```bash
pythonmain.py
```

Ensure the script points to the correct model and input file.

## 📷 Project Output
<img width="1920" height="1080" alt="Screenshot 2026-05-02 180250" src="https://github.com/user-attachments/assets/b36443a4-3436-478d-b23d-3e38c408ff87" />
<img width="1920" height="1080" alt="Screenshot 2026-05-02 174743" src="https://github.com/user-attachments/assets/41214383-8182-4b8b-8264-b1151a2efd68" />


##  Applications

- Smart agriculture
- Crop health monitoring
- Plant disease detection
- Precision farming
- Agricultural research

##  Advantages

- Supports early identification of disease symptoms.
- Reduces manual monitoring effort.
- Supports monitoring of larger agricultural areas.
- Helps prioritize closer crop inspections.

##  Future Improvements

- Improve detection accuracy with more diverse images.
- Add GPS-based mapping of affected areas.
- Support real-time drone video processing.
- Develop a farmer-friendly dashboard.

