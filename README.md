# Regiment Relations

A machine learning-based exercise form analyzer that uses computer vision to detect and count repetitions of exercises (pull-ups, push-ups, and squats) from live webcam feeds or video files.

## Overview

This project uses MediaPipe's pose detection to extract body landmarks from video frames, then trains machine learning models to classify different exercise states. The classifier can recognize exercise sequences and count repetitions in real-time.

## Project Structure

```
.
├── classifier_gui.py       # Main GUI application
├── live_classifier.py      # Real-time webcam classifier
├── video_classifier.py     # Video file classifier
├── train_models.py         # Model training script
├── vectorize_photos.py     # Convert pose data to vectors
├── grab_photos.py          # Collect training data from webcam
├── exercise_labels.py      # Exercise definitions and thresholds
├── classifier.py           # Legacy basic classifier
├── pose_analysis.csv       # Training data
├── trained_models/         # Pre-trained model files
└── requirements.txt        # Python dependencies
```

## Installation Instructions
1. Clone the repository and install dependencies: 
```bash
pip install -r requirements.txt
```
2. Extract the directory collected_photos in collected_photos.7z to the root of this project


## Usage

#### Re-train Models (Optional)
Run the train models script
```bash
python train_models.py
```
This will:
1. Vectorize photos from the `collected_photos/` directory
2. Train all 5 model types
3. Save trained models to `trained_models`

#### Run the GUI Application

```bash
python classifier_gui.py
```
Select a model from the dropdown and run the video classifier using the video in `example_videos` (We STRONGLY recommend using SVM rbf as the model)

The video with good reps should count reps as normal whereas the video with bad reps should count zero reps.

Press `q` in the classifier window to stop and return to the GUI.

#### Run the Stratified K-Fold Validation Script

```bash
python stratified_validation.py
```

Plot will be saved to analysis_outputs/stratified_kfold.png.


## Supported Exercises

Currently detects and counts:
- **Pull-ups**: Down → Up → Down sequence
- **Push-ups**: Up → Down → Up sequence
- **Squats**: Neutral → Down → Neutral sequence

See `exercise_labels.py` for pose state definitions and confidence thresholds.

## Technical Details

- **Pose Detection**: MediaPipe Pose (33 body landmarks per frame)
- **Features**: X, Y, Z coordinates for each landmark (99 features total)
- **Training Data**: Labeled exercise video frames
- **Models Location**: `trained_models`

## Requirements

- Python 3.11.9
- OpenCV
- MediaPipe
- scikit-learn
- joblib
- pandas
- PySide6

See `requirements.txt` for specific versions.

