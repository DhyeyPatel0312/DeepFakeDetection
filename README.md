# Deepfake Detection System

https://huggingface.co/spaces/dhyey312/DeepFakeDetection

A web-based AI-powered application that analyzes images and videos to identify potential deepfake content. The system uses machine learning techniques to detect visual inconsistencies, facial manipulation artifacts, and synthetic media indicators.

## Features

-  Deepfake detection for images
-  Confidence score and prediction results
-  Fast and user-friendly interface
-  Web-based deployment using Gradio
-  Supports real-time analysis of uploaded media

## How It Works

1. Upload an image.
2. The image is preprocessed and passed through the detection model.
3. The model analyzes facial features and manipulation artifacts.
4. The system returns:
   - Prediction (Real / Deepfake)
   - Confidence Score
   - Additional analysis details (if available)

## Model Information

The detection model is trained on publicly available deepfake datasets and uses deep learning techniques for binary classification.

**Output Classes:**
- Real
- Deepfake

## Usage

### Image Detection
- Upload a supported image file (JPG, JPEG, PNG).
- Click **Analyze**.
- View the prediction and confidence score.

## Supported Formats

### Images
- JPG
- JPEG
- PNG
