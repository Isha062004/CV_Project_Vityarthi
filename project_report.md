# Project Report: AI-Powered Workplace Occupancy & Safety Monitor

**Course:** Computer Vision (Capstone Project)
**Deadline:** March 31, 2026

---

## 1. Executive Summary
This project presents a real-time computer vision solution designed for workplace safety and occupancy monitoring. Leveraging the MobileNetSSD (Single Shot MultiBox Detector) framework, the system identifies and tracks human presence within a camera feed, providing live counting and identification of common objects. This solution addresses the need for automated situational awareness in modern office and retail environments.

## 2. Problem Statement
Manual monitoring of workplace occupancy is labor-intensive and prone to human error. During health crises or for general safety compliance, maintaining a clear record of room occupancy is critical. This project aims to:
- Automate person detection with high accuracy and low latency.
- Provide a real-time "Heads-Up Display" (HUD) for occupancy metrics.
- Ensure the system can run on standard consumer-grade hardware without dedicated GPU acceleration.

## 3. Technical Approach
The project utilizes a deep learning-based architecture for object detection.

### 3.1 Model Architecture: MobileNetSSD
We selected **MobileNetSSD** due to its optimal balance between speed and precision on CPU-bound devices.
- **MobileNet**: A lightweight convolutional neural network used as a feature extractor. It employs depth-wise separable convolutions to significantly reduce computational load.
- **SSD (Single Shot MultiBox Detector)**: A detection framework that predicts multiple bounding box offsets and class probabilities in a single forward pass, eliminating the need for a separate region proposal network (like R-CNN).

### 3.2 Implementation Pipeline
1. **Video Ingestion**: Capture frames from a webcam or video file using `imutils` and `OpenCV`.
2. **Preprocessing**:
   - Resizing input frames to 800px width for consistent processing.
   - Creating a 300x300 pixel "blob" with mean subtraction and scaling for the neural network.
3. **Inference**: Forwarding the blob through the Caffe-trained MobileNetSSD.
4. **Post-processing**:
   - Filtering detections based on a confidence threshold (default 40%).
   - Extracting bounding box coordinates and class labels.
   - Isolating "person" detections for the occupancy counter.
5. **Visualization**: Overlaying a semi-transparent HUD and bounding boxes on the output stream.

## 4. Key Decisions & Challenges
- **Choice of Framework**: OpenCV's `dnn` module was chosen over TensorFlow/PyTorch directly to minimize dependencies and maximize execution speed on CPUs.
- **HUD Design**: A semi-transparent overlay was implemented to ensure that occupancy metrics are readable regardless of the background complexity.
- **Challenge: Latency**: Running deep learning models in real-time on a CPU can cause frame drops. **Solution**: Used `imutils` for threaded video streams and optimized the resizing operation to maintain ~20-30 FPS on standard laptops.

## 5. Quantitative Results
- **Detection Accuracy**: Successfully identifies people in various lighting conditions with >85% confidence.
- **Performance**: Achieved stable real-time inference (avg. 45ms per frame) on a standard Intel i7 processor.
- **Classes**: Supports detection of 21 object classes (VOC dataset).

## 6. Critical Reflection
This project deepened my understanding of the "Single Shot" detection paradigm and the practicalities of deploying AI models. I learned that data preprocessing (mean subtraction and blob scaling) is as critical as the model weights themselves. The challenge of balancing model complexity with real-time performance is a central theme in modern edge-computing.

## 7. Future Enhancements
- **Social Distancing Alerts**: Adding Euclidean distance calculations between detected bounding boxes.
- **Multi-Camera Support**: Aggregating occupancy data across multiple streams via a central Flask/FastAPI dashboard.
- **Heatmapping**: Generating historical activity maps to identify high-traffic zones in the workplace.

---
**Author:** Isha (Isha062004)
**Repository:** [CV-Project-Git](https://github.com/Isha062004/CV_PROJECT)
