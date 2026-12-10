# ⚽ AI Football Analysis System

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Computer%20Vision-blue?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-K--Means-orange?style=flat-square)

An AI-powered football video analysis system that uses computer vision and machine learning to track players, analyze ball possession, and estimate player performance.

## 📸 Project Preview

![Football Analysis System](assets/football_analysis.png)

## 🎬 Demo

![Football Analysis Demo](assets/demo.gif)

## ✨ Features

- Player, goalkeeper, referee and ball detection
- Player tracking using ByteTrack
- Team classification using K-Means clustering
- Ball possession and team ball control estimation
- Camera movement estimation
- Perspective transformation
- Player speed and distance estimation
- Annotated video output

## 🛠️ Technologies

Python · YOLO · OpenCV · ByteTrack · Supervision · Scikit-learn · NumPy · Pandas

## 🚀 Getting Started

Install the dependencies:

```bash
pip install -r requirements.txt
```

Place the input video in `input_videos/` and the trained model (`best.pt`) in `models/`. Ensure the video path in `main.py` matches your input file.

Run the application:

```bash
python main.py
```

The processed video will be saved in the `output_videos/` directory.

## 📊 How It Works

```mermaid
flowchart TD
    A[Input Video] --> B[Object Detection]
    B --> C[Object Tracking]
    C --> D[Team Classification and Ball Control]
    C --> E[Camera and Perspective Correction]
    E --> F[Speed and Distance Estimation]
    D --> G[Annotated Output Video]
    F --> G
```

## 📝 Note

Tracking, possession, speed and distance are estimated from video footage and may vary depending on detection accuracy and camera movement.
