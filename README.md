# Crop-Disease-Detection
Hybrid Deep Learning-Based Crop Disease Detection Using LeViT-128S and Bidirectional Mamba-Inspired Architecture.

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Objectives](#objectives)
4. [Proposed Methodology](#proposed-methodology)
5. [System Architecture](#system-architecture)
6. [Dataset Description](#dataset-description)
7. [Model Architecture](#model-architecture)
8. [Technologies and Tools Used](#technologies-and-tools-used)
9. [Implementation](#implementation)
10. [Training and Evaluation](#training-and-evaluation)
11. [Results and Performance Analysis](#results-and-performance-analysis)
12. [Disease Prediction Outputs](#disease-prediction-outputs)
13. [Explainability and Heatmap Visualization](#explainability-and-heatmap-visualization)
14. [Limitations](#limitations)
15. [Future Enhancements](#future-enhancements)
16. [Team Members](#team-members)
17. [References](#references)

---

## 1. Project Overview

Crop Disease Detection is a hybrid deep learning-based system developed to identify diseases in Cucumber and Onion crops using leaf images.

The proposed system combines LeViT-128S and a Bidirectional Mamba-inspired architecture to extract image features and classify crop diseases.

### Supported Crops
- Cucumber
- Onion

### Disease Categories

| Crop | Disease |
|---|---|
| Cucumber | Healthy |
| Cucumber | Powdery Mildew |
| Cucumber | Downy Mildew |
| Onion | Healthy |
| Onion | Iris Yellow Virus |
| Onion | Leaf Blight |

### Key Features
- Image-based disease classification
- Hybrid deep learning architecture
- Six-class disease prediction
- Prediction confidence score
- Occlusion-based heatmap visualization

### Project Objective

To develop an image-based disease detection system that identifies crop health conditions and provides visual explanations of model predictions.

---

## 2. Problem Statement

Crop diseases significantly affect agricultural productivity, crop quality and farmers' income. Traditional disease identification mainly depends on manual observation and expert knowledge, which can be time-consuming and may lead to incorrect identification.

Different crop diseases often exhibit similar visual symptoms, making accurate identification difficult.

This project addresses these challenges by developing an automated image-based crop disease detection system for Cucumber and Onion leaves using a hybrid deep learning architecture.

The proposed system combines LeViT-128S and a Bidirectional Mamba-inspired model to improve feature extraction and classify six crop health conditions.

The system also provides prediction confidence and occlusion-based heatmap visualization to help users understand the regions influencing the model's predictions.
