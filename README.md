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


---

## 3. Objectives

- Develop an automated image-based disease detection system for Cucumber and Onion.
- Classify six healthy and diseased leaf categories.
- Extract visual features using LeViT-128S.
- Capture contextual information using a Bidirectional Mamba-inspired branch.
- Combine features from both branches for classification.
- Evaluate the model using accuracy, precision, recall, F1-score and confusion matrix.
- Generate prediction confidence scores.
- Visualize influential leaf regions using occlusion-based heatmaps.

## 4. Proposed Methodology

The project follows a deep learning-based image classification methodology.

The implementation consists of the following stages:

1. Dataset collection and organization.
2. Duplicate image removal.
3. Image preprocessing and resizing.
4. Data augmentation.
5. Dataset splitting.
6. Feature extraction using LeViT-128S.
7. Bidirectional state-space feature extraction.
8. Feature fusion and classification.
9. Model training and validation.
10. Testing and performance evaluation.
11. Disease prediction and heatmap generation.

## 5. System Architecture

The proposed system uses two parallel feature extraction branches.

- Input: Crop leaf image.
- Branch 1: LeViT-128S feature extraction.
- Branch 2: Bidirectional Mamba-inspired feature extraction.
- Feature fusion: Concatenation of extracted features.
- Classification: Fully connected classification head.
- Output: Six-class disease prediction.

The system also includes an occlusion-based explanation module to visualize influential image regions.

**Architecture diagram:** To be added from the original project report.

## 6. Dataset Description

The dataset contains 8,012 images after duplicate removal.

Two crop categories are considered:

### Cucumber
- Healthy – 942 images
- Powdery Mildew – 1,201 images
- Downy Mildew – 1,307 images

### Onion
- Healthy – 1,704 images
- Iris Yellow Virus – 1,551 images
- Leaf Blight – 1,307 images

### Dataset Split

| Dataset | Images |
|---|---:|
| Training | 5,608 |
| Validation | 1,202 |
| Testing | 1,202 |
| Total | 8,012 |

The dataset was divided using stratified sampling in a 70:15:15 ratio.

Dataset images are not included in this repository. Refer to the dataset documentation for access information.

## 7. Model Architecture

### LeViT-128S

LeViT-128S is used as a pretrained feature extraction network. It captures local visual patterns and important disease-related textures.

### Bidirectional Mamba-Inspired Branch

The second branch processes image patches in forward and backward directions to capture contextual information across the leaf.

### Feature Fusion

The extracted feature representations are concatenated and passed through a dropout layer and a fully connected classification head.

The final classifier predicts one of six crop disease categories.

## 8. Technologies and Tools Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | Image preprocessing |
| timm | Pretrained LeViT model |
| NumPy | Numerical operations |
| Pandas | Dataset management |
| Scikit-learn | Model evaluation |
| Matplotlib | Result visualization |
| SciPy | Heatmap processing |
| Pillow | Image processing |
| Google Colab | Development and training |
| Google Drive | Dataset and model storage |
| Draw.io | Architecture diagrams |

## 9. Implementation

The project was implemented using Python and PyTorch in Google Colab.

The implementation includes:

- Dataset loading and validation.
- Image preprocessing.
- Data augmentation.
- LeViT-128S feature extraction.
- Bidirectional state-space feature extraction.
- Feature concatenation.
- Classification head implementation.
- Model training and checkpoint saving.
- Disease prediction.
- Occlusion-based heatmap generation.

Source code and implementation notebooks will be added to the repository.

## 10. Training and Evaluation

The model was trained using the following configuration:

| Parameter | Configuration |
|---|---|
| Image input size | 224 × 224 |
| Training epochs | 30 |
| Batch size | 32 |
| Optimizer | AdamW |
| Loss function | Weighted Cross-Entropy |
| Learning rate strategy | As configured in training |
| Training environment | Google Colab |
| GPU | NVIDIA T4 |

The training process uses data augmentation, class weighting, validation monitoring and early stopping.

## 11. Results and Performance Analysis

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Class-wise classification performance

Training and validation accuracy graphs, loss graphs and confusion matrix will be included in the results folder.

**Note:** Final performance figures will be published after reconciling the different test-set results reported in the project document.

## 12. Disease Prediction Outputs

The prediction module accepts an uploaded leaf image and produces:

- Predicted crop name.
- Predicted health condition.
- Identified disease category.
- Prediction confidence.
- Top predicted class probabilities.

Actual prediction screenshots will be added here.

## 13. Explainability and Heatmap Visualization

An occlusion-based visualization technique is used to identify image regions that influence the model's prediction.

The method systematically masks portions of the input image and observes changes in the predicted class probability.

The resulting heatmap highlights influential regions and provides a visual explanation of the classification output.

## 14. Limitations

- The model supports only two crop types.
- Classification is restricted to six predefined categories.
- Performance may vary with lighting, background and image quality.
- Further testing with diverse field images is required.
- The model may incorrectly classify images outside its supported categories.

## 15. Future Enhancements

- Extend the system to additional crops.
- Include more disease categories.
- Improve performance on real-world field images.
- Explore mobile application integration.
- Optimize inference for resource-constrained devices.
- Expand disease explanation and visualization capabilities.

## 16. Team Members

This project was developed as an academic team project.

| Sl. No. | Team Member |
|---|---|
| 1 | Harshitha K |
| 2 | Savitha K |
| 3 | Rohini |
| 4 | Laxmi Rajendra Halemani |

## 17. References

The project draws on research related to:

1. LeViT: A Vision Transformer in ConvNet's Clothing for Faster Inference.
2. Mamba: Linear-Time Sequence Modeling with Selective State Spaces.
3. Vision Mamba: Efficient Visual Representation Learning with Bidirectional State Space Model.
4. Visualizing and Understanding Convolutional Networks.
5. Research on deep learning-based plant disease classification.

Full bibliographic details and dataset sources will be documented in the references file.
