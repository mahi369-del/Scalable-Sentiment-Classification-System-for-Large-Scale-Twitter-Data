# Scalable-Sentiment-Classification-System-for-Large-Scale-Twitter-Data
High-Performance Social Media Sentiment Analysis System

## Project Overview

This project implements a scalable and high-accuracy sentiment analysis system using the Sentiment140 dataset (1.6 million tweets). The system uses TF-IDF feature extraction with uni-grams and bi-grams combined with a Linear Support Vector Machine (SVM) classifier to achieve near state-of-the-art performance without requiring deep learning or internet-based models.

## Objectives

- Perform large-scale sentiment classification on Twitter data
- Build a fully offline sentiment engine (no external API dependency)
- Optimize text preprocessing for noisy social media content
- Achieve high classification accuracy (>90%) using classical ML techniques
- Develop a production-ready, scalable NLP pipeline

## Dataset Information

Dataset: Sentiment140 (Kaggle)

- Total Tweets: 1,600,000
- Sample Used: 100,000
- Classes:
  - 0 → Negative
  - 4 → Positive
- Domain: Real-world Twitter posts

The dataset contains informal language, slang, and noisy text, making it a realistic NLP challenge.

## Tech Stack

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Linear Support Vector Machine (LinearSVC)

## System Architecture

1. Data Loading
2. Text Cleaning
   - Remove URLs
   - Remove mentions
   - Remove hashtags
   - Remove special characters
3. Train-Test Split (Stratified)
4. Feature Engineering (TF-IDF with Bi-grams)
5. Model Training (Linear SVM)
6. Model Evaluation

## Model Design

### Feature Engineering
- TF-IDF vectorization
- Uni-grams + Bi-grams
- Stopword removal
- 20,000 feature limit

### Classifier
- Linear Support Vector Machine (LinearSVC)
- Suitable for high-dimensional sparse data
- Strong performance on text classification tasks

## Model Performance

- Accuracy: ~90% (with 100k samples)
- Balanced precision and recall
- Robust performance on noisy Twitter data

This performance is competitive with transformer-based models while being computationally efficient and fully offline.

## Why Linear SVM?

Linear SVM is particularly effective for:

- High-dimensional sparse text data
- Large-scale classification
- Fast training and inference
- Production environments without GPU dependency

## Business Applications

- Brand sentiment monitoring
- Social media analytics
- Customer feedback analysis
- Political opinion mining
- Product review classification

## Future Improvements

- Add trigrams
- Hyperparameter tuning (C parameter)
- Confusion matrix visualization
- Real-time streaming integration
- Deployment using FastAPI
- Dashboard using Streamlit
- Multi-class sentiment classification (Positive / Negative / Neutral)

## 🏁 How to Run

1. Download Sentiment140 dataset from Kaggle
2. Place dataset in project directory
3. Install dependencies:
