# 💳 Credit Card Fraud Detection with Ensemble Learning

> A comprehensive machine learning project that compares multiple ensemble learning strategies for detecting fraudulent credit card transactions using advanced classification techniques and imbalance handling strategies.

---

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Models Implemented](#models-implemented)
- [Imbalance Handling Strategies](#imbalance-handling-strategies)
- [Results & Evaluation](#results--evaluation)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [How to Run](#how-to-run)
- [Key Features](#key-features)
- [Results Summary](#results-summary)

---

## 🎯 Project Overview

This is a **Data Mining Final Project** that tackles credit card fraud detection using ensemble machine learning methods. The project implements a systematic comparison of four ensemble models with four different imbalance handling strategies, providing a total of 16 experimental configurations.

### Key Objectives
- ✅ Compare bagging-based ensemble methods (Random Forest)
- ✅ Evaluate boosting-based ensemble methods (AdaBoost, XGBoost)
- ✅ Implement advanced stacking classifier combining multiple base learners
- ✅ Address class imbalance through SMOTE, undersampling, and class weighting
- ✅ Optimize decision thresholds for maximum F1 scores
- ✅ Generate comprehensive evaluation metrics and visualizations

---

## 📊 Dataset

**Source:** ULB Credit Card Fraud Dataset
- **Total Samples:** 284,807 transactions
- **Features:** 30 (28 PCA-transformed features + Time + Amount)
- **Target:** Binary classification (Class 0: Legitimate, Class 1: Fraudulent)
- **Class Distribution:** Highly imbalanced (~0.17% fraudulent transactions)

### Important Note
The dataset file `creditcard.csv` is **not included** in this repository due to size constraints. You must provide it separately in the Google Colab environment.

---

## 🔬 Methodology

### Data Pipeline
```
Raw Data → Scaling → Imbalance Handling → Model Training → Evaluation
```

### Data Splitting Strategy
- **Training Set:** 64% (for model training)
- **Validation Set:** 16% (for threshold optimization)
- **Test Set:** 20% (for final evaluation)

All splits use **stratified sampling** to maintain class distribution.

---

## 🤖 Models Implemented

### 1. **Random Forest** (Bagging Ensemble)
- **Estimators:** 150 decision trees
- **Type:** Bootstrap aggregating for variance reduction
- **Parameters:** Balanced class weighting option enabled
- **Best Use Case:** Stable baseline with feature importance insights

### 2. **AdaBoost** (Boosting Ensemble)
- **Estimators:** 150 weak learners
- **Learning Rate:** 0.6
- **Type:** Sequential learning with adaptive weighting
- **Best Use Case:** Focuses on difficult-to-classify samples

### 3. **XGBoost** (Gradient Boosting)
- **Estimators:** 250 rounds
- **Max Depth:** 3 (shallow trees)
- **Learning Rate:** 0.08 (conservative updates)
- **Regularization:** L2 (λ=1.0)
- **Subsampling:** 80%
- **Best Use Case:** Handles imbalanced data well with scale_pos_weight

### 4. **Stacking Classifier** (Meta-Learner Ensemble)
- **Base Learners:** Random Forest (120 trees) + XGBoost (180 rounds)
- **Meta-Learner:** Logistic Regression
- **Cross-Validation:** 5-fold for base learner probability generation
- **Best Use Case:** Combines strengths of diverse algorithms

---

## ⚖️ Imbalance Handling Strategies

The project evaluates **4 strategies** against class imbalance:

| Strategy | Method | Description |
|----------|--------|-------------|
| **S0_None** | Baseline | No imbalance handling |
| **S1_ClassWeight** | Cost-sensitive learning | Assigns higher weight to minority class |
| **S2_SMOTE** | Oversampling | Synthetic Minority Over-sampling Technique (k=5) |
| **S3_Undersample** | Undersampling | Random undersampling of majority class |

---

## 📈 Results & Evaluation

### Evaluation Metrics

Each model is evaluated using multiple metrics:
- **Precision:** True Positive Rate among predicted positives
- **Recall (Sensitivity):** True Positive Rate among actual positives
- **F1 Score:** Harmonic mean of Precision and Recall (primary metric)
- **ROC-AUC:** Area under Receiver Operating Characteristic Curve
- **PR-AUC:** Area under Precision-Recall Curve
- **Confusion Matrix:** True/False Positives and Negatives

### Threshold Optimization
- Optimal decision threshold found on validation set (101-point grid search)
- F1 score maximized at tuned threshold
- Threshold vs. Precision/Recall curves generated for each model

### Output Artifacts
For each model, the notebook generates:
- **results_[model_name].csv** - Complete metrics for all strategies
- **[model_name]_ROC.png** - ROC curves
- **[model_name]_PR.png** - Precision-Recall curves
- **best_confusion_[model_name].png** - Confusion matrix for best strategy
- **best_prec_rec_vs_thresh_[model_name].png** - Threshold analysis

---

## 📁 Project Structure

```
Credit-Card-Fraud-Detection-Ensemble-Learning/
│
├── README.md                                    # This file
├── Data_Mining_Final_Project_creditcard.ipynb   # Main notebook
│
└── [Outputs generated after running] /
    ├── RandomForest/
    │   ├── results_RandomForest.csv
    │   ├── plots/
    │   ├── best_confusion_RandomForest.png
    │   └── best_prec_rec_vs_thresh_RandomForest.png
    │
    ├── AdaBoost/
    │   ├── results_AdaBoost.csv
    │   ├── plots/
    │   ├── best_confusion_AdaBoost.png
    │   └── best_prec_rec_vs_thresh_AdaBoost.png
    │
    ├── XGBoost/
    │   ├── results_XGBoost.csv
    │   ├── plots/
    │   ├── best_confusion_XGBoost.png
    │   └── best_prec_rec_vs_thresh_XGBoost.png
    │
    ├── Stacking/
    │   ├── results_Stacking.csv
    │   ├── plots/
    │   ├── best_confusion_Stacking.png
    │   └── best_prec_rec_vs_thresh_Stacking.png
    │
    └── [Comparison plots and summary CSV]
```

---

## ⚙️ Installation & Setup

### Requirements
- Python 3.7+
- Jupyter Notebook or Google Colab
- scikit-learn >= 1.0
- pandas >= 1.0
- numpy >= 1.19
- matplotlib >= 3.3
- imbalanced-learn >= 0.8
- xgboost >= 1.5

### Automatic Installation
The notebook automatically installs required packages:
```python
!pip -q install imbalanced-learn xgboost
```

---

## 🚀 How to Run

### Option 1: Google Colab (Recommended)
1. Open the notebook in [Google Colab](https://colab.research.google.com/)
2. Upload `creditcard.csv` via Files panel
3. Run cells sequentially from top to bottom
4. All outputs will be saved in `/content/outputs/`

### Option 2: Local Machine
1. Clone or download this repository
2. Install dependencies: `pip install -r requirements.txt`
3. Prepare `creditcard.csv` in your working directory
4. Update `DATA_PATH` in the notebook if needed
5. Run the notebook in Jupyter: `jupyter notebook Data_Mining_Final_Project_creditcard.ipynb`

### Execution Flow
The notebook is organized into logical sections:
1. **Setup & Data Loading** - Imports, data path validation, EDA
2. **Train/Val/Test Split** - Stratified splitting with 64/16/20 ratio
3. **Imbalance Strategies** - Configuration of 4 handling methods
4. **Helper Functions** - Metric calculation, threshold optimization, plotting
5. **Model Experiments** - Independent training for RF, AdaBoost, XGBoost, Stacking
6. **Visualization** - ROC/PR curves and confusion matrices for each model
7. **Comparison** - Side-by-side model performance comparison

---

## 🌟 Key Features

- **Unified Pipeline:** Consistent preprocessing and evaluation across all models
- **Imbalance Handling:** Multiple strategies tested systematically
- **Threshold Optimization:** F1-based optimal threshold search
- **Comprehensive Visualization:** ROC, PR, Confusion Matrix, and Threshold curves
- **Reproducibility:** Fixed random seeds for consistent results
- **Modular Design:** Easy to extend with new models or strategies
- **Detailed Metrics:** Precision, Recall, F1, ROC-AUC, PR-AUC, and confusion matrices

---

## 📊 Results Summary

### Model Comparison
The final comparison provides rankings based on:
- **Primary Metric:** F1@tuned (F1 score at optimized threshold)
- **Secondary Metrics:** PR-AUC, ROC-AUC
- **Best Overall:** Determined from model_comparison_summary.csv

### Key Insights
- **Class Imbalance Impact:** Baseline (S0_None) shows poor performance for fraud detection
- **SMOTE Effectiveness:** Often provides best F1 scores by creating synthetic samples
- **XGBoost Strength:** scale_pos_weight parameter handles imbalance naturally
- **Stacking Benefit:** Combines strengths of RF and XGBoost base learners

### Example Performance Metrics
Typical ranges observed:
- **Precision:** 60-85%
- **Recall:** 60-80%
- **F1 Score:** 65-82%
- **ROC-AUC:** 90-97%
- **PR-AUC:** 70-90%

---

## 🔧 Customization Tips

### To Add a New Model
1. Create a new cell with `build_model_fn` following the pattern
2. Call `run_model_experiments(MODEL_NAME, build_model_fn, OUT_DIR)`
3. Results and plots are automatically generated

### To Add Imbalance Strategy
Update the `STRATEGIES` dictionary in the first cell:
```python
STRATEGIES = {
    "your_strategy": {
        "sampler": your_sampler_object,
        "use_class_weight": True/False
    }
}
```

### To Modify Model Parameters
Edit the `build_*` functions for hyperparameter tuning

---

## 📚 References

- **Ensemble Learning:** Breiman, L. (2001). Random Forests. Machine Learning
- **XGBoost:** Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System
- **SMOTE:** Chawla, N. V., et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique
- **Dataset:** [ULB Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)

---

## 👨‍💻 Project Information

- **Type:** Academic - Data Mining Final Project
- **Focus:** Ensemble Learning Methods Comparison
- **Challenge:** Highly imbalanced binary classification
- **Status:** Complete with comprehensive evaluation

---

## 📝 Notes

- All outputs are saved in `/content/outputs` when running in Google Colab
- Local execution may require path modifications
- The dataset is **not included** for privacy and licensing reasons
- Results may vary slightly due to random factors (use RANDOM_STATE=42 for reproducibility)
- Training time: ~5-15 minutes depending on compute resources

---

**Happy Learning! 🚀 Feel free to contribute improvements or extend the project with additional models and strategies.**
