# Credit Card Fraud Detection

Only 492 of the 284,807 card transactions in this dataset are fraud, about 1 in 579. A model that never raises an alarm would be right 99.8% of the time and catch nothing. This project compares four ensemble models, and four ways of handling that imbalance, to see what finds the fraud.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZeynepSelinBuyruk/Credit-Card-Fraud-Detection-Ensemble-Learning/blob/main/Data_Mining_Final_Project_creditcard.ipynb)

## Results

XGBoost without any resampling did best on the validation set. On the test set it **caught 81 of the 98 frauds and raised 10 false alarms** among 56,864 normal transactions.

| Model | Strategy | Frauds caught (of 98) | False alarms | F1 | PR-AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| **XGBoost** | None | 81 | 10 | 0.857 | 0.876 |
| Stacking | None | 81 | 9 | 0.862 | 0.876 |
| Random Forest | Class weights | 82 | 10 | 0.863 | 0.860 |
| AdaBoost | SMOTE | 78 | 16 | 0.813 | 0.784 |

The rows are in order of validation F1. The strategy of each model was also chosen on the validation set, and the numbers in the table come from the test set. The first three models are only one or two transactions apart, so the test set is too small to call one of them the clear winner.

| Precision and recall of XGBoost | Effect of the decision threshold |
| --- | --- |
| <img src="images/xgboost-precision-recall.png" alt="Precision stays above 0.9 until recall reaches about 0.8, then drops quickly"> | <img src="images/xgboost-thresholds.png" alt="Precision rises and recall falls slowly as the threshold goes up"> |

### What the comparison shows

F1 on the test set for every combination:

| Model | None | Class weights | SMOTE | Undersampling |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.857 | 0.796 | 0.792 | 0.705 |
| Stacking | 0.862 | 0.872 | 0.845 | 0.819 |
| Random Forest | 0.867 | 0.863 | 0.839 | 0.810 |
| AdaBoost | 0.688 | 0.688 | 0.813 | 0.717 |

- **Resampling was not needed for the strong models.** SMOTE and undersampling lowered the F1 score of XGBoost, stacking and Random Forest. Only AdaBoost gained from them.
- **Undersampling was the weakest choice for those three.** It throws away most of the normal transactions, so the models raise more false alarms.
- **Accuracy says nothing here.** That is why the models are compared by F1 and PR-AUC.

## How it works

1. **Split:** 64% training, 16% validation and 20% test, with the same share of fraud in each part.
2. **Prepare:** scaling and resampling are steps of the model pipeline, so they only learn from the training set.
3. **Train:** each of the four models is trained with each of the four strategies.
4. **Set the threshold:** the validation set decides from which probability a transaction counts as fraud.
5. **Test:** precision, recall, F1, ROC-AUC and PR-AUC are measured on the test set.

| Model | Settings |
| --- | --- |
| Random Forest | 150 trees |
| AdaBoost | 150 weak learners, learning rate 0.6 |
| XGBoost | 250 rounds, depth 3, learning rate 0.08 |
| Stacking | Random Forest and XGBoost, combined by logistic regression with 3-fold cross-validation |

## Limits

- The numbers come from the run saved in the notebook. A new run with other library versions can shift them by a few transactions.
- The notebook's own summary picks the best strategy of each model by its test F1, which makes the results look slightly better than they are. The first table above uses the validation set for that choice instead.
- AdaBoost has no class weight setting in the notebook, so its first two columns are identical.
- The data covers two days of transactions from 2013, and most features are anonymised, so the results say little about other banks or newer kinds of fraud.

## Run it

The dataset is not in this repository because of its size. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

**In Google Colab:** open the notebook with the button at the top, upload `creditcard.csv` in the Files panel and choose **Runtime > Run all**.

**On your computer:**

```bash
git clone https://github.com/ZeynepSelinBuyruk/Credit-Card-Fraud-Detection-Ensemble-Learning.git
cd Credit-Card-Fraud-Detection-Ensemble-Learning
pip install -r requirements.txt
jupyter notebook
```

Before running the notebook, replace the `/content` folder in its paths with your own folder.

## Data

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) by the Machine Learning Group of Université Libre de Bruxelles (ULB).
