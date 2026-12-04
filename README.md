# Term Deposit Subscription Prediction

**Machine Learning Classification | Apziva AI Residency Project 2**

## Project Overview

This project aims to predict whether a customer will subscribe to a term deposit based on customer information and marketing campaign data.

The project target is to achieve at least 81% classification accuracy using 5-fold cross-validation, while identifying customer segments with higher subscription rates and determining which features are most useful for prediction.

## Dataset Description

The dataset contains 40,000 customer records from the direct marketing campaigns of a European banking institution, including 13 input features and one binary target variable.

**Target Variable:**

- **y:** Term deposit subscription (0 = No, 1 = Yes)

**Input Features:**

| Feature | Description |
|---|---|
| age | Customer age |
| job | Type of occupation |
| marital | Marital status |
| education | Education level |
| default | Credit default status |
| balance | Average yearly account balance in euros |
| housing | Housing loan status |
| loan | Personal loan status |
| contact | Contact communication type |
| day | Last contact day of the month |
| month | Last contact month of the year |
| duration | Last contact duration in seconds |
| campaign | Number of contacts during the campaign |

**Class Distribution:**

| Class | Count | Percentage |
|---|---:|---:|
| Not Subscribed | 37,104 | 92.76% |
| Subscribed | 2,896 | 7.24% |

Given the highly imbalanced nature of the dataset, accuracy, balanced accuracy, precision, recall, and F1 score are used to evaluate model performance.

## Methodology and Results

### 1. Exploratory Data Analysis

Customer demographics, financial characteristics, and marketing campaign information were analyzed to identify patterns associated with term deposit subscriptions.

The results suggest that the following customer segments tend to have higher subscription rates:

- Customers younger than 40 or aged 60 and above.
- Single or divorced customers.
- Customers with tertiary education.
- Customers with account balances between €2,000 and €50,000.
- Customers without housing or personal loans.

Longer call durations, mobile phone contact, and certain months of the year were also associated with higher subscription rates.

### 2. Data Preparation and Evaluation Strategy

The dataset was divided into an 80% training set and a 20% held-out test set using stratified sampling.

Repeated Stratified 5-Fold Cross-Validation with 5 repeats was used to generate 25 consistent validation splits for model comparison.

One-hot encoding, binary encoding, and standard scaling were applied where appropriate. CatBoost handled categorical features directly.

### 3. Baseline Model Evaluation

Five classification models were evaluated using their default hyperparameters, along with a Dummy Classifier as a reference baseline.

| Model | Accuracy | Balanced Accuracy | Recall | F1 |
|---|---:|---:|---:|---:|
| Dummy Classifier | 92.76% | 50.00% | 0.00% | 0.0000 |
| Logistic Regression | 93.50% | 63.53% | 28.48% | 0.3879 |
| Decision Tree | 91.63% | 69.86% | 44.41% | 0.4345 |
| Random Forest | 93.55% | 64.44% | 30.40% | 0.4052 |
| XGBoost | 93.63% | 70.47% | 43.39% | 0.4964 |
| CatBoost | 93.94% | 70.23% | 42.49% | 0.5037 |

CatBoost achieved the highest baseline F1 score. However, despite their high accuracy, none of the baseline models successfully identified more than half of the actual subscribers.

### 4. Class Imbalance Treatment

Four class imbalance treatment methods were evaluated:

- Class Weight Adjustment
- Random Oversampling
- Random Undersampling
- SMOTENC

Resampling was performed within each training fold to avoid data leakage.

Five promising model configurations were selected for further analysis.

| Model Configuration | Balanced Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| CatBoost (Undersampling) | 88.80% | 33.73% | 91.66% | 0.4931 |
| CatBoost (Weighted) | 88.13% | 39.87% | 86.43% | 0.5457 |
| XGBoost (Weighted) | 84.29% | 43.24% | 76.42% | 0.5522 |
| Random Forest (Undersampling) | 88.04% | 32.67% | 90.67% | 0.4803 |
| Logistic Regression (SMOTENC) | 84.30% | 33.79% | 81.01% | 0.4768 |

Class imbalance treatment substantially improved minority-class identification. XGBoost with class weight adjustment achieved the highest F1 score, while CatBoost with undersampling achieved the highest balanced accuracy and recall.

### 5. Feature Selection

Two feature selection approaches were explored:

**Business-Driven Feature Selection:** All five marketing-related features were removed to evaluate whether customer information alone could provide sufficient predictive performance. The best F1 score dropped to 0.1773, and none of the five tested models achieved the required accuracy of 81%.

**Mutual Information:** Features were ranked by their individual association with the target variable.

| Feature  | Mean MI Score |
|----------|--------------:|
| duration |        0.0787 |
| month    |        0.0112 |
| contact  |        0.0044 |
| day      |        0.0044 |
| balance  |        0.0035 |
| age      |        0.0033 |
| campaign |        0.0018 |
| job      |        0.0018 |
| marital  |        0.0016 |
| housing  |        0.0014 |
| education|        0.0012 |
| loan     |        0.0005 |
| default  |        0.0002 |

Call duration was by far the most informative individual feature, followed by contact month, contact method, and contact day. Among customer-related features, account balance and age provided the most information, while personal loan and credit default status were the least informative.

Models using the top 8, top 10, and all 13 features were compared. Reducing the number of features did not meaningfully improve model performance. Therefore, all 13 original features were retained.

### 6. Hyperparameter Tuning

Three model configurations were selected for hyperparameter tuning based on predictive performance, model diversity, and computational requirements.

Randomized Search was performed using 50 hyperparameter configurations and 5-fold cross-validation, with F1 as the optimization metric.

| Model Configuration | Before Tuning (F1) | After Tuning (F1) |
|---|---:|---:|
| CatBoost (Undersampling) | 0.4931 | 0.4926 |
| XGBoost (Weighted) | 0.5522 | 0.5638 |
| Logistic Regression (SMOTENC) | 0.4768 | 0.4815 |

Hyperparameter tuning provided modest improvements for XGBoost and Logistic Regression. CatBoost achieved slightly better performance with its original hyperparameters.

### 7. Decision Threshold Optimization

Decision thresholds ranging from 0.05 to 0.95, with increments of 0.05, were evaluated for the four remaining model configurations.

F1 was prioritized to achieve a balance between precision and recall while maintaining an accuracy of at least 81%.

| Model Configuration | Default F1 | Best Threshold | Optimized F1 |
|---|---:|---:|---:|
| CatBoost (Undersampling) | 0.4931 | 0.85 | 0.5744 |
| XGBoost (Weighted) | 0.5522 | 0.65 | 0.5600 |
| XGBoost (Weighted) - Tuned | 0.5638 | 0.60 | 0.5668 |
| Logistic Regression (SMOTENC) - Tuned | 0.4815 | 0.75 | 0.5286 |

CatBoost with random undersampling and a decision threshold of 0.85 achieved the highest mean cross-validation F1 score and was selected as the final model.

## Model Performance Progression

| Stage | Best Model by F1 | CV Accuracy | CV F1 |
|---|---|---:|---:|
| Baseline Evaluation | CatBoost | 93.94% | 0.5037 |
| Class Imbalance Treatment | XGBoost (Weighted) | 91.02% | 0.5522 |
| Feature Selection | XGBoost (Weighted, All Features) | 91.02% | 0.5522 |
| Hyperparameter Tuning | XGBoost (Weighted, Tuned) | 91.89% | 0.5638 |
| Threshold Optimization | CatBoost (Undersampling) | 92.84% | 0.5744 |

These results represent the best observed cross-validation performance at each stage, rather than performance on the independent test set.

## Final Model Evaluation

**Final Model Configuration:**

- Model: CatBoost
- Class Imbalance Treatment: Random Undersampling
- Features: All 13 original features
- Hyperparameters: Default
- Decision Threshold: 0.85

The selected model was trained on the entire training set and evaluated on the held-out test set without further optimization.

| Metric | Cross-Validation | Test Set |
|---|---:|---:|
| Accuracy | 92.84% | 92.56% |
| Balanced Accuracy | 80.81% | 81.26% |
| Precision | 50.47% | 49.00% |
| Recall | 66.75% | 68.05% |
| F1 Score | 0.5744 | 0.5698 |

The final model exceeded the 81% cross-validation accuracy target. The test results were consistent with the cross-validation results, suggesting good generalization performance on the held-out data.

The model successfully identified 68.05% of actual subscribers with a precision of 49.00%, compared with the original subscription rate of 7.24%.

## Discussion and Limitations

Class imbalance treatment and decision threshold adjustment provided more meaningful improvements than feature selection and hyperparameter tuning.

The EDA and Mutual Information results suggest that marketing campaign characteristics are generally more informative than customer characteristics. However, the observed relationships do not necessarily imply causation.

One major limitation is that call duration, the most informative feature, is unavailable before customer contact. The current model is therefore not directly suitable for initial customer targeting.

CatBoost with class weight adjustment also demonstrated promising performance but was excluded from further optimization due to computational constraints.

Further investigation using features available before customer contact, business-specific costs, and independent marketing campaign data is needed to determine the model's practical value.

## Project Files

- `term_deposit_marketing.ipynb` — Complete analysis, model training, evaluation, and conclusions.
- `requirements.txt` — Required Python packages.
- `data/` — Original term deposit marketing dataset in CSV format.
