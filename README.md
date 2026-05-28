# Wine Classification Platform

An end-to-end Machine Learning pipeline implemented in Python to analyze and classify wine cultivars using chemical profiling. This project benchmarks four distinct classification algorithms, validates performance metrics, and extracts key features driving model decisions.

---

## 📌 Project Pipeline

1. **Exploratory Data Analysis:** Profiled the Scikit-Learn wine dataset structure, verifying a clean data matrix with zero missing values.
2. **Data Splitting:** Partitioned data into features ($X$) and targets ($y$) using an 80/20 train-test split with fixed random states for reproducibility.
3. **Feature Scaling:** Applied `StandardScaler` to normalize feature distributions. Calibration was performed strictly on the training set (`fit_transform`) and applied to the test set (`transform`) to systematically prevent data leakage.
4. **Model Benchmarking:** Evaluated and compared four classification architectures covering linear, instance-based, tree-based, and ensemble techniques.
5. **Feature Interpretability:** Extracted global feature weights from the ensemble model to identify the most significant chemical predictors.

---

## 🤖 Model Performance Comparison

The dataset evaluates four machine learning algorithms on test data accuracy:

| Machine Learning Model | Architecture Type | Test Accuracy |
| :--- | :--- | :--- |
| **Logistic Regression** | Linear Classification | 100% |
| **Random Forest** | Ensemble Learning | 100% |
| **Decision Tree** | Non-Linear Tree | 94.4% |
| **K-Nearest Neighbors (KNN)** | Distance-Based Instance | 94.4% |

### Random Forest Metrics Profile
To evaluate the stability of the perfect accuracy scores, a comprehensive classification report was generated across all three targets:

```text
              precision    recall  f1-score   support

     class_0       1.00      1.00      1.00        14
     class_1       1.00      1.00      1.00        14
     class_2       1.00      1.00      1.00         8

    accuracy                           1.00        36
   macro avg       1.00      1.00      1.00        36
weighted avg       1.00      1.00      1.00        36
