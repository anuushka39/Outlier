# 💳 OUTLIER — Financial Fraud Detection 

<p align="center">
  <b>Identifying suspicious financial transactions through machine learning and data-driven analysis.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Machine%20Learning-Classification-orange" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/CatBoost-Final%20Model-yellow" alt="CatBoost">
  <img src="https://img.shields.io/badge/Dataset-LicenseMIT-green" alt="License">
</p>

---

## 📌 Overview

Financial fraud is a growing concern as digital payment systems process millions of transactions every day. Identifying suspicious transactions among a large volume of legitimate activity is challenging, especially when fraudulent transactions represent only a very small percentage of the overall data.

**Outlier** explores how machine learning can help identify potentially fraudulent financial transactions by learning patterns from historical transaction data.

The project uses the financial transaction dataset, containing approximately **6.36 million transactions**, and evaluates five classification algorithms to identify an effective approach to fraud detection.

### Why Accuracy Is Not Enough

Fraud detection is a highly imbalanced classification problem, where legitimate transactions significantly outnumber fraudulent ones.
In such datasets, a model can achieve very high accuracy simply by predicting most transactions as legitimate, while still missing a large proportion of actual fraud cases.
Therefore, accuracy alone does not provide a reliable picture of fraud detection performance.

This project focuses on:

- **Precision:** How many transactions flagged as fraudulent were actually fraudulent? Higher precision helps reduce false alarms.
- **Recall:** How many actual fraudulent transactions did the model successfully detect? Higher recall helps prevent fraud from going unnoticed.
- **F1-score:** Balances precision and recall.
- **ROC-AUC:** Measures how effectively the model distinguishes between fraudulent and legitimate transactions across different thresholds.
- **PR-AUC (Average Precision):** Evaluates the precision–recall trade-off and is particularly informative when the positive class is rare.

### What the Results Tell Us

All models achieved high accuracy, but their ability to identify fraudulent transactions varied considerably. This highlights why accuracy alone was not used to select the final model.

For example, Logistic Regression achieved approximately **94.57% accuracy** and **94.03% recall**, but its precision was only **2.19%**. This means that a large number of legitimate transactions were incorrectly flagged as fraudulent.
Random Forest achieved a higher F1-score and precision, while CatBoost performed better in terms of PR-AUC and recall.
These differences show that model selection depends on the objective: detecting more fraud cases, reducing false alarms, or balancing both.
So rather than relying solely on accuracy, the project focuses on metrics such as Precision, Recall, F1-score, ROC-AUC, and PR-AUC to understand how effectively each model identifies fraudulent activity while controlling false alarms.

## 🏆 Final Model Selection: CatBoost

CatBoost was selected as the final model using a **PR-AUC-first selection strategy**, with F1-score and precision considered as additional evaluation metrics.

It achieved:

| Metric | CatBoost |
|---|---:|
| Accuracy | 99.9663% |
| Precision | 91.67% |
| Recall | 81.29% |
| F1-score | 86.17% |
| ROC-AUC | 99.92% |
| PR-AUC | 95.03% |

CatBoost achieved the highest PR-AUC (**0.9503**) among the evaluated models, indicating the strongest precision–recall performance under this selection criterion.
Although Random Forest achieved a slightly higher F1-score (**0.8664**) and precision (**96.37%**), CatBoost offered better recall and PR-AUC.
Since identifying fraudulent transactions is the primary objective, PR-AUC was prioritized over accuracy when selecting the final model.
The complete CatBoost pipeline, including preprocessing and the trained classifier, was saved using Joblib for reuse in the Streamlit application.

> **Evaluation Note:** The reported metrics were calculated on the test set, which was also used for model selection. Therefore, these results should be treated as reported test performance rather than an independent final evaluation. A separate validation set would be needed for unbiased model selection.


### 🎯 Project Objective

Build and evaluate a machine learning-based fraud detection system that can:

- Identify suspicious transactions based on transaction patterns and account balance changes.
- Distinguish fraudulent transactions from legitimate ones.
- Handle the challenges of highly imbalanced classification.
- Compare multiple machine learning algorithms using relevant evaluation metrics.
- Select a suitable model based on its fraud detection performance.
- Save the trained preprocessing and classification pipeline for future predictions.

---

## 📑 Table of Contents

- [Why Fraud Detection?](#-why-fraud-detection)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Data Preprocessing](#-data-preprocessing)
- [Models Implemented](#-models-implemented)
- [Model Evaluation](#-model-evaluation)
- [Model Selection](#-model-selection)
- [Evaluation Visualizations](#-evaluation-visualizations)
- [Feature Importance](#-feature-importance)
- [Model Saving and Loading](#-model-saving-and-loading)
- [Making Predictions](#-making-predictions)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation and Setup](#-installation-and-setup)
- [Future Improvements](#-future-improvements)
- [Conclusion](#-conclusion)
- [Project Pitch](#-project-pitch)

---

## 🔍 Why Fraud Detection?

Not every transaction is legitimate, but not every unusual transaction is fraudulent either. A useful fraud detection system must identify suspicious activity without unnecessarily flagging genuine customers.

This creates two important challenges:

- **False Negatives:** Fraudulent transactions that the model fails to detect, potentially resulting in financial losses.
- **False Positives:** Legitimate transactions incorrectly classified as fraudulent, which can lead to unnecessary investigations or inconvenience.

There is also the challenge of class imbalance. Fraudulent transactions make up only a small proportion of the dataset, meaning a model could achieve very high accuracy simply by predicting most transactions as legitimate.

For this reason, the objective is not simply to maximize accuracy. It is to build a model that can distinguish fraudulent activity effectively while maintaining a reasonable balance between detecting fraud and avoiding false alarms.

---

## 📂 Dataset

This project uses the **Fraud Detection Dataset**, which simulates mobile financial transactions based on real-world transaction patterns.

https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset/data

| Dataset Attribute | Description |
|---|---|
| Dataset | Fraud Detection Dataset |
| Total records | Approximately 6.36 million |
| Target variable | `isFraud` |
| Classification type | Binary classification |
| Class 0 | Legitimate transaction |
| Class 1 | Fraudulent transaction |
| Data type | Synthetic financial transaction data |

### Features Used

The model uses transaction details and account balance information to identify suspicious patterns.

| Feature | Description |
|---|---|
| `amount` | Amount involved in the transaction |
| `type` | Type of transaction, such as TRANSFER or CASH_OUT |
| `oldbalanceOrg` | Origin account balance before the transaction |
| `newbalanceOrig` | Origin account balance after the transaction |
| `oldbalanceDest` | Destination account balance before the transaction |
| `newbalanceDest` | Destination account balance after the transaction |

The target variable is `isFraud`, which indicates whether a transaction is fraudulent or legitimate.

---

## ⚙️ Project Workflow

The project follows a machine learning workflow, from preparing transaction data to comparing classifiers and saving the selected model.

```mermaid
flowchart TD
    A["PaySim Transaction Dataset"] --> B["Data Exploration and Analysis"]
    B --> C["Data Cleaning and Feature Selection"]
    C --> D["Preprocessing"]
    D --> E["Train-Test Split"]
    E --> F["Train Multiple Classifiers"]
    F --> G["Model Evaluation"]
    G --> H["Compare Performance"]
    H --> I["Select Final Model: CatBoost"]
    I --> J["Save Complete Pipeline using Joblib"]
    J --> K["Predict on New Transactions"]
```

### Workflow Explanation

1. **Data Exploration:** Understand transaction patterns, feature distributions, and the proportion of fraudulent transactions.
2. **Data Preprocessing:** Prepare numerical and categorical features for machine learning.
3. **Feature Selection:** Retain relevant transaction attributes for model training.
4. **Model Training:** Train five different classification algorithms.
5. **Evaluation:** Compare model performance using multiple classification metrics.
6. **Model Selection:** Identify the preferred classifier using the defined PR-AUC-first selection policy.
7. **Model Serialization:** Save the complete preprocessing and classification pipeline using Joblib.
8. **Prediction:** Load the saved pipeline to classify new transaction records.

---

## 🧹 Data Preprocessing

Financial transaction data contains both numerical and categorical information. These feature types require different preprocessing techniques.

The following preprocessing steps are implemented:

| Step | Technique | Purpose |
|---|---|---|
| Numerical preprocessing | StandardScaler | Standardize numerical features |
| Categorical preprocessing | OneHotEncoder | Convert transaction types into numerical representations |
| Encoding configuration | `drop='first'` | Avoid redundant encoded categories |
| Unknown categories | `handle_unknown='ignore'` | Handle previously unseen transaction categories |
| Feature selection | ColumnTransformer | Apply transformations to the appropriate columns |

### Preprocessing Pipeline

The preprocessing is implemented using Scikit-learn's `ColumnTransformer` and integrated with the classifier through a `Pipeline`.

This ensures that the same transformations applied during training are also applied when making predictions on new transactions.

---

## 🤖 Models Implemented

Five machine learning algorithms were trained and compared.

| Algorithm | Approach |
|---|---|
| Logistic Regression | Linear classification baseline |
| Random Forest | Ensemble of decision trees |
| LightGBM | Gradient boosting framework |
| CatBoost | Gradient boosting with ordered boosting techniques |
| XGBoost | Optimized gradient boosting algorithm |

Comparing different algorithms helps understand how various classification approaches perform on highly imbalanced financial transaction data.

---

## 📊 Model Evaluation

Since fraud is a minority class, evaluating a model using accuracy alone can give a misleading impression of its performance.

The following metrics are used:

| Metric | What it tells us |
|---|---|
| Accuracy | Overall proportion of correctly classified transactions |
| Precision | Among transactions predicted as fraud, how many were actually fraudulent |
| Recall | Among actual fraudulent transactions, how many were detected |
| F1-score | Balance between Precision and Recall |
| ROC-AUC | Ability to distinguish between the two classes across classification thresholds |
| PR-AUC | Precision–Recall ranking performance, particularly useful for imbalanced datasets |

### Model Comparison Results

The following table shows the recorded test-set performance of all five classifiers.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **CatBoost** | 0.99966 | 0.91670 | 0.81291 | 0.86169 | **0.99923** | **0.95028** |
| Random Forest | **0.99969** | **0.96372** | 0.78693 | **0.86640** | 0.99544 | 0.94581 |
| XGBoost | 0.99962 | 0.94408 | 0.75365 | 0.83819 | 0.99450 | 0.90533 |
| Logistic Regression | 0.94571 | 0.02190 | **0.94034** | 0.04280 | 0.98958 | 0.54859 |
| LightGBM | 0.99799 | 0.28805 | 0.37946 | 0.32750 | 0.68637 | 0.14057 |

*Values are rounded to five decimal places. Bold values indicate the highest score in each metric.*

### Understanding the Results

A few observations from the comparison:

- Random Forest achieved the highest F1-score and Precision, indicating a strong balance between detecting fraud and limiting false alarms.
- CatBoost achieved the highest PR-AUC and ROC-AUC, demonstrating strong ranking and discrimination performance.
- Logistic Regression achieved high Recall but very low Precision, meaning it detected many fraud cases while also generating a large number of false alerts.
- LightGBM performed comparatively poorly on the reported PR-AUC and F1-score.
- XGBoost showed competitive performance but did not outperform CatBoost or Random Forest on the main selection criteria.

---

## 🏆 Model Selection

Selecting a fraud detection model requires more than looking at its overall accuracy. The model must be capable of identifying rare fraudulent transactions while maintaining acceptable precision.

For this project, **PR-AUC (Average Precision) was prioritized as the primary model-selection criterion**, with F1-score and Precision considered as secondary performance indicators.

PR-AUC is particularly relevant because it evaluates the precision–recall relationship across different classification thresholds, making it informative when fraudulent transactions represent a small proportion of the dataset.

### Why CatBoost?

CatBoost was selected as the final model because it achieved the highest PR-AUC among the five evaluated classifiers.

| Selection Metric | CatBoost Result |
|---|---:|
| PR-AUC | **0.95028** |
| F1-score | 0.86169 |
| Precision | 0.91670 |
| Recall | 0.81291 |
| ROC-AUC | 0.99923 |

Although Random Forest achieved a slightly higher F1-score (0.86640) and Precision (0.96372), CatBoost demonstrated better overall precision–recall ranking performance, achieving a PR-AUC of 0.95028 compared with Random Forest's 0.94581.

Based on the PR-AUC-first selection policy, CatBoost was chosen as the final classifier.

### CatBoost Confusion Matrix

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 1,906,140 | 182 |
| Fraud | 461 | 2,003 |

The model correctly identified 2,003 fraudulent transactions, while 461 fraudulent transactions were missed and 182 legitimate transactions were incorrectly flagged as fraud.

This provides a more practical understanding of the model's behaviour than accuracy alone.

---

## 📈 Evaluation Visualizations

The following visualizations provide a closer look at model performance and classification behaviour.

Add your actual generated plots to a `results/` folder and update the image paths below.

### 1. Model Performance Comparison

Compare Precision, Recall, F1-score, ROC-AUC, and PR-AUC across all five models.

![Model Performance Comparison](results/model_comparison.png)

### 2. Confusion Matrix

Shows the number of correctly and incorrectly classified legitimate and fraudulent transactions for the selected CatBoost model.

![CatBoost Confusion Matrix](results/catboost_confusion_matrix.png)

### 3. ROC Curve

Illustrates the trade-off between the True Positive Rate and False Positive Rate at different classification thresholds.

![ROC Curve](results/roc_curve.png)

### 4. Precision–Recall Curve

Highlights the trade-off between Precision and Recall, which is particularly important for fraud detection.

![Precision Recall Curve](results/precision_recall_curve.png)

---

## 🔎 Feature Importance

Understanding which transaction attributes contribute to model predictions helps interpret the patterns learned by the classifier.

The following feature-importance results were obtained from the Random Forest model.

| Feature | Importance |
|---|---:|
| `oldbalanceOrg` | 0.34603 |
| `newbalanceOrig` | 0.18828 |
| `amount` | 0.18676 |
| `type_TRANSFER` | 0.07092 |
| `type_PAYMENT` | 0.06156 |
| `newbalanceDest` | 0.05638 |
| `type_CASH_OUT` | 0.04597 |
| `oldbalanceDest` | 0.04379 |
| `type_DEBIT` | 0.00030 |

Origin account balances and transaction amount were among the most influential features in the Random Forest model.

These importance values indicate how the model uses features for prediction; they do not establish causal relationships.

---

## 💾 Model Saving and Loading

After model evaluation and selection, the trained CatBoost pipeline is saved using Joblib.

The saved artifact contains:

- Numerical preprocessing using StandardScaler.
- Categorical encoding using OneHotEncoder.
- The trained CatBoost classifier.

### Save the Pipeline

```python
import joblib

catboost_pipeline = trained_pipelines["CatBoost"]

joblib.dump(
    catboost_pipeline,
    "fraud_detection_pipeline.pkl"
)
```

### Load the Pipeline

```python
loaded_pipeline = joblib.load(
    "fraud_detection_pipeline.pkl"
)

print(loaded_pipeline)
```

Saving the complete pipeline ensures that new transaction data undergoes the same preprocessing steps used during model training.

---

## 🔮 Making Predictions

The loaded pipeline can be used to predict whether a new transaction is potentially fraudulent.

### Example

```python
import pandas as pd
import joblib

# Load trained pipeline
model = joblib.load("fraud_detection_pipeline.pkl")

# Example transaction
sample = pd.DataFrame([{
    "amount": 100000,
    "oldbalanceOrg": 100000,
    "newbalanceOrig": 0,
    "oldbalanceDest": 0,
    "newbalanceDest": 100000,
    "type": "TRANSFER"
}])

# Predict transaction class
prediction = model.predict(sample)

# Get fraud score
fraud_score = model.predict_proba(sample)[:, 1]

print(
    "Prediction:",
    "Fraud" if prediction[0] == 1 else "Legitimate"
)

print("Fraud Score:", round(fraud_score[0], 4))
```

*Note: The example transaction is illustrative and does not represent a verified fraudulent transaction. The predicted score is a model output, not necessarily a calibrated probability.*

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Classification Models | Logistic Regression, Random Forest, LightGBM, CatBoost, XGBoost |
| Data Visualization | Matplotlib, Seaborn |
| Model Evaluation | Scikit-learn Metrics |
| Model Serialization | Joblib |
| Development Environment | Jupyter Notebook / Google Colab |

---

## 📁 Project Structure

The following is a suggested documentation structure. Adjust it to match the actual files in your repository.

```text
Outlier/
│
├── core/
│   ├── fraud_core.png
│   └── theme.png
|
├── data/
|     └── AIML Dataset.csv
|
├── notebooks/
│   └── fraud_detection.ipynb
│
├── results/
│   ├── model_comparison.png
│   ├── catboost_confusion_matrix.png
│   ├── roc_curve.png
│   └── precision_recall_curve.png
│
├── app.py
├── fraud_detection_pipeline.pkl
├── fraud_detection.py (main logic of streamlit)
├── requirements.txt
│
└── README.md
```

---

## 🚀 Installation and Setup

The exact setup commands depend on the files included in the repository.

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_PROJECT_DIRECTORY>
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

If your repository contains a `requirements.txt` file:

```bash
pip install -r requirements.txt
```

Otherwise, install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn catboost xgboost lightgbm joblib
```

### 4. Run the notebook

Open the notebook in Jupyter or Google Colab and execute the cells to explore the dataset, train the classifiers, evaluate their performance, and save the selected pipeline.

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will start locally. Open the URL displayed in your terminal, usually:

```bash
http://localhost:8501
```

### 6. Stop the Application

Press Ctrl + C in the terminal to stop the Streamlit server.
---

### Streamlit Web Application

The project includes an interactive web application built using Streamlit, allowing users to interact with the trained fraud detection model through a simple interface.
Users can enter transaction details and get a prediction indicating whether a transaction is potentially fraudulent or legitimate.

## Application Features

1. Transaction Input: Enter transaction details such as transaction type, amount, and account balances.
2. Fraud Prediction: Uses the trained CatBoost pipeline to classify a transaction.
3. Fraud Probability Score: Displays the model's predicted fraud score.
4. Interactive Interface: Provides a simple interface for testing individual transactions without manually executing Python scripts.


```
## 🚧 Future Improvements

Some possible directions for extending this project include:

- **Hyperparameter Optimization:** Explore more systematic parameter tuning to improve model performance.
- **Threshold Optimization:** Select a decision threshold based on operational requirements and the cost of false positives and false negatives.
- **Explainable AI:** Use SHAP or permutation importance to better understand individual fraud predictions.
- **Model Deployment:** Integrate the saved pipeline into a FastAPI application for transaction scoring.
- **Monitoring:** Track model performance and changes in transaction patterns over time.
- **Probability Calibration:** Evaluate whether predicted fraud scores can be interpreted as reliable probabilities.
- **Real-World Validation:** Evaluate the approach on real transaction data before considering operational use.

---

## 📝 Conclusion

This project explores how machine learning can help identify fraudulent financial transactions in a highly imbalanced dataset.

By comparing five classification algorithms and evaluating them using multiple performance metrics, the project highlights why model selection should consider fraud detection effectiveness rather than relying on accuracy alone.

CatBoost was selected as the final model based on its highest PR-AUC of 0.95028, while Random Forest demonstrated a slightly higher F1-score and Precision. This comparison illustrates the trade-offs involved in choosing a classifier for fraud detection.

The saved preprocessing and classification pipeline provides a reusable starting point for scoring new transaction records.

The results are based on a synthetic dataset and should not be interpreted as a guarantee of performance on real financial transactions.

---

## 🎤 Project Pitch

> I built a machine learning-based financial fraud detection system using approximately 6.36 million synthetic transactions from the PaySim dataset. I trained and compared five classification algorithms, focusing on metrics such as Precision, Recall, F1-score, and PR-AUC because fraud detection involves highly imbalanced data. CatBoost was selected as the final model based on its highest PR-AUC of 0.95028. I also integrated preprocessing and classification into a single Scikit-learn pipeline and saved the trained model using Joblib for reusable predictions.

---

<p align="center">
  <b>Built to explore the patterns behind fraudulent transactions.</b>
</p>