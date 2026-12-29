# Heart Disease Prediction Dataset

## 1. Project Overview

The Heart Disease Prediction Dataset contains health-related information about individuals, including demographic details, lifestyle habits, medical history, and clinical measurements.

The dataset is intended for exploratory data analysis, data preprocessing, statistical analysis, and machine learning classification tasks.

The primary objective is to analyze various health-related attributes and understand their relationship with the recorded stroke outcome.

## 2. Dataset Description

| Attribute | Details |
|---|---|
| Dataset Name | Heart Disease Prediction Dataset |
| File Format | CSV |
| Total Records | 4,238 |
| Total Features | 15 |
| Target Variable | Heart_ stroke |
| Machine Learning Type | Binary Classification |

## 3. Features Description

| Feature | Description |
|---|---|
| Gender | Gender of the individual |
| age | Age of the individual |
| education | Educational qualification |
| currentSmoker | Indicates whether the individual currently smokes |
| cigsPerDay | Number of cigarettes smoked per day |
| BPMeds | Blood pressure medication status |
| prevalentStroke | Previous stroke history |
| prevalentHyp | History of hypertension |
| diabetes | Diabetes status |
| totChol | Total cholesterol level |
| sysBP | Systolic blood pressure |
| diaBP | Diastolic blood pressure |
| BMI | Body Mass Index |
| heartRate | Heart rate |
| glucose | Blood glucose level |
| Heart_ stroke | Target variable indicating stroke outcome |

## 4. Target Variable

The `Heart_ stroke` column is the dependent variable used for binary classification.

- 0 – No
- 1 – Yes

The objective is to classify the recorded outcome based on the available input features.

## 5. Data Preprocessing

The following preprocessing techniques are applicable to the dataset:

- Handling missing values.
- Checking and removing duplicate records.
- Converting categorical variables into numerical values.
- Performing data type conversion.
- Separating independent and dependent variables.
- Splitting the dataset into training and testing sets.
- Applying feature scaling.

### Categorical Encoding

| Column | Category | Encoded Value |
|---|---|---|
| Gender | Female | 0 |
| Gender | Male | 1 |
| education | Uneducated | 0 |
| education | Primary | 1 |
| education | Graduate | 2 |
| education | Postgraduate | 3 |
| Heart_ stroke | No | 0 |
| Heart_ stroke | Yes | 1 |

## 6. Machine Learning Applications

The dataset can be used for implementing the following classification algorithms:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

## 7. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## 8. Project Objectives

1. Understand and analyze health-related data.
2. Perform data cleaning and preprocessing.
3. Explore relationships between different health attributes.
4. Identify patterns in the dataset.
5. Develop machine learning classification models.
6. Evaluate model performance using appropriate metrics.

## 9. Repository Structure

```text
Heart-Disease-Prediction/
│
├── heart_disease.csv
├── main.py
└── README.md
```

## 10. Disclaimer

This dataset is intended for educational, analytical, and machine learning purposes only. The predictions obtained from machine learning models should not be considered medical diagnoses or substitutes for professional medical advice.

## 11. Author

**Jagadeesh Kotagiri**

GitHub: https://github.com/JagadeeshKotagiri7
