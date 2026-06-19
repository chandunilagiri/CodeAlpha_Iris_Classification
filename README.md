# Iris Flower Classification

## Project Overview

The Iris Flower Classification project is a Machine Learning classification task that predicts the species of an Iris flower based on its physical measurements.

The model classifies flowers into three species:

* Iris-setosa
* Iris-versicolor
* Iris-virginica

The dataset contains measurements of sepal length, sepal width, petal length, and petal width. A Random Forest Classifier is used to train the model and make predictions.

---

## Dataset Information

The Iris dataset consists of 150 samples and 4 input features:

### Features

* SepalLengthCm
* SepalWidthCm
* PetalLengthCm
* PetalWidthCm

### Target Variable

* Species

### Classes

* Iris-setosa
* Iris-versicolor
* Iris-virginica

---

## Technologies Used

* Python 3.10
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

---

## Machine Learning Algorithm

### Random Forest Classifier

Random Forest is an ensemble machine learning algorithm that combines multiple decision trees to improve classification accuracy and reduce overfitting.

Advantages:

* High accuracy
* Handles classification problems effectively
* Robust against overfitting
* Easy to implement

---

## Project Workflow

### 1. Data Loading

The Iris dataset is loaded using Pandas.

### 2. Data Exploration

* Display first few records
* Check dataset information
* Generate statistical summary

### 3. Data Preprocessing

* Remove unnecessary columns (Id)
* Encode species labels using LabelEncoder

### 4. Data Visualization

* Pair Plot Visualization
* Confusion Matrix Visualization

### 5. Model Training

* Split dataset into training and testing sets
* Train Random Forest Classifier

### 6. Model Evaluation

Evaluate performance using:

* Accuracy Score
* Classification Report
* Confusion Matrix

---

## Results

### Accuracy

**100%**

### Classification Report

| Metric    | Score |
| --------- | ----- |
| Precision | 1.00  |
| Recall    | 1.00  |
| F1-Score  | 1.00  |

---

## Pair Plot

![Pair Plot](pairplot.png)

The pair plot shows the relationship between all features and demonstrates how different Iris species are distributed.

---

## Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

The confusion matrix shows that all test samples were correctly classified by the model.

---

## Project Structure

```text
CodeAlpha_IrisFlowerClassification/
│
├── Iris.csv
├── iris_classification.py
├── README.md
├── requirements.txt
├── pairplot.png
└── confusion_matrix.png
```

---

## Installation

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## Run the Project

```bash
python iris_classification.py
```

---

## Output

* Dataset Information
* Statistical Summary
* Pair Plot Visualization
* Confusion Matrix Visualization
* Classification Report
* Accuracy Score

---

## Conclusion

This project successfully classifies Iris flowers using a Random Forest Classifier. The model achieved 100% accuracy on the test dataset, demonstrating excellent classification performance.

---

## Author

Purna Chandra Rao Nilagiri
