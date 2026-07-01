# Iris Classification using Gaussian Naive Bayes

A supervised multi-class classification model built on the classic Iris dataset using the Gaussian Naive Bayes algorithm.

## Algorithm

**Gaussian Naive Bayes** is a probabilistic supervised learning algorithm based on Bayes' Theorem. It assumes that the features follow a **Gaussian (normal) distribution** and that all features are independent of each other (naive assumption). It is well-suited for multi-class classification tasks.

## Dataset

- **Source:** `sklearn.datasets.load_iris()`
- **Samples:** 150
- **Features:** 4 (sepal length, sepal width, petal length, petal width)
- **Classes:** 3 (Setosa, Versicolor, Virginica)

## Project Structure

```
Naive_Bayes_SL/
└── main.py
```

## Steps Implemented

1. Import required libraries
2. Load the Iris dataset
3. Split features (X) and target labels (y)
4. Split data into training (80%) and testing (20%) sets
5. Train the Gaussian Naive Bayes model
6. Make predictions on test data
7. Evaluate using accuracy score, classification report, and confusion matrix

## Requirements

```
scikit-learn
pandas
seaborn
matplotlib
```

Install dependencies:

```bash
pip install scikit-learn pandas seaborn matplotlib
```

## Run

```bash
python main.py
```

## Output

- First 5 rows of the dataset
- Accuracy Score
- Classification Report (Precision, Recall, F1-Score per class)
- Confusion Matrix (visual plot)

## Results

The Gaussian Naive Bayes model achieves approximately **97% accuracy** on the Iris test set, demonstrating strong performance on this linearly separable multi-class problem.
