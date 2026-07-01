# 1. Import Libraries

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,ConfusionMatrixDisplay
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 2. Loading DataSet

iris = datasets.load_iris()

# 3. Divide X(data) - independent data and y(target data)-dependant data

X = iris.data
y = iris.target

# Optional for understanding

df = pd.DataFrame(X, columns=iris.feature_names)
df['spacies'] = y
print("First 5 rows of dataset: ")
print(df.head())

# 4. Divide X and y into train and test split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,random_state=42)

# 5. Model Training

model = GaussianNB()
model.fit(X_train,y_train)

# 6. Making Predictions

y_pred = model.predict(X_test)

# 7. Model Evaluation/Accuracy

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

print(f"Accuracy Score : {accuracy_score(y_test, y_pred) : .4f}")
print("\nClassification Report : \n", classification_report(y_test, y_pred))
print("\n Confusion matrix: \n", confusion_matrix(y_test,y_pred))

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=iris.target_names)

disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.show()