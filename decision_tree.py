"""
Workshop Task - Option 3: Decision Tree Classification
Problem: Build a Decision Tree model to classify data and predict outcomes.
Dataset: Iris flower dataset (built into scikit-learn, no download needed)
"""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# 1. Load dataset
iris = load_iris()
X = iris.data          # features: sepal length, sepal width, petal length, petal width
y = iris.target        # labels: 0=setosa, 1=versicolor, 2=virginica

df = pd.DataFrame(X, columns=iris.feature_names)
df['species'] = [iris.target_names[i] for i in y]
print("Sample of dataset:")
print(df.head())
print("\nDataset shape:", df.shape)

# 2. Split into train and test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Build and train the Decision Tree model
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

# 4. Make predictions on test data
y_pred = model.predict(X_test)

# 5. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 6. Visualize the Decision Tree
plt.figure(figsize=(14, 8))
plot_tree(
    model,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,
    rounded=True
)
plt.title("Decision Tree - Iris Classification")
plt.savefig("decision_tree_plot.png", dpi=150, bbox_inches='tight')
print("\nDecision tree diagram saved as 'decision_tree_plot.png'")
plt.show()

# 7. Predict on a new sample (example)
sample = [[5.1, 3.5, 1.4, 0.2]]  # example flower measurements
prediction = model.predict(sample)
print(f"\nPrediction for sample {sample}: {iris.target_names[prediction[0]]}")