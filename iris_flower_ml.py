# -------------------------------
# Simple ML Project: Iris Flower Prediction
# -------------------------------

# Import libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load Iris dataset
iris = load_iris()
X = iris.data      # Features
y = iris.target    # Labels

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create Decision Tree model
model = DecisionTreeClassifier()

# Train the model
model.fit(X_train, y_train)

# Make predictions on test data
y_pred = model.predict(X_test)

# Evaluate model accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

# -------------------------------
# Interactive Prediction
# -------------------------------
print("\nEnter your own flower measurements to predict its species:")
sepal_length = float(input("Sepal length (cm): "))
sepal_width  = float(input("Sepal width (cm): "))
petal_length = float(input("Petal length (cm): "))
petal_width  = float(input("Petal width (cm): "))

sample = [[sepal_length, sepal_width, petal_length, petal_width]]
prediction = model.predict(sample)
print("Predicted Flower Species:", iris.target_names[prediction][0])

# -------------------------------
# Visualize Decision Tree
# -------------------------------
plt.figure(figsize=(12,8))
plot_tree(
    model, 
    feature_names=iris.feature_names, 
    class_names=iris.target_names, 
    filled=True, 
    rounded=True
)
plt.title("Decision Tree for Iris Flower Classification")
plt.show()
