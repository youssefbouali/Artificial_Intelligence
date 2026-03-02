import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs


# ───────────────────────────────────────────────
#           1. Generate nice separable data
# ───────────────────────────────────────────────
X, y = make_blobs(n_samples=200, n_features=2,
                  centers=2, cluster_std=0.9,
                  random_state=42)

# Most people prefer labels 0 and 1
# (your current custom perceptron expects it)
y = (y == 1).astype(int)          # ← very important!


# ───────────────────────────────────────────────
#           2. Fixed & Clean Perceptron Class
# ───────────────────────────────────────────────
class Perceptron:
    def __init__(self, epochs=50, lr=0.01):
        self.epochs = epochs
        self.lr = lr
        self.weights = None
        self.bias = 0

    def step_function(self, value):          # ← fixed: added self
        return 1 if value >= 0 else 0

    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        self.weights = np.zeros(n_features)
        
        for epoch in range(self.epochs):
            for i in range(n_samples):
                # linear output
                linear = np.dot(X[i], self.weights) + self.bias
                
                # prediction
                y_pred = self.step_function(linear)
                
                # update rule
                error = y[i] - y_pred
                update = self.lr * error
                
                self.weights += update * X[i]
                self.bias += update

    def predict(self, X):
        linear = np.dot(X, self.weights) + self.bias
        return np.array([self.step_function(val) for val in linear])
        # or more efficient version:
        # return (linear >= 0).astype(int)

    def score(self, X, y):                   # better name than accuracy()
        y_pred = self.predict(X)
        return np.mean(y_pred == y) * 100


# ───────────────────────────────────────────────
#                    3. Usage
# ───────────────────────────────────────────────
model = Perceptron(epochs=30, lr=0.01)      # ← epochs > 0 !!

model.fit(X, y)

# Accuracy
accuracy = model.score(X, y)
print(f"Accuracy: {accuracy:.2f} %")


# ───────────────────────────────────────────────
#             4. Nice Visualization
# ───────────────────────────────────────────────
plt.figure(figsize=(9, 7))

# scatter points
plt.scatter(X[y==0, 0], X[y==0, 1], color='red',  label='class 0', alpha=0.7)
plt.scatter(X[y==1, 0], X[y==1, 1], color='blue', label='class 1', alpha=0.7)

# Decision boundary
x_values = np.linspace(X[:,0].min()-1, X[:,0].max()+1, 200)

if model.weights[1] != 0:   # avoid division by zero
    y_values = -(model.weights[0] * x_values + model.bias) / model.weights[1]
    plt.plot(x_values, y_values, 'k-', lw=3, label='Decision boundary')

plt.title("Perceptron — Decision Boundary", fontsize=14)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()