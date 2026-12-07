import numpy as np
from sklearn.tree import DecisionTreeRegressor

np.random.seed(42)
X = np.random.uniform(-3, 3, (300, 1))
y = np.sin(X[:, 0]) + 0.3 * np.random.randn(300)
X_train, y_train = X[:200], y[:200]
X_test, y_test = X[200:], y[200:]


class GradientBoosting:
    def __init__(self, n_trees=100, lr=0.1, max_depth=2):
        self.n_trees = n_trees
        self.lr = lr
        self.max_depth = max_depth
        self.init = None
        self.trees = []

    def fit(self, X, y):
        self.init = np.mean(y)
        pred = np.full(len(y), self.init)
        self.trees = []
        for _ in range(self.n_trees):
            residual = y - pred
            tree = DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(X, residual)
            pred = pred + self.lr * tree.predict(X)
            self.trees.append(tree)

    def predict(self, X):
        pred = np.full(len(X), self.init)
        for tree in self.trees:
            pred = pred + self.lr * tree.predict(X)
        return pred


def mse(y_real, y_pred):
    return np.mean((y_real - y_pred) ** 2)


print("Varianta zgomotului (limita):", 0.3 ** 2)
for n in [1, 10, 50, 200]:
    gb = GradientBoosting(n_trees=n, lr=0.1, max_depth=2)
    gb.fit(X_train, y_train)
    print("n_trees =", n, "| train =", round(mse(y_train, gb.predict(X_train)), 3),
        "| test =", round(mse(y_test, gb.predict(X_test)), 3))