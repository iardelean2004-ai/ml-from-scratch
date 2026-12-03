import numpy as np 
np.random.seed(42)
X= 2* np.random.rand(100, 1)
y= 4+3 * X[:, 0] + np.random.randn(100) * 0.5
print (X.shape, y.shape)
class LinearRegression:
    def __init__(self, lr=0.1, n_iters=1000):
        self.lr=lr
        self.n_iters = n_iters
        self.w= None
        self.b= 0.0
    def fit(self, X, y):
        n_samples, n_features= X.shape
        self.w=np.zeros(n_features)
        self.b=0.0
        
        for _ in range(self.n_iters):
            y_pred = X @ self.w + self.b
            error= y_pred - y
            dw= (2/ n_samples) * (X.T @ error)
            db= (2/n_samples) * np.sum(error)
            self.w -= self.lr *dw
            self.b -= self.lr *db
    def predict (self, X):
        return X @  self.w + self.b
    
model= LinearRegression()
model.fit(X,y)
print("w=", model.w, "b= ", model.b)

Xb= np.c_[np.ones(len(X)), X]
theta=np.linalg.inv(Xb.T @ Xb) @ Xb.T @ y
print("OLS: b= ", theta[0], "w=", theta[1])

