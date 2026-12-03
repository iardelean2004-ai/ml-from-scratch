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
        self.history=[]
    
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
            self.history.append(np.mean(error ** 2))
            
    def predict (self, X):
        return X @  self.w + self.b
    
model= LinearRegression()
model.fit(X,y)
print("w=", model.w, "b= ", model.b)

Xb= np.c_[np.ones(len(X)), X]
theta=np.linalg.inv(Xb.T @ Xb) @ Xb.T @ y
print("OLS: b= ", theta[0], "w=", theta[1])


import matplotlib.pyplot as plt 
fig, ax= plt.subplots(1,2, figsize=(10,4))

ax[0].scatter(X[:, 0], y , alpha=0.6)
xs=np.linspace(0,2,100).reshape(-1,1)
ax[0].plot (xs, model.predict(xs), color="red")
ax[0].set_title("Date si dreapta invatata")

ax[1].plot(model.history)
ax[1].set_title("MSE pe iteratii")

plt.show()

print("MSE final:", model.history[-1])

for lr in [0.01, 0.1, 0.5, 1.1]:
    m = LinearRegression(lr=lr)
    m.fit(X, y)
    print("lr =", lr, "| w =", m.w, "| b =", m.b, "| MSE final =", m.history[-1])


