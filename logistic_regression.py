import numpy as np 
np.random.seed(42)
X=np.random.randn(200,1)
p= 1/(1+ np.exp(-(0.5 +2 * X[:, 0])))
y=np.random.binomial(1,p)
print(X.shape, y.shape, y.mean())
def sigmoid(z):
    return 1/ (1+ np.exp(-z))

class LogisticRegression:
    def __init__(self, lr=0.1, n_iters=1000):
        self.lr=lr
        self.n_iters=n_iters
        self.w=None
        self.b=0.0
        self.history=[]

    def fit(self, X,y):
        n_samples, n_features= X.shape
        self.w=np.zeros(n_features)
        self.b=0.0
        
        for _ in range(self.n_iters):
            p=sigmoid( X @ self.w+ self.b)
            loss= -np.mean(y* np.log(p) + (1-y) * np.log(1-p))
            self.history.append(loss)
            dw=(1/n_samples)*(X.T @ (p-y))
            db=(1/n_samples)* np.sum(p-y)
            self.w -= self.lr *dw
            self.b -= self.lr *db
    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)
    def predict(self, X):
        return(self.predict_proba(X) >= 0.5).astype(int)
model=LogisticRegression()
model.fit(X,y)
print("w=", model.w, "b=", model.b)
print("Acuratete:", np.mean(model.predict(X)==y))

    
    