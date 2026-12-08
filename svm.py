import numpy as np 
np.random.seed(42)
X= np.random.randn(300,2)
y01= ((X[:, 0]+ 0.5 * X[:, 1] + 0.5 * np.random.randn(300))> 0).astype(int)
y= 2 * y01 -1
X_train, y_train= X[:200], y[:200]
X_test, y_test= X[200:], y[200:]
class LinearSVM:
    def __init__ (self, lr=0.1, C=1.0, n_iters=1000):
        self.lr=lr
        self.C=C
        self.n_iters=n_iters
        self.w=None
        self.b=0.0
        self.history=[]
    def fit(self, X, y):
        n_samples, n_features= X.shape
        self.w=np.zeros(n_features)
        self.b=0.0
        for _ in range(self.n_iters):
            margins= y*( X @ self.w + self.b)
            wrong= margins<1
            loss= 0.5 * self.w @ self.w + self.C * np.mean(np.maximum(0,1 - margins))
            self.history.append(loss)
            dw= self.w - self.C * (X[wrong].T @ y[wrong])/ n_samples
            db= -self.C * np.sum (y[wrong])/ n_samples
            self.w -= self.lr * dw
            self.b-= self.lr * db
    def predict(self, X):
        return np.where(X @ self.w + self.b >= 0,1,-1)
for C in [0.01, 0.1, 1, 10]:
    svm=LinearSVM(C=C)
    svm.fit(X_train, y_train)
    acc_train=np.mean(svm.predict(X_train)== y_train)
    acc_test= np.mean(svm.predict(X_test)== y_test)
    n_sv=np.sum (y_train * (X_train @ svm.w + svm.b)< 1)
    print("C=", C, "|train=", acc_train, "|test=", acc_test, "|w=", svm.w, "|puncte pe/in marja=", n_sv)
from sklearn.svm import SVC
print("--- scikit-learn ---")
for C in [0.01, 0.1, 1, 10]:
    sk=SVC(kernel="linear", C=C/ len(X_train))
    sk.fit(X_train,y_train)
    acc_train= np.mean(sk.predict(X_train)== y_train)
    acc_test=np.mean(sk.predict(X_test)== y_test)
    print("C=", C, "|train=", acc_train, "|test=", acc_test, "|w=", sk.coef_[0], "|vectori suport=", len(sk.support_))
        