import numpy as np 
np.random.seed(42)
X=np.random.randn(300,2)
y=((X[:, 0]+0.5 * X[:, 1]+ 0.5 * np.random.randn(300))> 0).astype(int)
X_train, y_train= X[:200], y[:200]
X_test, y_test=X[200:], y[200:]
class GaussianNB:
    def fit(self, X, y):
        self.classes=np.unique(y)
        self.prior={}
        self.mean={}
        self.var={}
        for c in self.classes:
            Xc=X[y==c]
            self.prior[c]=len(Xc)/ len(X)
            self.mean[c]=Xc.mean(axis=0)
            self.var[c]=Xc.var(axis=0)+ 1e-9
    def _log_posterior(self, x, c):
        log_lik= -0.5 * np.sum(np.log(2* np.pi * self.var[c]) + (x - self.mean[c])**2/ self.var[c])
        return np.log(self.prior[c])+ log_lik
    def predict(self, X):
        preds=[]
        for x in X:
            scores=[self._log_posterior(x, c) for c in self.classes]
            preds.append(self.classes[np.argmax(scores)])
        return np.array(preds)
nb=GaussianNB()
nb.fit(X_train, y_train)
print("Prior:", nb.prior)
print("Medii:", nb.mean)
print("Variante:", nb.var)
print("train=", np.mean(nb.predict(X_train)==y_train), "|test=", np.mean(nb.predict(X_test)==y_test))
from sklearn.naive_bayes import GaussianNB as SkNB

sk = SkNB()
sk.fit(X_train, y_train)
print("sklearn | train =", np.mean(sk.predict(X_train) == y_train), "| test =", np.mean(sk.predict(X_test) == y_test))
print("sklearn medii:", sk.theta_)
print("sklearn varianțe:", sk.var_)