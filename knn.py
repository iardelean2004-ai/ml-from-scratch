import numpy as np 
np.random.seed(42)
X=np.random.randn(300,2)
y=((X[:, 0] + 0.5 * X[:, 1]+ 0.5 * np.random.randn(300))> 0).astype(int)
X_train, y_train=X[:200], y[:200]
X_test,y_test=X[200:], y[200:]
class KNN:
    def __init__ (self, k=5):
        self.k=k
    def fit(self, X, y):
        self.X=X
        self.y=y
    def predict(self, X):
        preds=[]
        for x in X:
            dist=np.sqrt(np.sum((self.X - x)**2, axis=1))
            idx= np.argsort(dist)[:self.k]
            preds.append(int(np.mean(self.y[idx])>= 0.5))
        return np.array(preds)
for k in [1, 3, 5, 15, 51, 199]:
    knn= KNN(k=k)
    knn.fit(X_train, y_train)
    acc_train=np.mean(knn.predict(X_train)== y_train)
    acc_test=np.mean(knn.predict(X_test)== y_test)
    print("k=", k, "|train=", acc_train, "|test=", acc_test)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
print ("--- scikit-learn---")
for k in [1,3, 5, 15, 51, 199]:
    sk= KNeighborsClassifier(n_neighbors=k)
    sk.fit(X_train, y_train)
    print("k=k", k, "|train=", np.mean(sk.predict(X_train)== y_train), "|test=", np.mean(sk.predict(X_test)== y_test))
print ("--- cross-validation (5 fold)---")
for k in [1,3, 5, 9, 15, 25, 51, 101]:
    scores= cross_val_score(KNeighborsClassifier(n_neighbors=k), X, y, cv=5)
    print("k=", k, "|medie=", round(scores.mean(), 3), "|std=", round(scores.std(), 3))