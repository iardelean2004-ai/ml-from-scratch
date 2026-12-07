import numpy as np 
from sklearn.ensemble import RandomForestClassifier

np.random.seed(42)
X=np.random.randn(300, 5)
y=((X[:, 0]+ 0.5* X[:, 1] + 0.5 * np.random.randn(300))>0).astype(int)
X_train, y_train= X[:200], y[:200]
X_test, y_test= X[200:], y[200:]
model= RandomForestClassifier( n_estimators=15, max_depth=8, random_state=42)
model.fit(X_train, y_train)
y_pred= model.predict(X_test)
TP= np.sum((y_pred==1)& (y_test==1))
TN= np.sum((y_pred==0)& (y_test==0))
FP=np.sum((y_pred==1)& (y_test==0))
FN= np.sum((y_pred==0)& (y_test==1))
print("TP=", TP, "|TN=", TN, "|FP=", FP, "|FN=", FN )
accuracy= (TP+TN)/(TP+TN+FP+FN)
precision=TP/(TP+FP)
recall=TP/(TP+FN)
specificity=TN/(TN+FP)
f1= 2 * precision * recall/ (precision+recall)
print("Acuratete  :", round(accuracy, 3))
print("Precizie   :", round(precision, 3))
print("Recall     :", round(recall, 3))
print("Specific :", round(specificity, 3))
print("F1         :", round(f1, 3))

def metrici(y_real, y_pred):
    TP= np.sum((y_pred==1)& (y_real==1))
    TN=np.sum((y_pred==0)& (y_real==0))
    FP=np.sum((y_pred==1)& (y_real==0))
    FN=np.sum((y_pred==0)& (y_real==1))
    acc=(TN+TP)/ len(y_real)
    precision=TP/(TP+FP) if (TP+FP)> 0 else 0.0
    recall=TP/ (TP+FN) if (TP+FN) > 0 else 0.0
    return acc, precision, recall
np.random.seed(0)
y_best=(np.random.rand(1000)<0.05).astype(int)
y_worst=np.zeros(1000, dtype=int)

acc, precision, recall=metrici (y_best, y_worst)
print("Pozitivi reali:", y_best.sum(), "din 1000")
print("Model care zice mereu 0 | acuratete =", round(acc, 3), "| precizie =", precision, "| recall =", recall)