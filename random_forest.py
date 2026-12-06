import numpy as np 

def gini(y):
    if len(y)==0:
        return 0.0
    p1= np.mean(y)
    return 1- p1**2- (1-p1)**2

def best_split(X,y):
    n_samples, n_feature=X.shape
    parent_impurity=gini(y)
    best_gain=0.0
    best_feature=None
    best_threshold=None
    
    for feature in range(n_feature):
        best_thresholds=np.unique(X[:, feature])
        for t in best_thresholds:
            left =y[X[:, feature]<= t]
            right=y[X[:, feature]> t]
            if len(left)==0 or len(right)==0:
                continue
            child=(len(left)/ n_samples)* gini(left) + (len(right)/ n_samples)* gini(right)
            gain=parent_impurity-child
            if gain> best_gain:
                best_gain=gain
                best_feature=feature
                best_threshold=t
    return best_feature, best_threshold, best_gain
class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature=feature
        self.threshold= threshold
        self.left=left
        self.right=right
        self.value=value
class DecisionTree:
    def __init__ (self, max_depth=3, min_samples=2):
        self.max_depth=max_depth
        self.min_samples=min_samples
        self.root=None
        
    def fit(self, X, y):
        self.root=self._build(X, y, depth=0)
        
    def _build(self, X, y, depth):
        if depth >= self.max_depth or len(y)< self.min_samples or gini(y)==0:
            return Node(value=int(np.mean(y)>= 0.5))
        
        feature,threshold, gain=best_split(X, y)
        if feature is None:
            return Node(value=int(np.mean(y)>=0.5))
        mask= X[:, feature]<=threshold
        left=self._build(X[mask], y[mask], depth +1)
        right=self._build(X[~mask], y[~mask], depth +1)
        return Node(feature, threshold, left, right)
    def _predict_one(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature]<= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)
    def predict(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])
class RandomForest:
    def __init__ (self, n_trees=15, max_depth=8):
        self.n_trees=n_trees
        self.max_depth=max_depth
        self.trees=[]
    def fit (self, X, y):
        n_samples= len(y)
        self.trees=[]
        for _ in range(self.n_trees):
            idx=np.random.choice(n_samples, n_samples, replace=True)
            tree= DecisionTree(max_depth=self.max_depth)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
    def predict(self, X):
        all_preds=np.array([t.predict(X) for t in self.trees])
        return(all_preds.mean(axis=0) >= 0.5).astype(int)
np.random.seed(42)
X=np.random.randn(300,5)
y=((X[:, 0]+ 0.5 * X[:, 1]+ 0.5 * np.random.randn(300))>0).astype(int)
X_train, y_train=X[:200], y[:200]
X_test, y_test=X[200:], y[200:]
tree=DecisionTree(max_depth=8)
tree.fit(X_train, y_train)
print("Un arbore | train=", np.mean(tree.predict(X_train)==y_train),"|test=", np.mean(tree.predict(X_test)==y_test))
forest=RandomForest(n_trees=15, max_depth=8)
forest.fit(X_train, y_train)
print("Padure. | train=", np.mean(forest.predict(X_train)==y_train), "|test=", np.mean(forest.predict(X_test)==y_test))

def best_split (X, y, max_features=None):
    n_samples, n_feature= X.shape
    parent_impurity=gini(y)
    best_gain=0.0
    best_feature=None
    best_threshold=None
    
    if max_features is None:
        features= range(n_feature)
    else:
        features=np.random.choice(n_feature, max_features, replace=False)
    for feature in features:
        threshold=np.unique(X[:, feature])
        for t in threshold:
            left= y[X[:, feature]<= t]
            right=y[X[:, feature]> t]
            if len(left)==0 or len(right)==0:
                continue
            child=(len(left) / n_samples)* gini(left)+ (len(right)/ n_samples)*gini(right)
            gain= parent_impurity - child
            if gain > best_gain:
                best_gain=gain
                best_feature=feature
                best_threshold=t
    return best_feature, best_threshold, best_gain

class DecisionTreeRF(DecisionTree):
    def __init__(self, max_depth=3, min_samples=2, max_features=None):
        super().__init__(max_depth, min_samples)
        self.max_features = max_features

    def _build(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples or gini(y) == 0:
            return Node(value=int(np.mean(y) >= 0.5))

        feature, threshold, gain = best_split(X, y, self.max_features)
        if feature is None:
            return Node(value=int(np.mean(y) >= 0.5))

        mask = X[:, feature] <= threshold
        left = self._build(X[mask], y[mask], depth + 1)
        right = self._build(X[~mask], y[~mask], depth + 1)
        return Node(feature, threshold, left, right)


class RandomForestRF(RandomForest):
    def __init__(self, n_trees=15, max_depth=8, max_features=None):
        super().__init__(n_trees, max_depth)
        self.max_features = max_features

    def fit(self, X, y):
        n_samples = len(y)
        self.trees = []
        for _ in range(self.n_trees):
            idx = np.random.choice(n_samples, n_samples, replace=True)
            tree = DecisionTreeRF(max_depth=self.max_depth, max_features=self.max_features)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)


forest2 = RandomForestRF(n_trees=15, max_depth=8, max_features=2)
forest2.fit(X_train, y_train)
print("Padure RF  | train =", np.mean(forest2.predict(X_train) == y_train), "| test =", np.mean(forest2.predict(X_test) == y_test))

