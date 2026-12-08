# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    df = pd.read_csv("datasets/student-mat.csv", sep=";")
    return df


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    mean_G3 = df["G3"].mean()
    median_absences = df["absences"].median()
    summary_stats = {"mean_G3": mean_G3 , "median_absences": median_absences}
    return summary_stats




def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data()."compute_correlations() not implemented. Return df.corr(numeric_only=True)."
    """
    df = load_data()
    correlations_df = df.corr(numeric_only=True)

    return correlations_df


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or sim how ilar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
   
    #create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    df['at_risk'] = (df['G3'] <10).astype(int)
    #Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    df = df.drop(columns = ["G1", "G2", "G3"])
    #Encode categorical variables (one-hot or sim how ilar) so NO object dtypes remain
    df = pd.get_dummies(df, dtype = int )
    #Impute missing values
    df = df.fillna(df.median())
    #scale numeric columns to [0,1] range
    df = (df - df.min()) / (df.max() - df.min())
    return df


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.compose import ColumnTransformer
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    #data is already scaled, so the preprocessor passes columns through as is
    preprocessor = ColumnTransformer([("num", "passthrough", list(X_train.columns))])
    model = Pipeline([("preprocessor", preprocessor), ("classifier", GradientBoostingClassifier())])
    model.fit(X_train, y_train)
    return model



# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    def _gini(self, y):
        #how mixed a group is: 0 = all same label, 0.5 = half and half
        if len(y) == 0:
            return 0.0
        share_at_risk = y.mean()
        return 1 - share_at_risk**2 - (1 - share_at_risk)**2

    def _best_split(self, X, y):
        #try every column and every value, keep the split with lowest weighted gini
        best_gini, best_feature, best_threshold = None, None, None
        for feature in range(X.shape[1]):
            for threshold in np.unique(X[:, feature]):
                left_labels = y[X[:, feature] <= threshold]
                right_labels = y[X[:, feature] > threshold]
                if len(left_labels) == 0 or len(right_labels) == 0:
                    continue
                split_gini = (len(left_labels) * self._gini(left_labels)
                              + len(right_labels) * self._gini(right_labels)) / len(y)
                if best_gini is None or split_gini < best_gini:
                    best_gini, best_feature, best_threshold = split_gini, feature, threshold
        return best_feature, best_threshold

    def _build(self, X, y, depth):
        #leaf stores the majority label of the group
        leaf = {"leaf": int(y.mean() >= 0.5)}
        #stop if tree is deep enough or all students in group have same label
        if depth == self.max_depth or len(np.unique(y)) == 1:
            return leaf
        feature, threshold = self._best_split(X, y)
        if feature is None:
            return leaf
        go_left = X[:, feature] <= threshold
        return {
            "feature": feature,
            "threshold": threshold,
            "left": self._build(X[go_left], y[go_left], depth + 1),
            "right": self._build(X[~go_left], y[~go_left], depth + 1),
        }

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.tree = self._build(X, y, 0)
        return self

    def _predict_one(self, row):
        #walk from the top question down to a leaf
        node = self.tree
        while "leaf" not in node:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["leaf"]

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(row) for row in X])


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        random_generator = np.random.default_rng(self.random_state)
        rows_per_tree = self.sample_size or len(X)
        self.trees = []
        for tree_number in range(self.n_estimators):
            #bootstrap: pick rows at random, with repeats allowed
            rows = random_generator.choice(len(X), size=rows_per_tree, replace=True)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X[rows], y[rows])
            self.trees.append(tree)
        return self

    def predict_proba(self, X):
        #share of trees that vote 1, per row (needed for roc-auc)
        votes = np.array([tree.predict(X) for tree in self.trees])
        share_voting_1 = votes.mean(axis=0)
        return np.column_stack([1 - share_voting_1, share_voting_1])

    def predict(self, X):
        #majority vote across trees
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
