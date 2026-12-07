"""Leakage-safe baseline pipeline for approved tabular data."""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

TARGET = "outcome"
EXCLUDED = {TARGET, "patient_id", "admission_id", "discharge_time", "outcome_time"}

def load_approved(path: str):
    df = pd.read_csv(path)
    if TARGET not in df: raise ValueError(f"Required target column missing: {TARGET}")
    return df

def split_data(df):
    y = df[TARGET].astype(int); groups = df.get("patient_id")
    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
        train, test = next(splitter.split(df, y, groups))
        return df.iloc[train], df.iloc[test]
    return train_test_split(df, test_size=.2, stratify=y, random_state=42)

def make_pipeline(model):
    def numeric(df): return [c for c in df.columns if c not in EXCLUDED and pd.api.types.is_numeric_dtype(df[c])]
    def categorical(df): return [c for c in df.columns if c not in EXCLUDED and not pd.api.types.is_numeric_dtype(df[c])]
    # The selectors are resolved inside fit, after the split: no imputation/statistics leak from test data.
    class Selector:
        def __init__(self, fn): self.fn=fn
        def __call__(self, X): return self.fn(X)
    pre = ColumnTransformer([("num", Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]), Selector(numeric)), ("cat", Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]), Selector(categorical))], remainder="drop")
    return Pipeline([("preprocess",pre),("model",model)])

def evaluate(path: str):
    df=load_approved(path); train,test=split_data(df); Xtr=train.drop(columns=[TARGET]); Xte=test.drop(columns=[TARGET]); ytr=train[TARGET]; yte=test[TARGET]
    results=[]
    for name, model in [("logistic_regression",LogisticRegression(max_iter=1000,class_weight="balanced")),("hist_gradient_boosting",HistGradientBoostingClassifier(max_iter=150,random_state=42))]:
        pipe=make_pipeline(model); pipe.fit(Xtr,ytr); proba=pipe.predict_proba(Xte)[:,1] if hasattr(pipe,"predict_proba") else pipe.decision_function(Xte)
        results.append({"model":name,"roc_auc":roc_auc_score(yte,proba),"average_precision":average_precision_score(yte,proba),"brier":brier_score_loss(yte,proba)})
    return results
