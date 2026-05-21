from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve, auc, confusion_matrix, accuracy_score, precision_recall_fscore_support

import backend.ml_engine as ml

app = FastAPI(title="Aegis Credit Scoring Engine API", version="2.0")

# Enable CORS for file-based frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request Models
class GenerateRequest(BaseModel):
    num_samples: int = 1000
    default_rate: float = 0.20

class TrainRequest(BaseModel):
    algorithm: str
    lr_rate: Optional[float] = 0.1       # Gradient descent params for logging only
    epochs: Optional[int] = 100
    lambda_val: Optional[float] = 0.01   # Regularization parameter
    max_depth: Optional[int] = 5
    min_samples_split: Optional[int] = 10

class PredictRequest(BaseModel):
    income: float
    debt: float
    cc_util: float
    delinquencies: int
    credit_history_length: float
    hard_inquiries: int
    age: float

# App State Manager
class SessionState:
    def __init__(self):
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        self.model = None
        self.algorithm = None
        
        # Populate defaults
        self.regenerate_data(1000, 0.20)

    def regenerate_data(self, size: int, rate: float):
        X, y = ml.generate_credit_data(size, rate)
        # Stratify split to preserve default rate proportions
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        self.scaler = StandardScaler()
        self.scaler.fit(self.X_train)
        self.model = None
        self.algorithm = None

state = SessionState()

@app.post("/api/generate")
async def generate_data(req: GenerateRequest):
    try:
        state.regenerate_data(req.num_samples, req.default_rate)
        good_count = int(np.sum(state.y_train) + np.sum(state.y_test))
        bad_count = int(len(state.y_train) + len(state.y_test) - good_count)
        
        return {
            "status": "success",
            "samples": req.num_samples,
            "good_count": good_count,
            "bad_count": bad_count
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/train")
async def train_model(req: TrainRequest):
    if state.X_train is None:
        raise HTTPException(status_code=400, detail="Data has not been generated yet.")

    try:
        state.algorithm = req.algorithm

        if req.algorithm == "logistic-regression":
            # standard inverse regularization parameter C = 1 / lambda
            C_val = 1.0 / req.lambda_val if req.lambda_val > 0 else 10000.0
            
            # Train model using standardized train set
            X_train_scaled = state.scaler.transform(state.X_train)
            model = LogisticRegression(C=C_val, penalty='l2', solver='liblinear', random_state=42)
            model.fit(X_train_scaled, state.y_train)
            state.model = model

            # Test predictions
            X_test_scaled = state.scaler.transform(state.X_test)
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1]

        elif req.algorithm == "decision-tree":
            # Train tree using unscaled data for transparent rule bounds
            model = DecisionTreeClassifier(
                max_depth=req.max_depth,
                min_samples_split=req.min_samples_split,
                random_state=42
            )
            model.fit(state.X_train, state.y_train)
            state.model = model

            # Test predictions
            y_pred = model.predict(state.X_test)
            y_prob = model.predict_proba(state.X_test)[:, 1]
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported algorithm: {req.algorithm}")

        # Metrics calculation
        acc = float(accuracy_score(state.y_test, y_pred))
        prec, rec, f1, _ = precision_recall_fscore_support(state.y_test, y_pred, average='binary', zero_division=0)
        
        tn, fp, fn, tp = confusion_matrix(state.y_test, y_pred).ravel()
        
        fpr, tpr, thresholds = roc_curve(state.y_test, y_prob)
        auc_score = float(auc(fpr, tpr))

        # Thin down ROC points to max 50 coordinates for lightweight client chart rendering
        roc_pts = []
        step = max(1, len(fpr) // 50)
        for idx in range(0, len(fpr), step):
            roc_pts.append({"fpr": float(fpr[idx]), "tpr": float(tpr[idx])})
        # Add boundary ending coordinate
        if len(fpr) > 0 and roc_pts[-1]["fpr"] != 1.0:
            roc_pts.append({"fpr": 1.0, "tpr": 1.0})

        return {
            "status": "success",
            "metrics": {
                "accuracy": acc,
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "auc": auc_score
            },
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp)
            },
            "roc": roc_pts
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/predict")
async def predict_risk(req: PredictRequest):
    if state.model is None:
        raise HTTPException(status_code=400, detail="Model is not trained yet. Train the model first.")

    try:
        raw_x = [
            req.income,
            req.debt,
            req.cc_util,
            req.delinquencies,
            req.credit_history_length,
            req.hard_inquiries,
            req.age
        ]
        
        contributions = []
        rules = []

        if state.algorithm == "logistic-regression":
            # Scale inputs
            scaled_x = state.scaler.transform([raw_x])[0]
            prob_good = float(state.model.predict_proba([scaled_x])[0][1])
            
            # Explainability contributions
            coef = state.model.coef_[0]
            impacts = coef * scaled_x
            for name, impact in zip(ml.FEATURE_NAMES, impacts):
                contributions.append({"name": name, "impact": float(impact)})
                
        else: # decision-tree
            prob_good = float(state.model.predict_proba([raw_x])[0][1])
            
            # Extract tree path splits
            rules_path, _ = ml.get_decision_path_rules(state.model, raw_x, ml.FEATURE_NAMES)
            rules = rules_path

        # Map probability to score (300 to 850)
        score = int(np.round(300 + 550 * prob_good))

        return {
            "status": "success",
            "prob_good": prob_good,
            "score": score,
            "contributions": contributions,
            "rules": rules
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Serve static frontend files directly from the FastAPI server
FRONTEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@app.get("/")
async def read_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

@app.get("/style.css")
async def read_css():
    return FileResponse(os.path.join(FRONTEND_DIR, "style.css"), media_type="text/css")

@app.get("/app.js")
async def read_js():
    return FileResponse(os.path.join(FRONTEND_DIR, "app.js"), media_type="application/javascript")
