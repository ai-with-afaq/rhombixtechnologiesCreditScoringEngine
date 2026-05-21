import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc, precision_recall_fscore_support, accuracy_score, confusion_matrix

FEATURE_NAMES = [
    "Monthly Income",
    "Monthly Debt",
    "Credit Card Utilization",
    "Delinquencies",
    "Credit History Length",
    "Hard Inquiries",
    "Age"
]

def generate_credit_data(num_samples=1000, default_rate=0.2):
    """
    Generates synthetic applicant profiles matching the correlations used in the JS version.
    Target label: 1 = Good Credit (non-default), 0 = Bad Credit (default).
    """
    # Set seed for reproducible generation
    np.random.seed(42)
    
    age = np.clip(np.round(np.random.normal(40, 12, num_samples)), 18, 75).astype(int)
    income = np.clip(np.round(np.exp(np.random.normal(8.3, 0.5, num_samples))), 1200, 20000).astype(int)
    
    # CC Utilization
    cc_util = np.random.normal(35, 25, num_samples)
    spike_mask = np.random.rand(num_samples) < 0.1
    cc_util[spike_mask] = cc_util[spike_mask] + np.random.normal(30, 10, np.sum(spike_mask))
    cc_util = np.clip(cc_util, 0, 120)
    
    # DTI Ratio
    base_dti = np.clip(0.25 + (cc_util / 100) * 0.2 + np.random.normal(0, 0.12, num_samples), 0.05, 0.95)
    debt = np.round(income * base_dti).astype(int)
    dti = debt / income
    
    # Delinquencies (0 to 6)
    delinq_rand = np.random.rand(num_samples)
    delinquencies = np.zeros(num_samples, dtype=int)
    delinquencies[delinq_rand >= 0.6] = 1
    delinquencies[delinq_rand >= 0.85] = 2
    delinquencies[delinq_rand >= 0.95] = np.clip(np.round(np.random.normal(3, 1, np.sum(delinq_rand >= 0.95))), 0, 6).astype(int)
    
    # Credit History Length (correlated with age)
    max_hist = np.maximum(1, age - 18)
    credit_history_length = np.clip(np.round(np.random.normal(max_hist * 0.5, 5, num_samples)), 1, 35).astype(int)
    
    # Hard Inquiries
    inq_rand = np.random.rand(num_samples)
    hard_inquiries = np.zeros(num_samples, dtype=int)
    hard_inquiries[inq_rand >= 0.5] = np.clip(np.round(np.random.normal(1.5, 0.8, np.sum(inq_rand >= 0.5))), 0, 10).astype(int)
    hard_inquiries[inq_rand >= 0.8] = np.clip(np.round(np.random.normal(4, 2, np.sum(inq_rand >= 0.8))), 0, 10).astype(int)
    
    # Intercept logit score adjustments
    z_income = (income - 5500) / 3000
    z_dti = (dti - 0.35) / 0.15
    z_cc_util = (cc_util - 40) / 25
    z_history = (credit_history_length - 12) / 7
    z_age = (age - 40) / 12
    
    logit = 1.0 \
        + 0.8 * z_income \
        - 1.4 * z_dti \
        - 1.8 * z_cc_util \
        - 2.2 * delinquencies \
        + 0.6 * z_history \
        - 0.5 * hard_inquiries \
        + 0.2 * z_age
        
    # Scale shifting based on defaultRate target
    logit += (0.25 - default_rate) * 3.0
    
    prob_good = 1.0 / (1.0 + np.exp(-logit))
    label = (np.random.rand(num_samples) < prob_good).astype(int)
    
    features = np.column_stack((income, debt, cc_util, delinquencies, credit_history_length, hard_inquiries, age))
    
    return features, label

def get_decision_path_rules(model, x, feature_names):
    """
    Traverses the sklearn Decision Tree structure for a single row
    to output the exact split rule text sequence.
    """
    tree_ = model.tree_
    node = 0
    path = []
    
    while tree_.children_left[node] != -1:  # Node has children, continue split
        feature_idx = tree_.feature[node]
        threshold = tree_.threshold[node]
        val = x[feature_idx]
        feature_name = feature_names[feature_idx]
        
        if val <= threshold:
            path.append(f"{feature_name} ({val}) <= {threshold:.2f}")
            node = tree_.children_left[node]
        else:
            path.append(f"{feature_name} ({val}) > {threshold:.2f}")
            node = tree_.children_right[node]
            
    # Node values represent the class sample sizes (shape: [1, 2])
    value = tree_.value[node][0]
    total = np.sum(value)
    prob_good = value[1] / total if total > 0 else 0.0
    
    return path, float(prob_good)
