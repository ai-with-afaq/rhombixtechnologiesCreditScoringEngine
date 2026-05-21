# Aegis Credit Scoring Engine

A premium modern, dark-themed, interactive **Credit Scoring Engine & Risk Analytics Dashboard**. This application uses a Python FastAPI backend served alongside Scikit-Learn machine learning classifiers to predict applicant creditworthiness and offer explainable risk profiles.

![Dashboard Demo Mockup](https://raw.githubusercontent.com/ai-with-afaq/rhombixtechnologiesCreditScoringEngine/main/credit_scoring_dashboard_python_1779359937321.png)

---

## 🚀 Key Features

1. **Synthetic Credit Data Generator**: Simulate up to 5,000 applicant profiles using a Gaussian distribution. Simulates correlations between high Debt-to-Income (DTI), credit card utilization, inquiries, history length, and probability of default.
2. **Dual Model Architectures**:
   - **Logistic Regression**: Standardized with `StandardScaler` and trained with L2 (Ridge) regularization.
   - **Decision Tree Classifier**: Built recursively utilizing Gini Impurity to split profiles.
3. **Interactive What-If Simulator**: Adjust an applicant's parameters (e.g. Monthly Income, CC Utilization, Delinquencies) and see their FICO-mapped credit score (300-850) and approval verdict update dynamically in real time.
4. **Explainable AI (XAI)**:
   - Visualizes horizontal waterfall contribution bars for Logistic Regression.
   - Traces the sequential logical path of splits for Decision Tree paths.
5. **Credit Advisory System**: Provides actionable advisory comments based on weights and metrics (e.g., suggestions to pay down balances under 30% or limit inquiries).

---

## 🛠️ Tech Stack
- **Backend**: Python, FastAPI, Scikit-Learn, Pandas, Numpy, Uvicorn
- **Frontend**: HTML5, Vanilla CSS3 (Custom Glassmorphic Layouts & Animations), Vanilla JS (ES6), Chart.js (via CDN), Lucide Icons (via CDN)

---

## 📖 How to Run Locally

### 1. Install Requirements
Ensure Python 3.8+ is installed. In your terminal, run:
```bash
pip install -r backend/requirements.txt
```

### 2. Start the Uvicorn FastAPI Server
Start the backend application:
```bash
uvicorn backend.main:app --reload --port 8000
```
*You can view the interactive swagger API documentation at `http://127.0.0.1:8000/docs`.*

### 3. Open the Dashboard
Open your browser and navigate to:
👉 **[http://localhost:8000/](http://localhost:8000/)**

The FastAPI server will serve the static files (`index.html`, `style.css`, `app.js`) directly and link them to the ML endpoints.
