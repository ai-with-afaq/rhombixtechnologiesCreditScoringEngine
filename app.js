// Aegis Credit Scoring Engine - UI Controller and API Interface

const API_BASE = window.location.protocol === "file:" 
    ? "http://localhost:8000/api" 
    : "/api";

const FEATURE_NAMES = [
    "Monthly Income",
    "Monthly Debt",
    "Credit Card Utilization",
    "Delinquencies",
    "Credit History Length",
    "Hard Inquiries",
    "Age"
];

// State variables
let currentAlgo = "logistic-regression";
let rocChart = null;

// DOM Elements
const samplesInput = document.getElementById("dataset-samples");
const samplesVal = document.getElementById("samples-val");
const defaultRateInput = document.getElementById("dataset-default-rate");
const defaultRateVal = document.getElementById("default-rate-val");
const btnGenerate = document.getElementById("btn-generate");

const modelAlgoSelect = document.getElementById("model-algo");
const lrParamsDiv = document.getElementById("lr-params");
const dtParamsDiv = document.getElementById("dt-params");

// Logistic Regression inputs
const lrRateInput = document.getElementById("lr-rate");
const lrRateVal = document.getElementById("lr-rate-val");
const lrEpochsInput = document.getElementById("lr-epochs");
const lrEpochsVal = document.getElementById("lr-epochs-val");
const lrLambdaInput = document.getElementById("lr-lambda");
const lrLambdaVal = document.getElementById("lr-lambda-val");

// Decision Tree inputs
const dtDepthInput = document.getElementById("dt-depth");
const dtDepthVal = document.getElementById("dt-depth-val");
const dtSplitInput = document.getElementById("dt-split");
const dtSplitVal = document.getElementById("dt-split-val");

const btnTrain = document.getElementById("btn-train");
const consoleOutput = document.getElementById("console-output");

// Stats elements
const statAccuracy = document.getElementById("stat-accuracy");
const statPrecision = document.getElementById("stat-precision");
const statRecall = document.getElementById("stat-recall");
const statAuc = document.getElementById("stat-auc");

// Matrix elements
const matrixTN = document.getElementById("matrix-tn");
const matrixFP = document.getElementById("matrix-fp");
const matrixFN = document.getElementById("matrix-fn");
const matrixTP = document.getElementById("matrix-tp");

// Calculator inputs
const calcIncome = document.getElementById("calc-income");
const calcIncomeVal = document.getElementById("calc-income-val");
const calcDebt = document.getElementById("calc-debt");
const calcDebtVal = document.getElementById("calc-debt-val");
const calcUtil = document.getElementById("calc-util");
const calcUtilVal = document.getElementById("calc-util-val");
const calcDelinq = document.getElementById("calc-delinq");
const calcDelinqVal = document.getElementById("calc-delinq-val");
const calcHistory = document.getElementById("calc-history");
const calcHistoryVal = document.getElementById("calc-history-val");
const calcInq = document.getElementById("calc-inq");
const calcInqVal = document.getElementById("calc-inq-val");
const calcAge = document.getElementById("calc-age");
const calcAgeVal = document.getElementById("calc-age-val");

// Prediction outputs
const scoreText = document.getElementById("score-text");
const gaugeFill = document.getElementById("gauge-score-fill");
const verdictBadge = document.getElementById("verdict");
const probValSpan = document.getElementById("prob-val");
const waterfallBox = document.getElementById("waterfall-box");
const rulesBox = document.getElementById("rules-box");
const recItemsList = document.getElementById("rec-items");
const btnTabRules = document.getElementById("btn-tab-rules");

// Initialize listeners on page load
document.addEventListener("DOMContentLoaded", async () => {
    setupUIControls();
    logToConsole("Initializing connection to Python FastAPI backend...", true);
    
    // Test initial connection and populate default dataset/train
    try {
        await generateAndSplitData();
        await trainModel();
    } catch (err) {
        logToConsole("⚠️ Connection Error: Could not reach Python backend on http://localhost:8000.");
        logToConsole("Please start the backend server via uvicorn first!");
    }
});

// Logs output helper
function logToConsole(text, clear = false) {
    if (clear) {
        consoleOutput.innerHTML = text;
    } else {
        consoleOutput.innerHTML += "\n" + text;
    }
    consoleOutput.scrollTop = consoleOutput.scrollHeight;
}

// Bind slider display inputs
function setupUIControls() {
    // Dataset Controls
    samplesInput.addEventListener("input", () => {
        samplesVal.innerText = samplesInput.value;
    });
    defaultRateInput.addEventListener("input", () => {
        defaultRateVal.innerText = Math.round(defaultRateInput.value * 100) + "%";
    });

    // Logistic Regression parameters
    lrRateInput.addEventListener("input", () => {
        lrRateVal.innerText = parseFloat(lrRateInput.value).toFixed(2);
    });
    lrEpochsInput.addEventListener("input", () => {
        lrEpochsVal.innerText = lrEpochsInput.value;
    });
    lrLambdaInput.addEventListener("input", () => {
        lrLambdaVal.innerText = parseFloat(lrLambdaInput.value).toFixed(3);
    });

    // Decision Tree parameters
    dtDepthInput.addEventListener("input", () => {
        dtDepthVal.innerText = dtDepthInput.value;
    });
    dtSplitInput.addEventListener("input", () => {
        dtSplitVal.innerText = dtSplitInput.value;
    });

    // Algorithm selection view toggle
    modelAlgoSelect.addEventListener("change", () => {
        currentAlgo = modelAlgoSelect.value;
        if (currentAlgo === "logistic-regression") {
            lrParamsDiv.style.display = "block";
            dtParamsDiv.style.display = "none";
            btnTabRules.style.display = "none";
            switchXaiTab("contributions");
        } else {
            lrParamsDiv.style.display = "none";
            dtParamsDiv.style.display = "block";
            btnTabRules.style.display = "inline-block";
        }
    });

    // Generate Dataset Button
    btnGenerate.addEventListener("click", async () => {
        try {
            btnGenerate.disabled = true;
            await generateAndSplitData();
            await trainModel();
        } catch (e) {
            console.error(e);
        } finally {
            btnGenerate.disabled = false;
        }
    });

    // Train Model Button
    btnTrain.addEventListener("click", async () => {
        try {
            btnTrain.disabled = true;
            await trainModel();
        } catch (e) {
            console.error(e);
        } finally {
            btnTrain.disabled = false;
        }
    });

    // Calculator inputs update scoring
    const calcInputs = [calcIncome, calcDebt, calcUtil, calcDelinq, calcHistory, calcInq, calcAge];
    calcInputs.forEach(input => {
        input.addEventListener("input", () => {
            updateValueDisplays();
            evaluateApplicant();
        });
    });
}

function updateValueDisplays() {
    calcIncomeVal.innerText = "$" + parseInt(calcIncome.value).toLocaleString();
    calcDebtVal.innerText = "$" + parseInt(calcDebt.value).toLocaleString();
    calcUtilVal.innerText = calcUtil.value + "%";
    calcDelinqVal.innerText = calcDelinq.value;
    calcHistoryVal.innerText = calcHistory.value + " Years";
    calcInqVal.innerText = calcInq.value;
    calcAgeVal.innerText = calcAge.value;
}

// Generate credit synthetic dataset via API
async function generateAndSplitData() {
    const size = parseInt(samplesInput.value);
    const rate = parseFloat(defaultRateInput.value);
    
    logToConsole(`Generating ${size} synthetic credit histories from Python (default rate: ${Math.round(rate*100)}%)...`);
    
    const response = await fetch(`${API_BASE}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ num_samples: size, default_rate: rate })
    });

    if (!response.ok) {
        throw new Error("Failed to generate data from API backend.");
    }

    const data = await response.json();
    logToConsole(`[Data Generated] Good Class: ${data.good_count}, Bad Class (defaults): ${data.bad_count}`);
}

// Train ML model via API
async function trainModel() {
    logToConsole(`Sending train command for: ${currentAlgo === 'logistic-regression' ? 'Logistic Regression' : 'Decision Tree Classifier'}...`);

    const t0 = performance.now();
    let bodyData = { algorithm: currentAlgo };

    if (currentAlgo === "logistic-regression") {
        bodyData.lr_rate = parseFloat(lrRateInput.value);
        bodyData.epochs = parseInt(lrEpochsInput.value);
        bodyData.lambda_val = parseFloat(lrLambdaInput.value);
    } else {
        bodyData.max_depth = parseInt(dtDepthInput.value);
        bodyData.min_samples_split = parseInt(dtSplitInput.value);
    }

    const response = await fetch(`${API_BASE}/train`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(bodyData)
    });

    if (!response.ok) {
        throw new Error("Model training failed on API backend.");
    }

    const report = await response.json();
    const t1 = performance.now();
    logToConsole(`Python model trained in ${(t1 - t0).toFixed(1)} ms.`);

    // Update UI Stats Cards
    statAccuracy.innerText = (report.metrics.accuracy * 100).toFixed(1) + "%";
    statPrecision.innerText = (report.metrics.precision * 100).toFixed(1) + "%";
    statRecall.innerText = (report.metrics.recall * 100).toFixed(1) + "%";
    statAuc.innerText = report.metrics.auc.toFixed(3);

    // Update Confusion Matrix
    matrixTN.innerText = report.confusion_matrix.tn;
    matrixFP.innerText = report.confusion_matrix.fp;
    matrixFN.innerText = report.confusion_matrix.fn;
    matrixTP.innerText = report.confusion_matrix.tp;

    // Render ROC Plot
    renderRocChart(report.roc);

    // Evaluate calculator inputs immediately on new model weights
    await evaluateApplicant();
}

// Plot ROC curve using Chart.js
function renderRocChart(rocPoints) {
    const ctx = document.getElementById("roc-chart").getContext("2d");
    
    if (rocChart) {
        rocChart.destroy();
    }

    const dataPoints = rocPoints.map(p => ({ x: p.fpr, y: p.tpr }));

    rocChart = new Chart(ctx, {
        type: 'line',
        data: {
            datasets: [
                {
                    label: 'Python sklearn ROC',
                    data: dataPoints,
                    borderColor: '#6366F1',
                    borderWidth: 3,
                    fill: false,
                    tension: 0.1,
                    pointRadius: 1,
                    pointHoverRadius: 4
                },
                {
                    label: 'Baseline (Random)',
                    data: [{x: 0, y: 0}, {x: 1, y: 1}],
                    borderColor: 'rgba(255, 255, 255, 0.15)',
                    borderWidth: 1.5,
                    borderDash: [5, 5],
                    fill: false,
                    pointRadius: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        color: '#9CA3AF',
                        font: { family: 'Outfit' }
                    }
                }
            },
            scales: {
                x: {
                    type: 'linear',
                    position: 'bottom',
                    title: {
                        display: true,
                        text: 'False Positive Rate (FPR)',
                        color: '#9CA3AF',
                        font: { family: 'Inter' }
                    },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#6B7280' },
                    min: 0,
                    max: 1
                },
                y: {
                    title: {
                        display: true,
                        text: 'True Positive Rate (TPR)',
                        color: '#9CA3AF',
                        font: { family: 'Inter' }
                    },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#6B7280' },
                    min: 0,
                    max: 1
                }
            }
        }
    });
}

// Score single applicant via API based on interactive input parameters
async function evaluateApplicant() {
    const income = parseFloat(calcIncome.value);
    const debt = parseFloat(calcDebt.value);
    const ccUtil = parseFloat(calcUtil.value);
    const delinquencies = parseInt(calcDelinq.value);
    const creditHistoryLength = parseFloat(calcHistory.value);
    const hardInquiries = parseInt(calcInq.value);
    const age = parseFloat(calcAge.value);

    try {
        const response = await fetch(`${API_BASE}/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                income, debt, cc_util: ccUtil, delinquencies, 
                credit_history_length: creditHistoryLength, 
                hard_inquiries: hardInquiries, age
            })
        });

        if (!response.ok) {
            throw new Error("Single prediction failed on backend.");
        }

        const data = await response.json();
        
        // Convert probability to score (300 to 850)
        const score = data.score;
        const probGood = data.prob_good;

        // Update Score Meter Display
        scoreText.innerText = score;
        probValSpan.innerText = Math.round(probGood * 100) + "%";

        // Set Verdict badging
        verdictBadge.className = "verdict-badge";
        if (score >= 670) {
            verdictBadge.innerText = "Approved";
            verdictBadge.classList.add("approved");
        } else if (score >= 580) {
            verdictBadge.innerText = "Review Status";
            verdictBadge.classList.add("review");
        } else {
            verdictBadge.innerText = "Denied";
            verdictBadge.classList.add("denied");
        }

        // Move the visual gauge fill pointer
        const percent = (score - 300) / 550;
        const rotation = -135 + percent * 180;
        gaugeFill.style.transform = `rotate(${rotation}deg)`;

        // Handle Explainability Tabs
        if (currentAlgo === "logistic-regression") {
            drawContributionsXai(data.contributions);
        } else {
            drawDecisionTreeRules(data.rules);
        }

        // Update dynamically calculated advisors
        generateAdvisory(income, debt, ccUtil, delinquencies, creditHistoryLength, hardInquiries, score);

    } catch (e) {
        console.error("Prediction update error:", e);
    }
}

// Plot XAI horizontal waterfall bar graphs for Logistic Regression
function drawContributionsXai(contributions) {
    waterfallBox.innerHTML = "";
    
    // Find maximum absolute impact for scaling bars visually
    const maxImpact = Math.max(...contributions.map(c => Math.abs(c.impact)), 0.01);

    contributions.forEach(c => {
        const item = document.createElement("div");
        item.className = "waterfall-bar-item";

        const label = document.createElement("span");
        label.className = "waterfall-label";
        label.innerText = c.name;

        const visual = document.createElement("div");
        visual.className = "waterfall-visual";

        const fill = document.createElement("div");
        fill.className = "waterfall-fill " + (c.impact >= 0 ? "positive" : "negative");
        
        const widthPct = Math.min(100, (Math.abs(c.impact) / maxImpact) * 100);
        fill.style.width = widthPct + "%";
        
        if (c.impact >= 0) {
            fill.style.left = "50%";
        } else {
            fill.style.left = `calc(50% - ${widthPct}%)`;
        }

        visual.appendChild(fill);

        const val = document.createElement("span");
        val.className = "waterfall-val " + (c.impact >= 0 ? "pos" : "neg");
        val.innerText = (c.impact >= 0 ? "+" : "") + c.impact.toFixed(2);

        item.appendChild(label);
        item.appendChild(visual);
        item.appendChild(val);
        
        waterfallBox.appendChild(item);
    });
}

// Display rule paths for Decision Trees
function drawDecisionTreeRules(rules) {
    rulesBox.innerHTML = "";

    rules.forEach((p, idx) => {
        const step = document.createElement("div");
        step.className = "rule-step";
        step.innerHTML = `<i data-lucide="chevrons-right"></i><span>Split ${idx+1}: ${p}</span>`;
        rulesBox.appendChild(step);
    });

    lucide.createIcons({
        attrs: {
            class: 'rule-step-icon'
        },
        nameAttr: 'data-lucide'
    });
}

// Switch tabs inside credit calculator
function switchXaiTab(tabId) {
    const tabContents = document.querySelectorAll(".tab-content");
    const tabButtons = document.querySelectorAll(".tab-btn");

    tabContents.forEach(content => content.classList.remove("active"));
    tabButtons.forEach(btn => btn.classList.remove("active"));

    document.getElementById("xai-" + tabId).classList.add("active");
    const btn = Array.from(tabButtons).find(b => b.getAttribute("onclick").includes(tabId));
    if (btn) btn.classList.add("active");
}

// Advice advisor mapping weights
function generateAdvisory(income, debt, ccUtil, delinquencies, creditHistoryLength, hardInquiries, score) {
    recItemsList.innerHTML = "";
    const advices = [];

    const dti = debt / income;

    if (score >= 740) {
        advices.push("Excellent profile! Continue maintaining low credit usage and timely payments.");
    } else {
        if (ccUtil > 30) {
            advices.push(`Your credit card utilization is ${ccUtil}%. Pay down balances below 30% to improve score.`);
        }
        if (dti > 0.40) {
            advices.push(`Debt-to-Income ratio (${Math.round(dti*100)}%) exceeds standard 40% target. Pay off revolving loans.`);
        }
        if (delinquencies > 0) {
            advices.push("Resolve outstanding defaults. A 12-month payment record without issues helps recovery.");
        }
        if (hardInquiries > 2) {
            advices.push(`You have ${hardInquiries} hard inquiries. Restrict new credit inquiries for the next 6 months.`);
        }
        if (creditHistoryLength < 5) {
            advices.push(`Your credit history (${creditHistoryLength} Yrs) is short. Keep older credit accounts open.`);
        }
    }

    if (advices.length === 0) {
        advices.push("Your financial parameters are in balance. Continue routine debt coverage.");
    }

    advices.forEach(adv => {
        const li = document.createElement("li");
        li.className = "rec-item";
        li.innerHTML = `<i data-lucide="info"></i><span>${adv}</span>`;
        recItemsList.appendChild(li);
    });

    lucide.createIcons({
        nameAttr: 'data-lucide'
    });
}
