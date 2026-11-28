// ========================================================
// CardioScan AI - Frontend Interactions & Dynamic Engine
// ========================================================

const PRESETS = {
  healthy: {
    age: 38,
    sex: "Female",
    cp: "typical angina",
    trestbps: 115,
    chol: 175,
    fbs: "False",
    restecg: "normal",
    thalch: 172,
    exang: "False",
    oldpeak: 0.0,
    slope: "upsloping",
    ca: "0.0",
    thal: "normal"
  },
  moderate: {
    age: 52,
    sex: "Male",
    cp: "non-anginal",
    trestbps: 135,
    chol: 235,
    fbs: "False",
    restecg: "st-t abnormality",
    thalch: 148,
    exang: "False",
    oldpeak: 1.2,
    slope: "flat",
    ca: "0.0",
    thal: "normal"
  },
  high_risk: {
    age: 67,
    sex: "Male",
    cp: "asymptomatic",
    trestbps: 160,
    chol: 286,
    fbs: "True",
    restecg: "lv hypertrophy",
    thalch: 108,
    exang: "True",
    oldpeak: 2.8,
    slope: "flat",
    ca: "2.0",
    thal: "reversable defect"
  }
};

function applyPreset(type) {
  const data = PRESETS[type];
  if (!data) return;

  for (const [key, value] of Object.entries(data)) {
    const el = document.getElementById(key);
    if (el) {
      el.value = value;
    }
  }

  // Trigger smooth pulse highlight on inputs
  const formCard = document.querySelector("#predictionForm");
  if (formCard) {
    formCard.style.transition = "box-shadow 0.3s ease";
    formCard.style.boxShadow = "0 0 15px rgba(58, 134, 255, 0.4)";
    setTimeout(() => {
      formCard.style.boxShadow = "none";
    }, 400);
  }

  // Automatically trigger prediction for instant feedback
  submitPrediction();
}

async function submitPrediction() {
  const form = document.getElementById("predictionForm");
  if (!form) return;

  const submitBtn = document.getElementById("submitBtn");
  const modelSelect = document.getElementById("modelSelect");
  const selectedModel = modelSelect ? modelSelect.value : "random_forest";

  const formData = {
    model: selectedModel,
    age: document.getElementById("age").value,
    sex: document.getElementById("sex").value,
    cp: document.getElementById("cp").value,
    trestbps: document.getElementById("trestbps").value,
    chol: document.getElementById("chol").value,
    fbs: document.getElementById("fbs").value,
    restecg: document.getElementById("restecg").value,
    thalch: document.getElementById("thalch").value,
    exang: document.getElementById("exang").value,
    oldpeak: document.getElementById("oldpeak").value,
    slope: document.getElementById("slope").value,
    ca: document.getElementById("ca").value,
    thal: document.getElementById("thal").value,
  };

  // UI state: loading
  if (submitBtn) {
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Analyzing Vitals...';
  }

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(formData)
    });

    const result = await res.json();
    if (result.success) {
      renderResult(result);
    } else {
      alert("Prediction error: " + (result.error || "Unknown error"));
    }
  } catch (err) {
    console.error("Network error:", err);
    alert("Failed to communicate with prediction service.");
  } finally {
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Compute Diagnostic Prediction';
    }
  }
}

function renderResult(data) {
  const placeholder = document.getElementById("resultPlaceholder");
  const content = document.getElementById("resultContent");
  const gaugeCircle = document.getElementById("gaugeCircle");
  const riskPercent = document.getElementById("riskPercent");
  const verdictBanner = document.getElementById("verdictBanner");
  const verdictText = document.getElementById("verdictText");
  const verdictSub = document.getElementById("verdictSub");
  const factorsList = document.getElementById("factorsList");
  const modelUsedName = document.getElementById("modelUsedName");
  const modelBadge = document.getElementById("modelBadge");

  if (placeholder) placeholder.style.display = "none";
  if (content) {
    content.classList.remove("active");
    void content.offsetWidth; // trigger reflow
    content.classList.add("active");
  }

  // Update gauge circle style
  if (gaugeCircle) {
    gaugeCircle.style.setProperty("--gauge-percent", `${data.risk_percent}%`);
    gaugeCircle.style.setProperty("--gauge-color", data.risk_color);
    gaugeCircle.style.setProperty("--gauge-glow", `${data.risk_color}40`);
  }

  if (riskPercent) {
    riskPercent.textContent = `${data.risk_percent}%`;
    riskPercent.style.color = data.risk_color;
  }

  // Verdict banner styling
  if (verdictBanner) {
    verdictBanner.style.borderColor = data.risk_color;
    verdictBanner.style.backgroundColor = `${data.risk_color}12`;
    verdictBanner.style.boxShadow = `0 4px 20px ${data.risk_color}20`;
  }

  if (verdictText) {
    verdictText.textContent = data.verdict;
    verdictText.style.color = data.risk_color;
  }

  if (verdictSub) {
    verdictSub.textContent = data.severity_desc;
    verdictSub.style.color = "#ced2e2";
  }

  // Model indicator
  if (modelUsedName) {
    modelUsedName.textContent = `${data.model_used}${data.is_best ? ' (Best Model)' : ''}`;
  }

  if (modelBadge) {
    modelBadge.className = data.is_best ? "model-pill-badge best" : "model-pill-badge";
    modelBadge.innerHTML = data.is_best 
      ? `<i class="fa-solid fa-crown"></i> ${data.model_used} (Best)`
      : `<i class="fa-solid fa-microchip"></i> ${data.model_used}`;
  }

  // Factors list
  if (factorsList) {
    factorsList.innerHTML = "";
    data.key_factors.forEach(factor => {
      const li = document.createElement("li");
      li.className = "factor-item";
      li.textContent = factor;
      factorsList.appendChild(li);
    });
  }
}

// Event Listeners
document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predictionForm");
  if (form) {
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      submitPrediction();
    });
  }

  const modelSelect = document.getElementById("modelSelect");
  if (modelSelect) {
    modelSelect.addEventListener("change", () => {
      // Re-run prediction if results are currently visible
      const content = document.getElementById("resultContent");
      if (content && content.classList.contains("active")) {
        submitPrediction();
      }
    });
  }
});
