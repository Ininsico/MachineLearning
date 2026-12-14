const $ = (id) => document.getElementById(id);
const dropzone = $("dropzone");
const fileInput = $("file-input");
const preview = $("preview");
const dropEmpty = $("drop-empty");
const result = $("result");
const idle = $("idle");
const loading = $("loading");
const errorBox = $("error");
const browse = $("browse");
const sampleBtn = $("sample");
const latencyTag = $("latency-tag");
const modelStatus = $("model-status");

let busy = false;

function setPreview(src) {
  preview.src = src;
  preview.hidden = false;
  dropEmpty.hidden = true;
}

function setBusy(value) {
  busy = value;
  loading.hidden = !value;
  if (value) {
    result.hidden = true;
    idle.hidden = true;
    latencyTag.textContent = "running";
  }
  browse.disabled = value;
  sampleBtn.disabled = value;
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
  latencyTag.textContent = "error";
}

function clearError() {
  errorBox.hidden = true;
  errorBox.textContent = "";
}

function pct(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function render(data) {
  $("prediction").textContent = data.prediction.replaceAll("_", " ");
  $("confidence").textContent = pct(data.confidence);
  $("confidence-ring").style.setProperty("--p", (data.confidence * 100).toFixed(1));
  $("cam-image").src = data.gradcam;
  $("source").textContent = data.source || "upload";
  $("latency").textContent = `${Math.round(data.latency_ms)} ms on CPU`;
  latencyTag.textContent = "done";

  const bars = $("bars");
  bars.innerHTML = "";
  data.probabilities.forEach((item, index) => {
    const row = document.createElement("div");
    row.className = "bar-row" + (index === 0 ? " top" : "");
    row.innerHTML = `
      <span class="bar-label">${item.label.replaceAll("_", " ")}</span>
      <span class="bar-track"><span class="bar-fill"></span></span>
      <span class="bar-value">${pct(item.probability)}</span>`;
    bars.appendChild(row);
    const fill = row.querySelector(".bar-fill");
    requestAnimationFrame(() => {
      fill.style.width = `${Math.max(0.6, item.probability * 100)}%`;
    });
  });

  result.hidden = false;
  idle.hidden = true;
}

async function analyze(file) {
  if (busy || !file) return;
  clearError();
  setPreview(URL.createObjectURL(file));
  setBusy(true);
  try {
    const body = new FormData();
    body.append("file", file);
    const response = await fetch("/predict", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "prediction failed");
    render(data);
  } catch (err) {
    showError(err.message || "prediction failed");
  } finally {
    setBusy(false);
  }
}

async function useSample() {
  if (busy) return;
  clearError();
  setBusy(true);
  try {
    const response = await fetch("/api/sample");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "sample failed");
    setPreview(data.image);
    render(data);
  } catch (err) {
    showError(err.message || "sample failed");
  } finally {
    setBusy(false);
  }
}

["dragenter", "dragover"].forEach((event) => {
  dropzone.addEventListener(event, (e) => {
    e.preventDefault();
    dropzone.classList.add("drag");
  });
});
["dragleave", "drop"].forEach((event) => {
  dropzone.addEventListener(event, (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag");
  });
});
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files && e.dataTransfer.files[0];
  if (file) analyze(file);
});
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) analyze(fileInput.files[0]);
  fileInput.value = "";
});
browse.addEventListener("click", (e) => {
  e.stopPropagation();
  fileInput.click();
});
sampleBtn.addEventListener("click", useSample);

async function loadModelInfo() {
  try {
    const [health, metrics] = await Promise.all([
      fetch("/health").then((r) => r.json()),
      fetch("/api/metrics").then((r) => r.json()),
    ]);
    modelStatus.innerHTML = '<span class="pulse"></span><span>model ready · CPU</span>';
    if (metrics && metrics.test) {
      const m = metrics.test;
      const gap = metrics.gap;
      const final = metrics.final;
      $("metrics").innerHTML = `
        <span class="metric"><b>${m.f1.toFixed(3)}</b><small>held-out macro F1</small></span>
        <span class="metric"><b>${metrics.train_f1.toFixed(3)}</b><small>train F1</small></span>
        <span class="metric"><b>${gap.toFixed(3)}</b><small>gap</small></span>
        <span class="metric"><b>${final.toFixed(3)}</b><small>final score</small></span>
        <span class="audit-note">No test images were used for training · ${health.classes.length} classes</span>`;
    }
  } catch (err) {
    modelStatus.innerHTML = '<span class="pulse"></span><span>model loaded</span>';
  }
}

loadModelInfo();
