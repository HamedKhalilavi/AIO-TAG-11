"use strict";

const byId = (id) => document.getElementById(id);
const labels = {
  properly_displayed: "Properly displayed",
  inside_out: "Inside out",
  back_side: "Back side",
  poorly_positioned: "Poorly positioned",
};
const reviewCopy = {
  unsuitable_condition: "The predicted condition is unsuitable for publishing.",
  low_confidence: "The model confidence is below the review threshold.",
  incomplete_frame: "The framing check suggests part of the garment may be missing.",
  incomplete_class_coverage: "One or more condition scores were unavailable for this photo.",
  orientation_uncertain: "The orientation check found uncertain evidence.",
};
const formattedPercent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
let selectedFile;
let previewUrl;
let request;
let modelReady = false;
let selectionVersion = 0;

function syncButton() {
  byId("inspect-button").disabled = !selectedFile || !modelReady || Boolean(request);
  byId("inspect-button").textContent = request ? "Inspecting…" : "Inspect photo";
}

function showError(message) {
  const error = byId("error");
  error.textContent = message;
  error.hidden = !message;
}

function selectPhoto(file) {
  selectionVersion += 1;
  request?.abort();
  request = null;
  selectedFile = undefined;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  byId("photo-preview")?.remove();
  byId("placeholder").hidden = false;
  byId("photo-name").textContent = "";
  document.querySelectorAll(".sample-credit").forEach((credit) => { credit.hidden = true; });
  byId("result").hidden = true;
  const message = byId("result-message");
  message.classList.remove("screen-reader");
  message.textContent = "Choose a photo and select Inspect photo to see the result.";
  showError("");
  if (file && !["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    showError("Choose a JPG, PNG or WebP photo.");
  } else if (file && (file.size === 0 || file.size > 10 * 1024 * 1024)) {
    showError("Choose an image between 1 byte and 10 MiB.");
  } else if (file) {
    selectedFile = file;
    previewUrl = URL.createObjectURL(file);
    const preview = document.createElement("img");
    preview.id = "photo-preview";
    preview.alt = "Selected garment photo";
    preview.src = previewUrl;
    byId("drop-zone").append(preview);
    byId("placeholder").hidden = true;
    byId("photo-name").textContent = file.name;
    message.textContent = "Photo selected. Select Inspect photo when ready.";
  }
  syncButton();
}

function renderResult(data) {
  byId("result").hidden = false;
  byId("disposition").toggleAttribute("data-clear", !data.review_required);
  byId("disposition-title").textContent = data.review_required ? "Needs human review" : "No review flags";
  const reasons = byId("review-reasons");
  reasons.replaceChildren();
  for (const reason of data.review_reasons) {
    const item = document.createElement("li");
    item.textContent = reviewCopy[reason];
    reasons.append(item);
  }
  reasons.hidden = !data.review_reasons.length;
  byId("prediction").textContent = labels[data.predicted_condition];
  byId("confidence").textContent = formattedPercent.format(data.confidence);
  byId("framing").textContent = { complete: "Complete", cropped: "Cropped" }[data.crop_status] ?? "Unavailable";
  const scores = byId("scores");
  scores.replaceChildren();
  for (const [label, name] of Object.entries(labels)) {
    const item = document.createElement("li");
    const caption = document.createElement("span");
    const value = document.createElement("output");
    const probability = data.category_probabilities[label];
    caption.textContent = name;
    value.textContent = probability === undefined ? "Unavailable" : formattedPercent.format(probability);
    item.append(caption, value);
    if (probability === undefined) {
      item.className = "unavailable";
    } else {
      const meter = document.createElement("meter");
      meter.value = probability;
      meter.setAttribute("aria-label", name);
      item.append(meter);
    }
    scores.append(item);
  }
}

async function checkModel() {
  const status = byId("model-status");
  try {
    const response = await fetch("/health", { cache: "no-store" });
    if (!response.ok) throw new Error();
    const model = await response.json();
    modelReady = true;
    if (model.missing_classes.length) {
      status.dataset.kind = "limited";
      const missing = model.missing_classes.map((label) => labels[label]).join(", ");
      status.textContent = `${model.classes.length} of 4 conditions available · ${missing} requires human review`;
    } else {
      status.textContent = "Model ready · All four conditions available";
    }
  } catch {
    status.dataset.kind = "limited";
    status.textContent = "Model unavailable. Check that the local server and model weights are available, then reload.";
  }
  syncButton();
}

const fileInput = byId("photo-file");
fileInput.addEventListener("change", () => selectPhoto(fileInput.files[0]));
async function loadSample(event) {
  const sampleButton = event.currentTarget;
  const version = ++selectionVersion;
  sampleButton.disabled = true;
  try {
    const response = await fetch(sampleButton.dataset.sample);
    if (!response.ok) throw new Error();
    const image = await response.blob();
    if (version === selectionVersion) {
      fileInput.value = "";
      selectPhoto(new File([image], sampleButton.dataset.filename, { type: "image/jpeg" }));
      byId(sampleButton.dataset.credit).hidden = false;
    }
  } catch {
    if (version === selectionVersion) showError("The sample could not be loaded. Choose a photo from your device.");
  } finally {
    sampleButton.disabled = false;
  }
}
document.querySelectorAll("[data-sample]").forEach((button) => button.addEventListener("click", loadSample));
const dropZone = byId("drop-zone");
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.setAttribute("data-dragging", "");
});
dropZone.addEventListener("dragleave", () => dropZone.removeAttribute("data-dragging"));
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.removeAttribute("data-dragging");
  fileInput.value = "";
  selectPhoto(event.dataTransfer.files[0]);
});

byId("inspection-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!selectedFile || request || !modelReady) return;
  const controller = new AbortController();
  request = controller;
  syncButton();
  showError("");
  byId("result").hidden = true;
  const message = byId("result-message");
  message.classList.remove("screen-reader");
  message.textContent = "Inspecting the selected photo…";
  const body = new FormData();
  body.append("file", selectedFile);
  try {
    const response = await fetch("/predict", { method: "POST", body, signal: controller.signal });
    const data = await response.json();
    if (request !== controller) return;
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Photo inspection failed.");
    renderResult(data);
    message.textContent = "Inspection complete.";
    message.classList.add("screen-reader");
  } catch (error) {
    if (request !== controller) return;
    showError(error.message === "Failed to fetch" ? "Connection lost. Check the server and try again." : error.message);
    message.textContent = "No inspection result. Try again or choose a different photo.";
  } finally {
    if (request === controller) {
      request = null;
      syncButton();
    }
  }
});

checkModel();
