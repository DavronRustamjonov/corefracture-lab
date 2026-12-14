/**
 * CoreFracture Lab — static, client-only inference application.
 * Uploaded image pixels are never sent to a server. Models, examples and the
 * experiment record are fetched from this same site. Inference runs in a Worker.
 */
const $ = (id) => document.getElementById(id);
const state = {
  spec: null,
  metrics: null,
  examples: [],
  image: null,
  generation: 0,
  requestedImage: 0,
  results: new Map(),
  modelId: null,
  threshold: 0.5,
  opacity: 0.55,
  view: "overlay",
  split: 0.5,
  busy: false,
  worker: null,
  job: 0,
  cancelPending: null,
};

const format = {
  percent(value, digits = 1) {
    return finite(value) ? `${(Number(value) * 100).toFixed(digits)}%` : "—";
  },
  count(value) {
    return finite(value)
      ? new Intl.NumberFormat("en-US").format(Number(value))
      : "—";
  },
  decimal(value, digits = 1) {
    return finite(value) ? Number(value).toFixed(digits) : "—";
  },
  seconds(value) {
    if (!finite(value)) return "—";
    const seconds = Number(value);
    if (seconds >= 3600) return `${(seconds / 3600).toFixed(1)} soat`;
    if (seconds >= 60) return `${(seconds / 60).toFixed(1)} daq`;
    return `${seconds.toFixed(1)} s`;
  },
};

function finite(value) {
  return (
    value !== null &&
    value !== undefined &&
    value !== "" &&
    Number.isFinite(Number(value))
  );
}
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function modelById(id) {
  return state.spec?.models.find((model) => model.id === id);
}
function currentModel() {
  return modelById(state.modelId);
}
function announce(message) {
  $("announcer").textContent = message;
}
function notice(message) {
  $("notice-text").textContent = message;
  $("notice").hidden = false;
  announce(message);
}
function clearNotice() {
  $("notice").hidden = true;
}
function runtime(message, kind = "") {
  $("runtime-text").textContent = message;
  $("runtime-pill").className = `runtime-pill ${kind}`;
}
function localUrl(path) {
  return new URL(path, document.baseURI).href;
}

async function getJson(path) {
  const response = await fetch(localUrl(path), { cache: "no-cache" });
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  const type = response.headers.get("content-type") || "";
  if (type.includes("text/html"))
    throw new Error(`${path}: JSON o‘rniga HTML qaytdi`);
  return response.json();
}

function updateModelUi() {
  const current = currentModel();
  document.querySelectorAll(".model-option").forEach((node) => {
    const selected = node.dataset.id === state.modelId;
    node.classList.toggle("selected", selected);
    node.querySelector("input").checked = selected;
  });
  $("active-model-value").textContent = current?.name || "—";
  $("active-model-value").title = current?.name || "";
  $("model-hint").textContent = current?.provisional
    ? `QA uchun vaqtinchalik model · epoch ${current.checkpoint_epoch}. Yakuniy model emas.`
    : state.results.has(state.modelId)
      ? "Shu tasvir uchun model natijasi tayyor."
      : "O‘qitilgan model birinchi tahlilda yuklanadi.";
  const metric = metricModels().find((m) => m.id === state.modelId);
  $("model-size-value").textContent = finite(metric?.model_size_mb)
    ? `${Number(metric.model_size_mb).toFixed(2)} MB · model fayli`
    : "Haqiqiy o‘qitilgan vaznlar";
}

function chooseModel(id) {
  if (state.busy || !modelById(id)) return;
  state.modelId = id;
  state.threshold = Number(currentModel().threshold ?? 0.5);
  $("threshold").value = String(state.threshold);
  $("threshold-output").textContent = state.threshold.toFixed(2);
  updateModelUi();
  render();
  updateActions();
  if (state.image)
    runtime(
      state.results.has(id) ? "Model natijasi tayyor" : "Tasvir tayyor",
      state.results.has(id) ? "ready" : "",
    );
}

function installModels(spec) {
  if (!Array.isArray(spec.models) || !spec.models.length)
    throw new Error("Model tavsifi topilmadi.");
  const width = Number(spec.input?.width),
    height = Number(spec.input?.height);
  if (!(width > 0 && height > 0 && width <= 2048 && height <= 2048))
    throw new Error("Model kirish o‘lchami noto‘g‘ri.");
  state.spec = spec;
  const options = $("model-options");
  options.replaceChildren();
  spec.models.forEach((model, index) => {
    const label = el("label", "model-option");
    label.dataset.id = model.id;
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = "model";
    radio.value = model.id;
    radio.addEventListener("change", () => chooseModel(model.id));
    const info = el("span", "model-label");
    info.append(
      el("strong", "", model.name),
      el("small", "", model.description || "Segmentatsiya modeli"),
    );
    label.append(
      radio,
      info,
      el(
        "span",
        "model-letter",
        model.letter || String.fromCharCode(65 + index),
      ),
    );
    options.append(label);
  });
  $("resolution-label").textContent = `${width} × ${height} model kirishi`;
  $("input-tag").textContent = `RGB / 255 · ${width} × ${height}`;
  if (spec.architecture_description)
    $("architecture-description").textContent = spec.architecture_description;
  if (spec.split_description)
    $("split-description").textContent = spec.split_description;
  if (spec.limitation_description)
    $("limitation-description").textContent = spec.limitation_description;
  if (spec.resize_note) $("resize-note").textContent = spec.resize_note;
  (spec.notes || []).forEach((note) =>
    $("method-notes").append(el("p", "method-note", note)),
  );
  (spec.sources || []).forEach((source) => {
    if (!source.url || !/^https?:\/\//.test(source.url)) return;
    const item = el("li");
    const link = el("a", "", source.title || source.url);
    link.href = source.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    item.append(link);
    if (source.year) item.append(el("span", "source-year", `(${source.year})`));
    if (source.note) item.append(document.createTextNode(` — ${source.note}`));
    $("source-list").append(item);
  });
  for (const [key, id] of [
    ["github", "github-link"],
    ["model_card", "model-card-link"],
    ["report", "report-link"],
  ]) {
    const url = spec.links?.[key];
    if (url && /^(https?:\/\/|\.\/|\/)/.test(url)) {
      $(id).href = url;
      $(id).hidden = false;
    }
  }
  chooseModel(
    modelById(spec.default_model) ? spec.default_model : spec.models[0].id,
  );
}

function updateActions() {
  $("analyze-button").disabled = !state.image || !state.spec || state.busy;
  $("analyze-button").classList.toggle("busy", state.busy);
  $("analyze-button").querySelector("span").textContent = state.busy
    ? "Hisoblanmoqda…"
    : state.view === "compare"
      ? "Ikki modelni taqqoslash"
      : "Yoriqlarni aniqlash";
  $("download-mask").disabled = !state.results.has(state.modelId) || state.busy;
  $("cancel-button").hidden = !state.busy;
  $("upload-button").disabled = state.busy;
  $("clear-image").disabled = state.busy;
  document
    .querySelectorAll(".model-option input, .example-card")
    .forEach((node) => {
      node.disabled = state.busy;
    });
}

function setBusy(busy, message = "Hisoblanmoqda…", detail = "") {
  state.busy = busy;
  $("busy-overlay").hidden = !busy;
  if (busy) {
    $("busy-title").textContent = message;
    $("busy-detail").textContent = detail;
    $("load-progress").removeAttribute("value");
    runtime(message, "busy");
  }
  updateActions();
}

function killWorker() {
  if (state.cancelPending) {
    state.cancelPending();
    state.cancelPending = null;
  }
  if (state.worker) state.worker.terminate();
  state.worker = null;
  state.job += 1;
}

function cancelAnalysis() {
  setBusy(false);
  killWorker();
  runtime(state.image ? "Tahlil bekor qilindi" : "Tasvir tanlang");
  render();
  announce("Tahlil bekor qilindi.");
}

function clearImage() {
  if (state.busy) cancelAnalysis();
  state.generation += 1;
  state.requestedImage += 1;
  if (state.image?.bitmap?.close) state.image.bitmap.close();
  if (state.image?.objectUrl) URL.revokeObjectURL(state.image.objectUrl);
  state.image = null;
  state.results.clear();
  $("file-input").value = "";
  $("file-chip").hidden = true;
  $("image-source").hidden = true;
  document
    .querySelectorAll(".example-card")
    .forEach((node) => node.classList.remove("selected"));
  render();
  updateActions();
  runtime("Tasvir tanlang");
}

async function decodeImage(blob) {
  if (typeof createImageBitmap === "function")
    return createImageBitmap(blob, { imageOrientation: "from-image" });
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const image = new Image();
    image.onload = () => {
      URL.revokeObjectURL(url);
      resolve(image);
    };
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Tasvirni o‘qib bo‘lmadi."));
    };
    image.src = url;
  });
}

async function loadImage(blob, name, example = null, request = null) {
  if (request === null) request = ++state.requestedImage;
  if (request !== state.requestedImage) return;
  if (state.busy) cancelAnalysis();
  clearNotice();
  if (!["image/jpeg", "image/png", "image/webp"].includes(blob.type)) {
    throw new Error("JPG, PNG yoki WEBP tasvirini tanlang.");
  }
  if (blob.size > 25 * 1024 * 1024)
    throw new Error(
      "Tasvir 25 MB dan katta. Kichikroq fayl yoki kesilgan tasvir yuklang.",
    );
  const generation = ++state.generation;
  const bitmap = await decodeImage(blob);
  const width = bitmap.width || bitmap.naturalWidth;
  const height = bitmap.height || bitmap.naturalHeight;
  if (generation !== state.generation || request !== state.requestedImage) {
    bitmap.close?.();
    return;
  }
  if (width * height > 40_000_000 || width > 16000 || height > 16000) {
    bitmap.close?.();
    throw new Error(
      "Tasvir o‘lchami juda katta. 40 megapikseldan kichikroq sohani yuklang.",
    );
  }
  if (state.image?.bitmap?.close) state.image.bitmap.close();
  if (state.image?.objectUrl) URL.revokeObjectURL(state.image.objectUrl);
  state.image = { bitmap, width, height, name, example };
  state.results.clear();
  $("file-name").textContent = name;
  $("file-dimensions").textContent =
    `${width} × ${height} px · ${(blob.size / 1024).toFixed(0)} KB`;
  $("file-chip").hidden = false;
  $("source-tag").textContent = example
    ? splitLabel(example.split)
    : "SIZ YUKLAGAN TASVIR";
  const caption = $("image-source");
  caption.replaceChildren();
  if (example) {
    caption.append(
      document.createTextNode(
        example.caption || "Namuna — datasetdagi haqiqiy tasvir.",
      ),
    );
    if (example.source_url && /^https?:\/\//.test(example.source_url)) {
      caption.append(document.createTextNode(" "));
      const link = el("a", "", "Manba");
      link.href = example.source_url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      caption.append(link);
    }
    if (example.license_url && /^https?:\/\//.test(example.license_url)) {
      caption.append(document.createTextNode(" · "));
      const link = el("a", "", example.license || "Litsenziya");
      link.href = example.license_url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      caption.append(link);
    }
    caption.hidden = false;
  } else caption.hidden = true;
  document
    .querySelectorAll(".example-card")
    .forEach((node) =>
      node.classList.toggle("selected", node.dataset.id === example?.id),
    );
  runtime("Tasvir tayyor");
  render();
  updateActions();
  updateModelUi();
  announce(`${name} yuklandi. Tahlilni boshlashingiz mumkin.`);
}

async function loadExample(example) {
  if (state.busy) return;
  const request = ++state.requestedImage;
  try {
    runtime("Namuna yuklanmoqda…", "busy");
    const response = await fetch(localUrl(example.src));
    if (!response.ok)
      throw new Error(`Namuna yuklanmadi (HTTP ${response.status}).`);
    const blob = await response.blob();
    if (request !== state.requestedImage) return;
    await loadImage(blob, example.label || example.id, example, request);
  } catch (error) {
    notice(`Namunani ochib bo‘lmadi: ${error.message}`);
    runtime("Namuna yuklanmadi", "error");
  }
}

function splitLabel(split) {
  return (
    {
      train: "TRAIN NAMUNASI",
      validation: "VALIDATION",
      val: "VALIDATION",
      test: "TEST NAMUNASI",
      new: "AJRATILGAN NAMUNA",
      external: "TASHQI NAMUNA",
      illustration: "MAQOLA TASVIRI",
    }[split] || "DATASET NAMUNASI"
  );
}

function installExamples(data) {
  const examples = Array.isArray(data) ? data : data.examples;
  if (!Array.isArray(examples)) throw new Error("Namuna ro‘yxati noto‘g‘ri.");
  state.examples = examples;
  const container = $("example-grid");
  container.replaceChildren();
  if (!examples.length) {
    container.append(
      el(
        "p",
        "examples-empty",
        "Hozir namuna mavjud emas. O‘zingizning kern tasviringizni yuklashingiz mumkin.",
      ),
    );
    return;
  }
  examples.slice(0, 10).forEach((example, index) => {
    const button = el("button", "example-card");
    button.type = "button";
    button.dataset.id = example.id;
    button.setAttribute(
      "aria-label",
      `${example.label || `Namuna ${index + 1}`} tasvirini tanlash`,
    );
    const image = document.createElement("img");
    image.src = localUrl(example.src);
    image.alt = "";
    image.loading = "lazy";
    image.width = 44;
    image.height = 44;
    const text = el("div");
    text.append(
      el(
        "strong",
        "",
        example.label || `Namuna ${String(index + 1).padStart(2, "0")}`,
      ),
      el("span", "", splitLabel(example.split)),
    );
    button.append(image, text, icon("chevron"));
    button.addEventListener("click", () => loadExample(example));
    container.append(button);
  });
  if (data.note) $("example-note").textContent = data.note;
  loadExample(examples[0]);
}

function preprocessImage(model) {
  const width = Number(model.width || state.spec.input.width);
  const height = Number(model.height || state.spec.input.height);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  // The browser's bilinear/area resize can differ slightly from Pillow. The demo
  // stretches to the documented model size; it does not silently crop the image.
  ctx.drawImage(state.image.bitmap, 0, 0, width, height);
  const rgba = ctx.getImageData(0, 0, width, height).data;
  const plane = width * height;
  const rgb = new Float32Array(plane * 3);
  for (let i = 0; i < plane; i += 1) {
    // Composite transparent image pixels onto white, matching RGB image loading.
    const alpha = rgba[i * 4 + 3] / 255;
    rgb[i] = (rgba[i * 4] * alpha + 255 * (1 - alpha)) / 255;
    rgb[plane + i] = (rgba[i * 4 + 1] * alpha + 255 * (1 - alpha)) / 255;
    rgb[2 * plane + i] = (rgba[i * 4 + 2] * alpha + 255 * (1 - alpha)) / 255;
  }
  return { data: rgb, dims: [1, 3, height, width] };
}

function getWorker() {
  if (state.worker) return state.worker;
  state.worker = new Worker(localUrl("inference-worker.js"));
  return state.worker;
}

function runOne(model) {
  return new Promise((resolve, reject) => {
    const worker = getWorker();
    const job = ++state.job;
    const input = preprocessImage(model);
    const onMessage = ({ data }) => {
      if (data.job !== job) return;
      if (data.type === "progress") {
        $("busy-title").textContent =
          data.phase === "inference"
            ? `${model.name} hisoblamoqda…`
            : `${model.name} yuklanmoqda…`;
        $("busy-detail").textContent =
          data.message || "Model qurilmangizda ishga tushirilmoqda.";
        if (finite(data.percent)) $("load-progress").value = data.percent;
        else $("load-progress").removeAttribute("value");
      } else if (data.type === "result") {
        cleanup();
        resolve({
          probs: new Float32Array(data.probabilities),
          width: data.width,
          height: data.height,
          inferenceMs: data.inference_ms,
        });
      } else if (data.type === "error") {
        cleanup();
        reject(new Error(data.message));
      }
    };
    const onError = (event) => {
      cleanup();
      reject(new Error(event.message || "Hisoblash muhiti ishga tushmadi."));
    };
    function cleanup() {
      worker.removeEventListener("message", onMessage);
      worker.removeEventListener("error", onError);
      state.cancelPending = null;
    }
    state.cancelPending = () => {
      cleanup();
      reject(new Error("Tahlil bekor qilindi."));
    };
    worker.addEventListener("message", onMessage);
    worker.addEventListener("error", onError);
    worker.postMessage(
      {
        type: "run",
        job,
        model: { ...model, url: localUrl(model.url) },
        dims: input.dims,
        data: input.data.buffer,
      },
      [input.data.buffer],
    );
  });
}

async function analyze() {
  if (!state.image || !state.spec || state.busy) return;
  clearNotice();
  const generation = state.generation;
  const models =
    state.view === "compare" ? state.spec.models.slice(0, 2) : [currentModel()];
  setBusy(true, "Tahlil boshlanmoqda…", "Tasvir qurilmangizdan chiqmaydi.");
  try {
    for (const model of models) {
      if (state.results.has(model.id)) continue;
      const result = await runOne(model);
      if (generation !== state.generation || !state.busy) return;
      if (result.probs.length !== result.width * result.height)
        throw new Error("Model chiqish o‘lchami mos emas.");
      state.results.set(model.id, result);
    }
    setBusy(false);
    runtime("Tahlil yakunlandi", "ready");
    render();
    updateModelUi();
    updateActions();
    announce(
      "Segmentatsiya tayyor. Niqobni ko‘rishingiz yoki PNG ko‘rinishida yuklab olishingiz mumkin.",
    );
  } catch (error) {
    if (!state.busy) return;
    setBusy(false);
    killWorker();
    runtime("Tahlil bajarilmadi", "error");
    notice(
      `Tahlilni bajarib bo‘lmadi. ${error.message} Tasvir va model fayli mosligini tekshirib, qayta urinib ko‘ring.`,
    );
    render();
  }
}

function makeMask(result, mode = "overlay", color = [104, 223, 189]) {
  const canvas = document.createElement("canvas");
  canvas.width = result.width;
  canvas.height = result.height;
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(result.width, result.height);
  let positive = 0;
  for (let i = 0; i < result.probs.length; i += 1) {
    const mask = result.probs[i] >= state.threshold;
    if (mask) positive += 1;
    if (mode === "binary") {
      image.data[i * 4] =
        image.data[i * 4 + 1] =
        image.data[i * 4 + 2] =
          mask ? 255 : 0;
      image.data[i * 4 + 3] = 255;
    } else {
      image.data[i * 4] = color[0];
      image.data[i * 4 + 1] = color[1];
      image.data[i * 4 + 2] = color[2];
      image.data[i * 4 + 3] = mask ? Math.round(state.opacity * 255) : 0;
    }
  }
  ctx.putImageData(image, 0, 0);
  return { canvas, positive };
}

function render() {
  const hasImage = Boolean(state.image);
  $("empty-state").hidden = hasImage;
  $("canvas-wrap").hidden = !hasImage;
  $("canvas-heading").hidden = !hasImage;
  $("comparison-labels").hidden = true;
  $("compare-divider").hidden = true;
  $("compare-slider").hidden = true;
  $("stage-message").hidden = true;
  $("canvas-legend").hidden = true;
  $("coverage-value").textContent = "—";
  $("inference-value").textContent = "—";
  if (!hasImage) return;
  const result = state.results.get(state.modelId);
  const canvas = $("result-canvas");
  const scale = Math.min(
    1,
    1200 / Math.max(state.image.width, state.image.height),
  );
  canvas.width = Math.max(1, Math.round(state.image.width * scale));
  canvas.height = Math.max(1, Math.round(state.image.height * scale));
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(state.image.bitmap, 0, 0, canvas.width, canvas.height);
  $("preview-label").textContent = "ASL TASVIR";
  if (result) {
    const mask = makeMask(result, state.view === "mask" ? "binary" : "overlay");
    $("coverage-value").textContent = format.percent(
      mask.positive / result.probs.length,
    );
    $("inference-value").textContent =
      result.inferenceMs >= 1000
        ? `${(result.inferenceMs / 1000).toFixed(2)} s`
        : `${result.inferenceMs.toFixed(0)} ms`;
    if (state.view === "mask") {
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(mask.canvas, 0, 0, canvas.width, canvas.height);
      $("preview-label").textContent =
        `BINAR NIQOB · ${currentModel()?.letter || ""}`;
    } else if (state.view !== "original") {
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(mask.canvas, 0, 0, canvas.width, canvas.height);
      $("preview-label").textContent =
        `USTMA-UST · ${currentModel()?.letter || ""}`;
      $("canvas-legend").hidden = false;
    }
  }
  if (state.view === "compare") {
    const [modelA, modelB] = state.spec.models;
    const a = state.results.get(modelA?.id),
      b = state.results.get(modelB?.id);
    if (a && b) {
      ctx.imageSmoothingEnabled = true;
      ctx.fillStyle = "#fff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(state.image.bitmap, 0, 0, canvas.width, canvas.height);
      const maskA = makeMask(a, "overlay", [104, 223, 189]);
      const maskB = makeMask(b, "overlay", [182, 152, 237]);
      const x = Math.round(canvas.width * state.split);
      ctx.imageSmoothingEnabled = false;
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, x, canvas.height);
      ctx.clip();
      ctx.drawImage(maskA.canvas, 0, 0, canvas.width, canvas.height);
      ctx.restore();
      ctx.save();
      ctx.beginPath();
      ctx.rect(x, 0, canvas.width - x, canvas.height);
      ctx.clip();
      ctx.drawImage(maskB.canvas, 0, 0, canvas.width, canvas.height);
      ctx.restore();
      $("comparison-labels").hidden = false;
      $("compare-divider").hidden = false;
      $("compare-slider").hidden = false;
      $("compare-label-a").textContent = modelA.name;
      $("compare-label-b").textContent = modelB.name;
      $("compare-divider").style.left = `${state.split * 100}%`;
      $("preview-label").textContent = "A / B TAQQOSLASH";
      $("canvas-legend").hidden = true;
    } else {
      $("stage-message").textContent =
        "A va B natijalari uchun «Ikki modelni taqqoslash» tugmasini bosing.";
      $("stage-message").hidden = false;
    }
  }
}

function setView(view) {
  state.view = view;
  document.querySelectorAll(".view-tab").forEach((tab) => {
    const active = tab.dataset.view === view;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
  });
  render();
  updateActions();
}

async function downloadMask() {
  const result = state.results.get(state.modelId);
  if (!result || !state.image) return;
  const mask = makeMask(result, "binary").canvas;
  const canvas = document.createElement("canvas");
  canvas.width = state.image.width;
  canvas.height = state.image.height;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(mask, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise((resolve) =>
    canvas.toBlob(resolve, "image/png"),
  );
  if (!blob) {
    notice(
      "PNG faylini yaratib bo‘lmadi. Kichikroq tasvirda qayta urinib ko‘ring.",
    );
    return;
  }
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  const name =
    state.image.name
      .replace(/\.[^.]+$/, "")
      .replace(/[^\p{L}\p{N}_-]/gu, "_")
      .slice(0, 60) || "kern";
  anchor.download = `${name}_${state.modelId}_t${state.threshold.toFixed(2)}_mask.png`;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
  announce("Binar niqob PNG fayli yuklab olindi.");
}

function metricModels() {
  if (!state.metrics) return [];
  const models = state.metrics.models;
  if (Array.isArray(models)) return models;
  if (models && typeof models === "object")
    return Object.entries(models).map(([id, value]) => ({ id, ...value }));
  return [];
}

function installMetrics(data) {
  state.metrics = data;
  const dataset = data.dataset || {};
  $("dataset-name").textContent = dataset.name || "Loyiha dataseti";
  $("train-count").textContent = format.count(
    dataset.train ?? dataset.splits?.train,
  );
  $("val-count").textContent = format.count(
    dataset.validation ?? dataset.splits?.validation ?? dataset.splits?.val,
  );
  $("test-count").textContent = format.count(
    dataset.test ?? dataset.splits?.test,
  );
  const counts = [
    dataset.train ?? dataset.splits?.train,
    dataset.validation ?? dataset.splits?.validation ?? dataset.splits?.val,
    dataset.test ?? dataset.splits?.test,
  ].map(Number);
  const total = counts.reduce((a, b) => a + b, 0);
  if (total > 0)
    ["train-bar", "val-bar", "test-bar"].forEach((id, i) => {
      $(id).style.width = `${(counts[i] / total) * 100}%`;
    });
  const body = $("metrics-body");
  body.replaceChildren();
  const models = metricModels();
  if (!models.length)
    throw new Error("Tajriba modellarining natijalari topilmadi.");
  models.forEach((model) => {
    const selected = model.id === data.selected_model;
    const row = el("tr", selected ? "selected-row" : "");
    const titleCell = el("td");
    const title = el(
      "strong",
      "",
      model.name || modelById(model.id)?.name || model.id,
    );
    titleCell.append(title);
    if (selected) titleCell.append(el("span", "selected-badge", "VAL TANLOVI"));
    titleCell.append(
      el(
        "small",
        "",
        finite(model.best_epoch)
          ? `Eng yaxshi epoch: ${model.best_epoch}`
          : model.id,
      ),
    );
    row.append(titleCell);
    const test = model.test || model.test_metrics || model;
    ["dice", "iou", "precision", "recall"].forEach((key) =>
      row.append(
        el(
          "td",
          key === "dice" ? "metric-dice" : "",
          format.percent(test[key], 2),
        ),
      ),
    );
    row.append(
      el("td", "", format.count(model.parameters)),
      el("td", "", format.seconds(model.train_time_seconds)),
    );
    body.append(row);
  });
  const evalNote = [];
  if (data.evaluation?.aggregation)
    evalNote.push(`Baholash: ${data.evaluation.aggregation}.`);
  if (finite(data.evaluation?.threshold))
    evalNote.push(
      `Niqob chegarasi: ${Number(data.evaluation.threshold).toFixed(2)}.`,
    );
  if (data.evaluation?.note) evalNote.push(data.evaluation.note);
  evalNote.push(
    "Dice va IoU — etalon niqob bilan moslik; bu yangi tasvirdagi kafolatlangan aniqlik emas.",
  );
  $("evaluation-note").textContent = evalNote.join(" ");
  const chosen = models.find((model) => model.id === data.selected_model);
  $("selection-note").textContent = chosen
    ? `${chosen.name || chosen.id} modeli ${data.selection_basis || "validation natijalari"} asosida tanlangan.`
    : "Model tanlovi test ko‘rsatkichlariga asoslanmaydi.";
  if (dataset.note)
    $("method-notes").append(el("p", "method-note", dataset.note));
  (data.notes || []).forEach((note) =>
    $("method-notes").append(el("p", "method-note", note)),
  );
  const secondary = $("results-secondary");
  secondary.replaceChildren();
  models.forEach((model) => {
    const card = el("div", "secondary-card");
    card.append(el("h4", "", model.name || model.id));
    const list = el("dl");
    for (const [label, value] of [
      [
        "Model hajmi",
        finite(model.model_size_mb)
          ? `${Number(model.model_size_mb).toFixed(2)} MB`
          : "—",
      ],
      [
        "CPU inferens · median",
        finite(model.inference_ms)
          ? `${Number(model.inference_ms).toFixed(1)} ms`
          : "—",
      ],
      ["Validation Dice", format.percent(model.validation?.dice, 2)],
    ]) {
      const item = el("div");
      if (label.startsWith("CPU"))
        item.title =
          "PyTorch CPU forward-pass: batch 1, 4 CPU oqimi, 10 qizdirish va 100 o‘lchov medianasi. Brauzer tezligi alohida o‘lchanadi.";
      item.append(el("dt", "", label), el("dd", "", value));
      list.append(item);
    }
    card.append(list);
    secondary.append(card);
  });
  secondary.hidden = false;
  updateModelUi();
}

function wireEvents() {
  $("upload-button").addEventListener("click", () => $("file-input").click());
  $("file-input").addEventListener("change", async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      await loadImage(file, file.name);
    } catch (error) {
      notice(error.message);
    }
  });
  const drop = $("drop-zone");
  ["dragenter", "dragover"].forEach((type) =>
    drop.addEventListener(type, (event) => {
      event.preventDefault();
      if (!state.busy) drop.classList.add("dragover");
    }),
  );
  ["dragleave", "drop"].forEach((type) =>
    drop.addEventListener(type, (event) => {
      event.preventDefault();
      drop.classList.remove("dragover");
    }),
  );
  drop.addEventListener("drop", async (event) => {
    if (state.busy) return;
    const file = event.dataTransfer?.files?.[0];
    if (!file) return;
    try {
      await loadImage(file, file.name);
    } catch (error) {
      notice(error.message);
    }
  });
  $("clear-image").addEventListener("click", clearImage);
  $("close-notice").addEventListener("click", clearNotice);
  $("analyze-button").addEventListener("click", analyze);
  $("cancel-button").addEventListener("click", cancelAnalysis);
  $("threshold").addEventListener("input", (event) => {
    state.threshold = Number(event.target.value);
    $("threshold-output").textContent = state.threshold.toFixed(2);
    render();
  });
  $("opacity").addEventListener("input", (event) => {
    state.opacity = Number(event.target.value) / 100;
    $("opacity-output").textContent = `${event.target.value}%`;
    render();
  });
  $("compare-slider").addEventListener("input", (event) => {
    state.split = Number(event.target.value) / 100;
    render();
  });
  $("download-mask").addEventListener("click", downloadMask);
  const tabs = [...document.querySelectorAll(".view-tab")];
  tabs.forEach((tab, index) => {
    tab.tabIndex = tab.classList.contains("active") ? 0 : -1;
    tab.addEventListener("click", () => setView(tab.dataset.view));
    tab.addEventListener("keydown", (event) => {
      let target;
      if (event.key === "ArrowRight") target = (index + 1) % tabs.length;
      else if (event.key === "ArrowLeft")
        target = (index + tabs.length - 1) % tabs.length;
      else if (event.key === "Home") target = 0;
      else if (event.key === "End") target = tabs.length - 1;
      if (target !== undefined) {
        event.preventDefault();
        setView(tabs[target].dataset.view);
        tabs[target].focus();
      }
    });
  });
  $("fullscreen-button").addEventListener("click", async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await $("canvas-stage").requestFullscreen();
    } catch {
      notice(
        "Bu brauzerda to‘liq ekran mavjud emas. Brauzer kattalashtirish funksiyasidan foydalanishingiz mumkin.",
      );
    }
  });
  const sections = ["workspace", "results", "method"].map($);
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries)
          if (entry.isIntersecting)
            document
              .querySelectorAll(".nav-link")
              .forEach((link) =>
                link.classList.toggle(
                  "active",
                  link.hash === `#${entry.target.id}`,
                ),
              );
      },
      { rootMargin: "-20% 0px -65% 0px" },
    );
    sections.forEach((section) => observer.observe(section));
  }
}

async function init() {
  wireEvents();
  const responses = await Promise.allSettled([
    getJson("data/model-spec.json"),
    getJson("data/metrics.json"),
    getJson("data/examples.json"),
  ]);
  const [spec, metrics, examples] = responses;
  if (spec.status === "fulfilled") {
    try {
      installModels(spec.value);
    } catch (error) {
      notice(error.message);
      runtime("Model sozlamasi xato", "error");
    }
  } else {
    notice(
      "Model tavsifi yuklanmadi. Sahifani yangilang yoki loyiha fayllarini tekshiring.",
    );
    runtime("Model tavsifi yo‘q", "error");
  }
  if (metrics.status === "fulfilled") {
    try {
      installMetrics(metrics.value);
    } catch {
      $("metrics-body").replaceChildren();
      const row = el("tr");
      const cell = el(
        "td",
        "table-empty",
        "Tajriba natijalari hali mavjud emas. Tasdiqlanmagan ko‘rsatkichlar kiritilmagan.",
      );
      cell.colSpan = 7;
      row.append(cell);
      $("metrics-body").append(row);
    }
  } else {
    $("dataset-name").textContent = "Dataset tavsifi yuklanmadi";
    const row = el("tr");
    const cell = el(
      "td",
      "table-empty",
      "Tajriba natijalari yuklanmadi. Tasdiqlanmagan ko‘rsatkichlar ko‘rsatilmaydi.",
    );
    cell.colSpan = 7;
    row.append(cell);
    $("metrics-body").replaceChildren(row);
  }
  if (examples.status === "fulfilled") {
    try {
      installExamples(examples.value);
    } catch {
      $("example-grid").replaceChildren(
        el(
          "p",
          "examples-empty",
          "Namuna ro‘yxati noto‘g‘ri. O‘zingizning tasviringizni yuklang.",
        ),
      );
    }
  } else
    $("example-grid").replaceChildren(
      el(
        "p",
        "examples-empty",
        "Namuna tasvirlari yuklanmadi. O‘zingizning kern tasviringizni tanlashingiz mumkin.",
      ),
    );
  updateActions();
}

init();
