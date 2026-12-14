/* ONNX execution lives in a dedicated Worker, keeping the controls responsive. */
let runtimeReady = false;
const sessions = new Map();

function emit(job, payload) {
  self.postMessage({ job, ...payload });
}

async function ensureRuntime(job) {
  if (runtimeReady) return;
  emit(job, {
    type: "progress",
    phase: "runtime",
    message: "Hisoblash muhiti yuklanmoqda.",
  });
  const vendor = new URL("vendor/", self.location.href).href;
  try {
    importScripts(`${vendor}ort.wasm.min.js`);
  } catch {
    throw new Error(
      "ONNX hisoblash kutubxonasi yuklanmadi. vendor/ fayllari serverda mavjudligini tekshiring.",
    );
  }
  self.ort.env.wasm.wasmPaths = vendor;
  self.ort.env.wasm.numThreads = 1;
  self.ort.env.wasm.proxy = false;
  self.ort.env.logLevel = "warning";
  runtimeReady = true;
}

async function readModel(url, job) {
  const response = await fetch(url);
  if (!response.ok)
    throw new Error(
      `Model fayli mavjud emas yoki yuklanmadi (HTTP ${response.status}).`,
    );
  if ((response.headers.get("content-type") || "").includes("text/html"))
    throw new Error(
      "ONNX fayli o‘rniga sahifa qaytdi. Model manzili noto‘g‘ri.",
    );
  const total = Number(response.headers.get("content-length"));
  if (!response.body) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    const mb = (received / 1024 / 1024).toFixed(1);
    emit(job, {
      type: "progress",
      phase: "download",
      percent: total > 0 ? Math.min(100, (received / total) * 100) : undefined,
      message: `${mb} MB yuklandi. Keyingi tahlilda model qayta yuklanmaydi.`,
    });
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  if (bytes.byteLength < 128) throw new Error("Model fayli to‘liq emas.");
  return bytes;
}

async function getSession(model, job) {
  if (sessions.has(model.url)) return sessions.get(model.url);
  const bytes = await readModel(model.url, job);
  emit(job, {
    type: "progress",
    phase: "session",
    message: "Model qurilmangizda tayyorlanmoqda.",
  });
  const session = await self.ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  sessions.set(model.url, session);
  return session;
}

self.onmessage = async ({ data: message }) => {
  if (message.type !== "run") return;
  const { job, model, dims, data } = message;
  try {
    await ensureRuntime(job);
    const session = await getSession(model, job);
    const inputName = model.input_name || session.inputNames[0];
    const outputName = model.output_name || session.outputNames[0];
    if (!session.inputNames.includes(inputName))
      throw new Error(`Model kirish nomi mos emas: ${inputName}`);
    if (!session.outputNames.includes(outputName))
      throw new Error(`Model chiqish nomi mos emas: ${outputName}`);
    emit(job, {
      type: "progress",
      phase: "inference",
      message: "Har bir piksel uchun yoriq ehtimoli hisoblanmoqda.",
    });
    const tensor = new self.ort.Tensor("float32", new Float32Array(data), dims);
    const start = performance.now();
    const outputs = await session.run({ [inputName]: tensor });
    const inferenceMs = performance.now() - start;
    const output = outputs[outputName];
    const [batch, channels, height, width] = output.dims;
    if (output.dims.length !== 4 || batch !== 1 || channels !== 1)
      throw new Error("Model chiqishi [1,1,H,W] formatida bo‘lishi kerak.");
    const raw = output.data;
    const probabilities = new Float32Array(raw.length);
    for (let i = 0; i < raw.length; i += 1) {
      const value = Number(raw[i]);
      if (!Number.isFinite(value))
        throw new Error("Model chiqishida son bo‘lmagan qiymat bor.");
      probabilities[i] =
        model.output_type === "probabilities"
          ? Math.max(0, Math.min(1, value))
          : 1 / (1 + Math.exp(-value));
    }
    tensor.dispose();
    Object.values(outputs).forEach((value) => value.dispose());
    self.postMessage(
      {
        type: "result",
        job,
        width,
        height,
        inference_ms: inferenceMs,
        probabilities: probabilities.buffer,
      },
      [probabilities.buffer],
    );
  } catch (error) {
    emit(job, { type: "error", message: error?.message || String(error) });
  }
};
