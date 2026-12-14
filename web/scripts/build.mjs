import { readFile, stat, mkdir, rm, cp, readdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const out = path.join(root, "dist");
const allowMissing = process.argv.includes("--allow-missing");
const errors = [];

async function required(relative, minimum = 1) {
  try {
    const value = await stat(path.join(root, relative));
    if (!value.isFile() || value.size < minimum)
      throw new Error("empty or not a file");
  } catch {
    errors.push(`Missing or empty: ${relative}`);
  }
}
async function json(relative) {
  try {
    return JSON.parse(await readFile(path.join(root, relative), "utf8"));
  } catch {
    errors.push(`Invalid or missing JSON: ${relative}`);
    return null;
  }
}

const spec = await json("data/model-spec.json");
const metrics = await json("data/metrics.json");
const examplesFile = await json("data/examples.json");
for (const filename of [
  "index.html",
  "styles.css",
  "app.js",
  "inference-worker.js",
  "favicon.svg",
  "vendor/ort.wasm.min.js",
  "vendor/ort-wasm-simd-threaded.mjs",
  "vendor/ort-wasm-simd-threaded.wasm",
])
  await required(filename);
for (const model of spec?.models || []) {
  await required(model.url.replace(/^\.\//, ""), 128);
  if (model.provisional)
    errors.push(
      `${model.id} is a provisional QA checkpoint, not a final model.`,
    );
}
const examples = Array.isArray(examplesFile)
  ? examplesFile
  : examplesFile?.examples || [];
for (const example of examples) {
  await required(example.src.replace(/^\.\//, ""));
  if (example.mask) await required(example.mask.replace(/^\.\//, ""));
}
const metricModels = Array.isArray(metrics?.models)
  ? metrics.models
  : Object.values(metrics?.models || {});
if (metricModels.length < 2)
  errors.push("Two evaluated models are required for the final demo.");
for (const model of metricModels) {
  for (const key of ["dice", "iou", "precision", "recall"]) {
    const value = model.test?.[key] ?? model.test_metrics?.[key];
    if (
      typeof value !== "number" ||
      !Number.isFinite(value) ||
      value < 0 ||
      value > 1
    )
      errors.push(
        `Missing measured test ${key} for ${model.id || model.name}.`,
      );
  }
}
if (
  !examples.length &&
  !(examplesFile?.upload_only === true && examplesFile?.reason)
)
  errors.push(
    "At least one real, sourced example is required, or an explicit upload_only reason.",
  );
if (errors.length && !allowMissing)
  throw new Error(`Deployment validation failed:\n${errors.join("\n")}`);
if (errors.length) console.warn(`Preview build only:\n${errors.join("\n")}`);

await rm(out, { recursive: true, force: true });
await mkdir(out, { recursive: true });
for (const filename of [
  "index.html",
  "styles.css",
  "app.js",
  "inference-worker.js",
  "favicon.svg",
  "_headers",
]) {
  try {
    await cp(path.join(root, filename), path.join(out, filename));
  } catch (error) {
    if (filename !== "_headers") throw error;
  }
}
for (const directory of [
  "data",
  "models",
  "examples",
  "vendor",
  "figures",
  "downloads",
]) {
  try {
    await cp(path.join(root, directory), path.join(out, directory), {
      recursive: true,
    });
  } catch (error) {
    if (!["figures", "downloads"].includes(directory)) throw error;
  }
}
let bytes = 0;
let files = 0;
async function sizeOf(directory) {
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const filename = path.join(directory, entry.name);
    if (entry.isDirectory()) await sizeOf(filename);
    else {
      files += 1;
      bytes += (await stat(filename)).size;
    }
  }
}
await sizeOf(out);
console.log(
  `Static build ready: ${files} files, ${(bytes / 1024 / 1024).toFixed(2)} MB → ${out}`,
);
