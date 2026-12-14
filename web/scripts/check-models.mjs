/**
 * Compatibility check only, not an evaluation experiment.
 * Runs the actual exported models in the same WASM backend used by the UI.
 * The deterministic RGB gradient is a runtime fixture, never a dataset sample.
 */
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as ort from "onnxruntime-web/wasm";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const spec = JSON.parse(
  await readFile(path.join(root, "data/model-spec.json"), "utf8"),
);
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = pathToFileURL(
  path.join(root, "vendor") + path.sep,
).href;
const width = spec.input.width;
const height = spec.input.height;
const plane = width * height;
const rgb = new Float32Array(plane * 3);
for (let y = 0; y < height; y += 1) {
  for (let x = 0; x < width; x += 1) {
    const i = y * width + x;
    rgb[i] = x / Math.max(1, width - 1);
    rgb[plane + i] = y / Math.max(1, height - 1);
    rgb[plane * 2 + i] = 0.5;
  }
}
const selected = process.argv.indexOf("--model");
const modelFilter = selected >= 0 ? process.argv[selected + 1] : null;
for (const model of spec.models.filter(
  (model) => !modelFilter || model.id === modelFilter,
)) {
  const bytes = new Uint8Array(await readFile(path.join(root, model.url)));
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  const tensor = new ort.Tensor("float32", rgb, [1, 3, height, width]);
  const outputs = await session.run({ [model.input_name]: tensor });
  const output = outputs[model.output_name];
  if (!output || output.dims.join(",") !== `1,1,${height},${width}`)
    throw new Error(`${model.id}: incompatible output shape.`);
  let min = Infinity;
  let max = -Infinity;
  for (const v of output.data) {
    if (!Number.isFinite(v)) throw new Error(`${model.id}: nonfinite logits.`);
    min = Math.min(min, v);
    max = Math.max(max, v);
  }
  console.log(
    JSON.stringify({
      model: model.id,
      backend: "onnxruntime-web 1.22.0 / WASM",
      status: "passed",
      output_shape: output.dims,
      finite_logits: output.data.length,
      min_logit: min,
      max_logit: max,
      fixture:
        "deterministic RGB gradient; not a performance/accuracy evaluation",
    }),
  );
  tensor.dispose();
  Object.values(outputs).forEach((value) => value.dispose());
  await session.release();
}
