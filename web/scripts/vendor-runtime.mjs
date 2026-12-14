import { copyFile, mkdir, stat } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const source = path.join(root, "node_modules", "onnxruntime-web");
const destination = path.join(root, "vendor");
await mkdir(destination, { recursive: true });
for (const name of [
  "ort.wasm.min.js",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
]) {
  await copyFile(path.join(source, "dist", name), path.join(destination, name));
  const size = await stat(path.join(destination, name));
  console.log(`Vendored ${name}: ${(size.size / 1024 / 1024).toFixed(2)} MB`);
}
for (const name of [
  "ONNX-RUNTIME-LICENSE.txt",
  "ONNX-RUNTIME-THIRD-PARTY-NOTICES.txt",
]) {
  await copyFile(path.join(root, "scripts", name), path.join(destination, name));
}
