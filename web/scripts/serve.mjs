import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createReadStream } from "node:fs";
import { stat, realpath } from "node:fs/promises";

const projectRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
);
const args = process.argv.slice(2);
function argument(name, fallback) {
  const equals = args.find((arg) => arg.startsWith(`${name}=`));
  if (equals) return equals.slice(name.length + 1);
  const index = args.indexOf(name);
  return index >= 0 && args[index + 1] && !args[index + 1].startsWith("--")
    ? args[index + 1]
    : fallback;
}
const host = argument("--host", "127.0.0.1");
const port = Number(argument("--port", process.env.PORT || "4173"));
const root = await realpath(path.resolve(projectRoot, argument("--root", ".")));
if (!Number.isInteger(port) || port < 1 || port > 65535)
  throw new Error("Invalid --port value.");
const mime = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
  ".txt": "text/plain; charset=utf-8",
  ".pdf": "application/pdf",
};
function sendError(response, code, text) {
  response.writeHead(code, {
    "Content-Type": "text/plain; charset=utf-8",
    "X-Content-Type-Options": "nosniff",
  });
  response.end(text);
}
function inside(filename) {
  return filename === root || filename.startsWith(root + path.sep);
}

const server = http.createServer(async (request, response) => {
  if (!["GET", "HEAD"].includes(request.method)) {
    sendError(response, 405, "Method not allowed.");
    return;
  }
  try {
    const pathname = decodeURIComponent(
      new URL(request.url, "http://localhost").pathname,
    );
    if (
      pathname.includes("\0") ||
      pathname.split("/").some((part) => part.startsWith("."))
    ) {
      sendError(response, 403, "Forbidden.");
      return;
    }
    let filename = path.resolve(root, "." + pathname);
    if (!inside(filename)) {
      sendError(response, 403, "Forbidden.");
      return;
    }
    let info = await stat(filename);
    if (info.isDirectory()) {
      filename = path.join(filename, "index.html");
      info = await stat(filename);
    }
    filename = await realpath(filename);
    if (!inside(filename) || !info.isFile()) {
      sendError(response, 403, "Forbidden.");
      return;
    }
    const headers = {
      "Content-Type":
        mime[path.extname(filename).toLowerCase()] ||
        "application/octet-stream",
      "Content-Length": info.size,
      "Cache-Control": "no-cache",
      "X-Content-Type-Options": "nosniff",
      "Accept-Ranges": "bytes",
    };
    let start = 0;
    let end = info.size - 1;
    let status = 200;
    if (request.headers.range) {
      const match = /^bytes=(\d*)-(\d*)$/.exec(request.headers.range);
      if (!match || (!match[1] && !match[2])) {
        sendError(response, 416, "Invalid byte range.");
        return;
      }
      if (!match[1]) start = Math.max(0, info.size - Number(match[2]));
      else {
        start = Number(match[1]);
        if (match[2]) end = Math.min(end, Number(match[2]));
      }
      if (start > end || start >= info.size) {
        response.setHeader("Content-Range", `bytes */${info.size}`);
        sendError(response, 416, "Byte range unavailable.");
        return;
      }
      headers["Content-Range"] = `bytes ${start}-${end}/${info.size}`;
      headers["Content-Length"] = end - start + 1;
      status = 206;
    }
    response.writeHead(status, headers);
    if (request.method === "HEAD" || info.size === 0) {
      response.end();
      return;
    }
    const stream = createReadStream(filename, { start, end });
    stream.on("error", () => response.destroy());
    response.on("close", () => stream.destroy());
    stream.pipe(response);
  } catch (error) {
    sendError(
      response,
      error instanceof URIError ? 400 : 404,
      "File not found.",
    );
  }
});

server.on("error", (error) => {
  console.error(`Server failed: ${error.message}`);
  process.exitCode = 1;
});
server.listen(port, host, () =>
  console.log(`CoreFracture Lab ready at http://${host}:${port}`),
);
for (const signal of ["SIGINT", "SIGTERM"])
  process.on(signal, () => server.close(() => process.exit(0)));
