import { loadMicroPython as load } from "./vendor/micropython/micropython.mjs";
import { createPredictor, loadSimd } from "./inference.mjs";
import { createFeatures } from "./features.mjs";

let predict;
async function preparePredictor() {
  const [weights, simd] = await Promise.all([fetch(new URL("./model.bin.gz", import.meta.url)), loadSimd()]);
  if (!weights.ok) throw new Error("无法加载 AI 模型权重。");
  let buffer = await weights.arrayBuffer();
  const header = new Uint8Array(buffer, 0, Math.min(buffer.byteLength, 2));
  // Also accept hosts that already decoded the gzip via Content-Encoding.
  if (header[0] === 0x1f && header[1] === 0x8b) {
    const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream("gzip"));
    buffer = await new Response(stream).arrayBuffer();
  }
  predict = createPredictor(buffer, simd);
}

let features;
globalThis.gemulatorPredictBatch = (requests, entities, tables) => {
  if (tables) features = createFeatures(JSON.parse(tables));
  if (!features) throw new Error("Missing inference feature tables");
  return "[" + predict.batch(requests.split("\n"), entities.split("\n"), features).join(",") + "]";
};

export async function loadMicroPython(options) {
  if (new URL(import.meta.url).searchParams.has("inference") && !predict) await preparePredictor();
  return load({
    ...options,
    heapsize: 128 * 1024 * 1024,
    url: new URL("./vendor/micropython/micropython.wasm", import.meta.url).href,
  });
}
