import { loadMicroPython as load } from "./vendor/micropython/micropython.mjs";
import { createPredictor } from "./inference.mjs";

let predict;
globalThis.gemulatorPredict = (board, request) => {
  if (!predict) {
    // Loaded on the first inference, in the calculation worker only.
    const weights = new XMLHttpRequest();
    weights.open("GET", new URL("./model.bin", import.meta.url), false);
    weights.responseType = "arraybuffer";
    weights.send();
    if (weights.status !== 200) throw new Error("无法加载 AI 模型权重。");
    predict = createPredictor(weights.response);
  }
  return predict(board, request);
};

export const loadMicroPython = (options) =>
  load({
    ...options,
    heapsize: 128 * 1024 * 1024,
    url: new URL("./vendor/micropython/micropython.wasm", import.meta.url).href,
  });
