import { loadMicroPython as load } from "./vendor/micropython/micropython.mjs";

export const loadMicroPython = (options) =>
  load({
    ...options,
    heapsize: 128 * 1024 * 1024,
    url: new URL("./vendor/micropython/micropython.wasm", import.meta.url).href,
  });
