import { loadMicroPython } from "./micropython-loader.mjs";

let handle;
let python;
let slices = 0;
let longestSlice = 0;
let queue = Promise.resolve();

function step(message) {
  const started = performance.now();
  const result = handle(JSON.stringify(message));
  longestSlice = Math.max(longestSlice, performance.now() - started);
  slices++;
  return result;
}

self.addEventListener("message", ({ data }) => {
  queue = queue
    .then(async () => {
      if (data.op === "initialize") {
        python = await loadMicroPython();
        for (const [name, source] of data.files) {
          const path = `/${name.replace(/^\.\//, "")}`;
          python.FS.mkdirTree(path.slice(0, path.lastIndexOf("/")) || "/");
          python.FS.writeFile(path, source);
        }
        python.runPython(
          "import sys; sys.path.insert(0, '/')\nfrom gemulator.ai.browser import RootWorker\n_root = RootWorker()\n_root_handle = _root.handle",
        );
        handle = python.globals.get("_root_handle");
        self.postMessage({ id: data.id, body: { ready: true } });
      } else {
        if (data.op === "begin") {
          slices = 0;
          longestSlice = 0;
        }
        const cooperative = data.op === "roots" || data.op === "batch";
        let raw = cooperative
          ? step({ ...data, cooperative: true })
          : handle(JSON.stringify(data));
        // Each call actually unwinds Python into JavaScript. The port can now
        // collect temporary search objects, retaining all unfinished generators.
        while (raw == null) raw = step({ op: "resume" });
        const body = JSON.parse(raw);
        if (data.op === "finish")
          Object.assign(body, {
            memory_bytes: python._module.HEAPU8.byteLength,
            search_slices: slices,
            max_slice_ms: longestSlice,
          });
        self.postMessage({ id: data.id, body });
      }
    })
    .catch((error) => {
      self.postMessage({ id: data.id, error: String(error) });
    });
});
