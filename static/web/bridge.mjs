import { MPWorker } from "./vendor/pyscript/core.js";
import { SearchPool } from "./search-pool.mjs";

await customElements.whenDefined("mpy-script");
const runtimeURL = new URL("./micropython-loader.mjs", import.meta.url).href;
const workerURL = new URL("./worker.py", import.meta.url).href;
const configURL = new URL("./pyscript.json", import.meta.url).href;
const storageSuffix = `:${new URL(".", import.meta.url).pathname}:v2`;
const storageKey = `gemulator${storageSuffix}`;
const workers = { turn: null, analysis: null };
const active = { turn: null, analysis: null };
const pendingAnalysis = new Map();
const pool = new SearchPool();
Object.defineProperty(globalThis.Gemulator, "parallel", {
  get: () => pool.status,
});

function stopped() {
  const error = new Error("计算已取消，牌桌已更新。");
  error.status = 409;
  return error;
}

async function spawn() {
  return MPWorker(workerURL, { version: runtimeURL, config: configURL });
}

async function rpc(worker, message) {
  const response = JSON.parse(
    await worker.sync.handle(JSON.stringify(message)),
  );
  if (response.status >= 400) {
    const error = new Error(response.body.detail);
    error.status = response.status;
    throw error;
  }
  return response.body;
}

function cancel(kind, job = active[kind]) {
  if (!job || active[kind] !== job) return;
  active[kind] = null;
  workers[kind] = null;
  job.cancelled = true;
  job.reject(stopped());
  pool.abort(job);
  job.worker?.terminate();
}

async function compute(kind, message, signal) {
  cancel(kind);
  const slot = workers[kind] || (workers[kind] = spawn());
  const job = { worker: null, cancelled: false };
  const interruption = new Promise((_, reject) => {
    job.reject = reject;
  });
  job.interruption = interruption;
  active[kind] = job;
  const onAbort = () => cancel(kind, job);
  signal?.addEventListener("abort", onAbort, { once: true });
  if (signal?.aborted) onAbort();
  const calculation = (async () => {
    const worker = await slot;
    if (job.cancelled) {
      worker.terminate();
      throw stopped();
    }
    job.worker = worker;
    let result = await rpc(worker, {
      ...message,
      parallel_workers: pool.limit,
    });
    while (result.parallel_request) {
      let response;
      try {
        response = await pool.evaluate(result.parallel_request, job);
      } catch (error) {
        if (job.cancelled) throw stopped();
        console.warn(
          "Parallel search unavailable; continuing the complete serial search",
          error,
        );
        response = { error: String(error) };
      }
      if (job.cancelled) throw stopped();
      result = await rpc(worker, { op: "resume-compute", result: response });
    }
    return result;
  })();
  try {
    return await Promise.race([calculation, interruption]);
  } finally {
    signal?.removeEventListener("abort", onAbort);
    if (active[kind] === job) active[kind] = null;
  }
}

let table;
async function persist() {
  try {
    const session = await rpc(table, { op: "export" });
    sessionStorage.setItem(storageKey, JSON.stringify(session));
    return true;
  } catch (error) {
    console.warn("Could not save this browser session", error);
    return false;
  }
}

function readSavedSession() {
  const read = (key) => {
    try {
      const session = JSON.parse(sessionStorage.getItem(key) || "null");
      const incremental = session?.schema === 2 && session.initial &&
        !Array.isArray(session.initial) && typeof session.initial === "object" && Array.isArray(session.actions);
      if (incremental && session.ai_params && typeof session.ai_params === "object")
        return session;
    } catch (_) {
      /* Ignore unrelated or invalid session data. */
    }
    return null;
  };
  const current = read(storageKey);
  if (current) return { key: storageKey, session: current };
  try {
    // Recognize older same-path saves by their envelope, independent of branding.
    for (let index = 0; index < sessionStorage.length; index++) {
      const key = sessionStorage.key(index);
      if (key !== storageKey && key?.endsWith(storageSuffix)) {
        const session = read(key);
        if (session) return { key, session };
      }
    }
  } catch (_) {
    /* Storage can be disabled by the hosting browser. */
  }
  return { key: null, session: null };
}

function queryObject(url) {
  const query = {};
  for (const key of new Set(url.searchParams.keys()))
    query[key] = url.searchParams.getAll(key);
  return query;
}

async function request(url, options = {}) {
  const parsed = new URL(url, location.href);
  const path = parsed.pathname;
  const method = (options.method || "GET").toUpperCase();
  const query = queryObject(parsed);
  const body = options.body ? JSON.parse(options.body) : null;
  if (options.signal?.aborted) throw stopped();
  if (path === "/api/ai-step" && method === "POST") {
    let job;
    try {
      job = await rpc(table, { op: "prepare-ai", body });
      const result = await compute(
        "turn",
        { op: "compute-turn", job },
        options.signal,
      );
      const state = await rpc(table, { op: "complete-ai", id: job.id, result });
      await persist();
      return state;
    } catch (error) {
      if (job)
        await rpc(table, { op: "cancel-ai", id: job.id }).catch(() => {});
      throw error;
    }
  }
  if (path === "/api/replay-analysis" && method === "GET") {
    const job = await rpc(table, { op: "prepare-analysis", query });
    if (job.cached) return job.cached;
    if (pendingAnalysis.has(job.id)) return pendingAnalysis.get(job.id);
    if (job.follower) throw stopped();
    const promise = (async () => {
      try {
        const result = await compute(
          "analysis",
          { op: "compute-analysis", job },
          options.signal,
        );
        return rpc(table, { op: "complete-analysis", id: job.id, result });
      } catch (error) {
        const position = Object.fromEntries(
          Object.entries(query)
            .filter(([key]) => key !== "mode")
            .map(([key, values]) => [
              key,
              key === "step" || key === "viewer" ? Number(values[0]) : values[0],
            ]),
        );
        await rpc(table, {
          op: "request",
          path: "/api/replay-analysis-cancel",
          method: "POST",
          body: position,
        }).catch(() => {});
        throw error;
      } finally {
        pendingAnalysis.delete(job.id);
      }
    })();
    pendingAnalysis.set(job.id, promise);
    return promise;
  }
  const result = await rpc(table, { op: "request", path, method, query, body });
  if (path === "/api/replay-analysis-cancel" && result.cancelled)
    cancel("analysis");
  if (
    path === "/api/new-game" || path === "/api/record/import" ||
    (path === "/api/ai-control" && !result.ai_thinking)
  ) {
    cancel("turn");
    if (path === "/api/new-game" || path === "/api/record/import") cancel("analysis");
  }
  if (method === "POST" && path !== "/api/replay-analysis-cancel")
    await persist();
  return result;
}

try {
  table = await spawn();
  const saved = readSavedSession();
  const initialized = await rpc(table, {
    op: "initialize",
    session: saved.session,
  });
  globalThis.Gemulator.resolveReady({ request });
  globalThis.Gemulator.exportSession = () => rpc(table, { op: "export" });
  globalThis.Gemulator.engine = "micropython";
  if (
    (await persist()) &&
    initialized.restored &&
    saved.key &&
    saved.key !== storageKey
  ) {
    try {
      sessionStorage.removeItem(saved.key);
    } catch (_) {
      /* The new save is already committed. */
    }
  }
} catch (error) {
  console.error(error);
  globalThis.Gemulator.debugError = String(error);
  const message = new Error("游戏引擎加载失败，请刷新重试。");
  globalThis.Gemulator.rejectReady(message);
  const banner = document.querySelector("#connection-banner");
  if (banner) {
    banner.hidden = false;
    banner.textContent = message.message;
  }
}
