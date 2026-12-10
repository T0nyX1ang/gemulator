export const checkmateWorkerLimit = Math.max(1, Math.floor((navigator.hardwareConcurrency || 1) * 0.75));

export function createCheckmatePool(spawn, rpc) {
  const workers = [];
  let queue = Promise.resolve();

  async function evaluate(work, signal, report, timeout) {
    signal.throwIfAborted();
    if (report.timed_out) return report;
    const { attacker, depth, decisive, pools, positions, batches, ignore_defender_blind } = work;
    const jobs = Math.min(work.jobs, checkmateWorkerLimit);
    report.jobs = jobs;
    const running = new Map();
    let nextBatch = 0;
    let done = false;
    let finishEarly;
    let onAbort;
    const early = new Promise((resolve) => { finishEarly = resolve; });
    const interrupted = new Promise((_, reject) => { onAbort = () => reject(signal.reason); });

    async function consume(index) {
      while (!done && !report.timed_out && nextBatch < batches.length) {
        const plans = batches[nextBatch++];
        const used = {};
        for (const [, position] of plans) used[position] = positions[position];
        const slot = workers[index] || (workers[index] = spawn());
        running.set(index, slot);
        const worker = await slot;
        if (done || report.timed_out) return;
        let response = await rpc(worker, {
          op: "checkmate-batch", attacker, depth, decisive, pools, positions: used, plans, ignore_defender_blind,
        });
        while (response.paused && !done && !report.timed_out) {
          response = await rpc(worker, { op: "resume-checkmate" });
        }
        if (done || report.timed_out) return;
        running.delete(index);
        report.nodes += response.nodes;
        report.results.push(...response.results);
        if (decisive && response.results.some(([, verdict]) => verdict === decisive)) {
          done = true;
          finishEarly();
        }
      }
    }

    signal.addEventListener("abort", onAbort, { once: true });
    try {
      const pending = Promise.all(Array.from({ length: jobs }, (_, index) => consume(index)));
      await Promise.race(timeout ? [pending, early, interrupted, timeout] : [pending, early, interrupted]);
      return report;
    } catch (error) {
      signal.throwIfAborted();
      console.warn("Parallel checkmate search fell back to serial search", error);
      return null;
    } finally {
      signal.removeEventListener("abort", onAbort);
      done = true;
      const terminated = [];
      for (const [index, slot] of running) {
        workers[index] = null;
        terminated.push(slot.then((worker) => worker.terminate(), () => {}));
      }
      await Promise.all(terminated);
    }
  }

  return (work, signal) => {
    // Live play and replay share the same worker limit, including while cancelling.
    const report = { nodes: 0, results: [], jobs: 1, timed_out: false };
    let timer;
    const timeout = work.remaining_ms == null ? null : new Promise((resolve) => {
      timer = setTimeout(() => {
        report.timed_out = true;
        resolve(report);
      }, work.remaining_ms);
    });
    const result = queue.then(() => evaluate(work, signal, report, timeout));
    queue = result.catch(() => {});
    // Deliver the partial report on time even if a worker is still starting.
    return timeout ? Promise.race([result, timeout]).finally(() => clearTimeout(timer)) : result;
  };
}
