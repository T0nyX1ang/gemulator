const workerURL = new URL("./search-worker.mjs", import.meta.url);
const configURL = new URL("./pyscript.json", import.meta.url);

function resourceOrder(payload, move) {
  const resources = payload.board[10][payload.root][2].slice();
  const add = (row, sign) => {
    if (!row) return;
    let value = 1;
    for (let color = 0; color < resources.length; color++) {
      if (row[0] & (1 << color)) resources[color] += sign * row[value++];
    }
  };
  if (move[0] === 0) add(move[4], 1);
  if (move[0] === 3) add(move[4], -1);
  if (move[0] === 1) add(move[5], -1);
  if (move[0] === 2 && payload.board[7][5]) resources[5]++;
  add(move[6], -1);
  return resources;
}

export function workerBudget(cores) {
  const logical = Number.isFinite(Number(cores))
    ? Math.max(1, Math.floor(Number(cores)))
    : 1;
  return { logical, target: Math.ceil(logical * 0.75) };
}

class Slot {
  constructor(index, files) {
    this.worker = new Worker(workerURL, {
      type: "module",
      name: `gem-search-${index}`,
    });
    this.pending = new Map();
    this.sequence = 0;
    this.dead = false;
    this.policyIDs = new Set();
    this.worker.onmessage = ({ data }) => {
      const pending = this.pending.get(data.id);
      if (!pending) return;
      this.pending.delete(data.id);
      data.error
        ? pending.reject(new Error(data.error))
        : pending.resolve(data.body);
    };
    this.worker.onerror = (event) =>
      this.stop(new Error(event.message || "计算 Worker 加载失败。"));
    this.worker.onmessageerror = () =>
      this.stop(new Error("计算 Worker 消息读取失败。"));
    this.ready = new Promise((resolve, reject) => {
      this.rejectReady = reject;
      files
        .then((files) => this.request({ op: "initialize", files }))
        .then(resolve, reject);
    });
    this.ready.catch(() => {});
  }

  request(message) {
    if (this.dead) return Promise.reject(new Error("计算 Worker 已停止。"));
    const id = ++this.sequence;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      try {
        this.worker.postMessage({ ...message, id });
      } catch (error) {
        this.pending.delete(id);
        reject(error);
      }
    });
  }

  stop(error = new Error("计算已取消。")) {
    this.dead = true;
    this.worker.terminate();
    this.rejectReady?.(error);
    for (const { reject } of this.pending.values()) reject(error);
    this.pending.clear();
  }
}

export class SearchPool {
  constructor(cores = navigator.hardwareConcurrency) {
    Object.assign(this, workerBudget(cores));
    this.capacity = this.target;
    this.slots = [];
    this.files = null;
    this.tail = Promise.resolve();
    this.owner = null;
    this.busy = 0;
    this.peak = 0;
    this.last = null;
    this.assignments = null;
  }

  get limit() {
    return Math.min(this.target, this.capacity);
  }
  get status() {
    return {
      logical_cores: this.logical,
      target_workers: this.target,
      worker_limit: this.limit,
      live_workers: this.slots.filter((slot) => !slot.dead).length,
      busy_workers: this.busy,
      peak_busy_workers: this.peak,
      last: this.last,
    };
  }

  sources() {
    if (!this.files)
      this.files = (async () => {
        const response = await fetch(configURL);
        if (!response.ok) throw new Error("无法读取计算资源清单。");
        const config = await response.json();
        return Promise.all(
          Object.entries(config.files)
            .filter(([, target]) => target.endsWith(".py"))
            .map(async ([url, name]) => {
              const source = await fetch(new URL(url, configURL));
              if (!source.ok) throw new Error(`无法读取 ${name}`);
              return [name, await source.text()];
            }),
        );
      })().catch((error) => {
        this.files = null;
        throw error;
      });
    return this.files;
  }

  abort(owner) {
    if (this.owner !== owner) return;
    for (const slot of this.slots) slot.stop();
    this.slots = [];
    this.assignments = null;
  }

  evaluate(payload, owner) {
    if (payload.tasks.length < 2)
      return Promise.resolve({ error: "Too few independent root tasks" });
    const task = this.tail.then(() => this.run(payload, owner));
    this.tail = task.catch(() => {});
    return Promise.race([task, owner.interruption]);
  }

  async run(payload, owner) {
    if (owner.cancelled) throw new Error("计算已取消。");
    this.owner = owner;
    // When every root would start at once, none has an incumbent to prune
    // against. Split its independent sampled worlds to fill the idle slots.
    const grouped =
      payload.root_pruning &&
      (payload.worlds.length < 2 || payload.moves.length >= this.limit);
    let count = Math.min(
      this.limit,
      grouped ? payload.moves.length : payload.tasks.length,
    );
    try {
      const files = this.sources();
      this.slots = this.slots.filter((slot) => !slot.dead);
      while (this.slots.length < count)
        this.slots.push(new Slot(this.slots.length, files));
      const ready = await Promise.allSettled(
        this.slots.slice(0, count).map((slot) => slot.ready),
      );
      if (owner.cancelled) throw new Error("计算已取消。");
      const healthy = this.slots.slice(0, count).filter((slot, index) => {
        if (ready[index].status === "fulfilled") return true;
        slot.stop();
        return false;
      });
      if (healthy.length < count) {
        for (const slot of this.slots) if (!healthy.includes(slot)) slot.stop();
        this.slots = healthy;
        this.capacity = Math.max(1, healthy.length);
        count = healthy.length;
      }
      if (count < 2) throw new Error("浏览器无法分配足够的并行计算 Worker。");
      const slots = healthy;
      const begins = await Promise.all(
        slots.map(async (slot) => {
          // Each worker only receives the commands it actually evaluates.
          const { moves, aliases, tasks, ...packet } = payload;
          if (slot.policyIDs.has(payload.params_id)) delete packet.params;
          const result = await slot.request({ op: "begin", payload: packet });
          slot.policyIDs = new Set(result.policy_ids);
          return result;
        }),
      );
      const paramsID = begins[0].params_id;
      if (begins.some((item) => item.params_id !== paramsID))
        throw new Error("并行参数不一致。");
      if (
        payload.root_pruning &&
        (payload.worlds.length < 2 || payload.moves.length >= slots.length)
      ) {
        return await this.decide(payload, slots, paramsID, owner);
      }
      const values = payload.worlds.map(() => payload.moves.map(() => null));
      const warm =
        this.assignments !== null && begins.every((item) => item.cache_reused);
      const previous = this.assignments;
      const assignments = new Map();
      const queues = (warm ? slots : payload.worlds).map(() => []);
      const heads = queues.map(() => 0);
      const orders = payload.moves.map((move) => resourceOrder(payload, move));
      const commands = payload.moves.map((move) => JSON.stringify(move));
      const taskKey = (task) => `${task[0]}:${commands[task[1]]}`;
      for (const task of payload.tasks) {
        if (warm) {
          const prior = slots.indexOf(previous.get(taskKey(task)));
          const target =
            prior >= 0
              ? prior
              : queues.reduce(
                  (best, queue, i) =>
                    queue.length < queues[best].length ? i : best,
                  0,
                );
          queues[target].push(task);
        } else queues[task[0]].push(task);
      }
      let remaining = payload.tasks.length;
      const take = (preferred) => {
        let world = preferred;
        if (heads[world] >= queues[world].length) {
          if (warm) return [];
          world = queues.reduce(
            (best, queue, i) =>
              queue.length - heads[i] > queues[best].length - heads[best]
                ? i
                : best,
            0,
          );
        }
        const size = warm
          ? 16
          : payload.depth >= 3
            ? 1
            : Math.max(1, Math.min(8, Math.ceil(remaining / (count * 4))));
        const batch = queues[world].slice(heads[world], heads[world] + size);
        heads[world] += batch.length;
        remaining -= batch.length;
        batch.sort((a, b) => {
          const left = orders[a[1]],
            right = orders[b[1]];
          for (let color = 0; color < left.length; color++)
            if (left[color] !== right[color]) return left[color] - right[color];
          return 0;
        });
        return batch;
      };
      const summaries = await Promise.all(
        slots.map(async (slot, index) => {
          let preferred = index % queues.length,
            tasks = 0;
          while (remaining) {
            if (owner.cancelled) throw new Error("计算已取消。");
            const batch = take(preferred);
            if (!batch.length) break;
            if (!warm) preferred = batch[0][0];
            this.busy++;
            this.peak = Math.max(this.peak, this.busy);
            let result;
            try {
              result = await slot.request({
                op: "batch",
                tasks: batch.map(([world, move]) => [
                  world,
                  move,
                  payload.moves[move],
                ]),
              });
            } finally {
              this.busy--;
            }
            if (result.records.length !== batch.length)
              throw new Error("并行结果不完整。");
            result.records.forEach((record, i) => {
              const [world, move] = batch[i];
              if (
                record[0] !== world ||
                record[1] !== move ||
                !Number.isFinite(record[2]) ||
                values[world][move] !== null
              ) {
                throw new Error("并行任务结果不匹配。");
              }
              values[world][move] = record[2];
              assignments.set(taskKey(batch[i]), slot);
            });
            tasks += batch.length;
          }
          const summary = await slot.request({ op: "finish" });
          if (summary.params_id !== paramsID)
            throw new Error("并行评分参数不匹配。");
          return { ...summary, tasks };
        }),
      );
      payload.aliases.forEach((mapping, world) =>
        mapping.forEach((source, move) => {
          const value = values[world][source];
          if (!Number.isFinite(value))
            throw new Error("并行搜索缺少行动评分。");
          values[world][move] = value;
        }),
      );
      const counters = {};
      for (const summary of summaries.filter(Boolean)) {
        for (const [key, value] of Object.entries(summary.counters))
          counters[key] = (counters[key] || 0) + value;
      }
      const result = {
        values,
        counters,
        workers: count,
        tasks: payload.tasks.length,
        parallel_transport: "web-workers",
        parallel_mode: "worlds",
        logical_cores: this.logical,
        parallel_target_workers: this.target,
        worker_cache_reuses: summaries.filter((item) => item.cache_reused)
          .length,
        worker_root_hits: summaries.reduce(
          (total, item) => total + item.root_score_hits,
          0,
        ),
        parallel_payload_bytes: new TextEncoder().encode(
          JSON.stringify(payload),
        ).byteLength,
        merged_roots:
          values.length * payload.moves.length - payload.tasks.length,
        worker_params_ids: [paramsID],
        worker_tasks: summaries.map((item) => item?.tasks || 0),
        worker_memory_bytes: summaries.map((item) => item.memory_bytes),
        search_slices: summaries.reduce(
          (total, item) => total + item.search_slices,
          0,
        ),
        max_slice_ms: Math.max(...summaries.map((item) => item.max_slice_ms)),
        cpu_ms: summaries.reduce(
          (total, item) => total + (item?.cpu_ms || 0),
          0,
        ),
      };
      this.last = {
        workers: count,
        target_workers: this.target,
        logical_cores: this.logical,
        tasks: result.tasks,
        worker_tasks: result.worker_tasks,
        worker_memory_bytes: result.worker_memory_bytes,
        search_slices: result.search_slices,
        max_slice_ms: result.max_slice_ms,
      };
      this.assignments = assignments;
      return result;
    } catch (error) {
      for (const slot of this.slots) slot.stop(error);
      this.slots = [];
      this.assignments = null;
      if (!owner.cancelled) this.capacity = Math.max(1, Math.floor(count / 2));
      throw error;
    } finally {
      if (this.owner === owner) this.owner = null;
    }
  }

  async decide(payload, slots, paramsID, owner) {
    const values = payload.moves.map(() => null);
    const exact = payload.moves.map(() => false);
    const assignments = new Map();
    const commands = payload.moves.map((move) => JSON.stringify(move));
    let cursor = 0,
      best = null;
    const summaries = await Promise.all(
      slots.map(async (slot) => {
        let tasks = 0;
        while (cursor < payload.moves.length) {
          if (owner.cancelled) throw new Error("计算已取消。");
          const size =
            payload.depth >= 3
              ? 1
              : Math.max(
                  1,
                  Math.min(
                    4,
                    Math.ceil(
                      (payload.moves.length - cursor) / (slots.length * 4),
                    ),
                  ),
                );
          const batch = payload.moves
            .slice(cursor, cursor + size)
            .map((move, offset) => [cursor + offset, move]);
          cursor += batch.length;
          const incumbent = best;
          this.busy++;
          this.peak = Math.max(this.peak, this.busy);
          let response;
          try {
            response = await slot.request({
              op: "roots",
              best: incumbent,
              tasks: batch,
            });
          } finally {
            this.busy--;
          }
          if (response.records.length !== batch.length)
            throw new Error("并行根行动结果不完整。");
          let batchBest = incumbent;
          response.records.forEach(([index, value, proven], offset) => {
            if (
              index !== batch[offset][0] ||
              !Number.isFinite(value) ||
              typeof proven !== "boolean" ||
              (!proven && (batchBest === null || value >= batchBest))
            )
              throw new Error("并行根行动界限不合法。");
            values[index] = value;
            exact[index] = proven;
            if (proven) {
              best = best === null ? value : Math.max(best, value);
              batchBest =
                batchBest === null ? value : Math.max(batchBest, value);
            }
            for (let world = 0; world < payload.worlds.length; world++)
              assignments.set(`${world}:${commands[index]}`, slot);
          });
          tasks += batch.length;
        }
        const summary = await slot.request({ op: "finish" });
        if (summary.params_id !== paramsID)
          throw new Error("并行评分参数不匹配。");
        return { ...summary, tasks };
      }),
    );
    if (
      values.some((value) => !Number.isFinite(value)) ||
      best === null ||
      values.some((value, index) => !exact[index] && value >= best)
    )
      throw new Error("并行决策尚未完成。");
    const counters = {};
    for (const summary of summaries)
      for (const [key, value] of Object.entries(summary.counters)) {
        counters[key] = (counters[key] || 0) + value;
      }
    const result = {
      root_values: values,
      root_exact: exact,
      counters,
      workers: slots.length,
      tasks: values.length,
      parallel_transport: "web-workers",
      parallel_mode: "roots",
      logical_cores: this.logical,
      parallel_target_workers: this.target,
      worker_cache_reuses: summaries.filter((item) => item.cache_reused).length,
      worker_root_hits: summaries.reduce(
        (total, item) => total + item.root_score_hits,
        0,
      ),
      parallel_payload_bytes: new TextEncoder().encode(JSON.stringify(payload))
        .byteLength,
      merged_roots: 0,
      worker_params_ids: [paramsID],
      worker_tasks: summaries.map((item) => item.tasks),
      worker_memory_bytes: summaries.map((item) => item.memory_bytes),
      search_slices: summaries.reduce(
        (total, item) => total + item.search_slices,
        0,
      ),
      max_slice_ms: Math.max(...summaries.map((item) => item.max_slice_ms)),
      cpu_ms: summaries.reduce((total, item) => total + item.cpu_ms, 0),
    };
    this.last = {
      workers: slots.length,
      target_workers: this.target,
      logical_cores: this.logical,
      tasks: result.tasks,
      worker_tasks: result.worker_tasks,
      worker_memory_bytes: result.worker_memory_bytes,
      search_slices: result.search_slices,
      max_slice_ms: result.max_slice_ms,
    };
    this.assignments = assignments;
    return result;
  }
}
