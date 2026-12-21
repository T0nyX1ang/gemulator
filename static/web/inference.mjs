// Entity inference for the same checkpoint as the native model.

function relu(vector) {
  for (let i = 0; i < vector.length; i++) vector[i] = Math.max(vector[i], 0);
  return vector;
}

function linearRow({ inputs, weights, bias }, row, source) {
  const start = row * inputs;
  let sum = bias[row];
  for (let i = 0; i < inputs; i++) sum += weights[start + i] * source[i];
  return sum;
}

function linear(matrix, source, result = new Float64Array(matrix.outputs)) {
  const { inputs, outputs, weights, bias, simd } = matrix;
  if (simd && simd.project(matrix, source, result, true)) return result;
  let row = 0;
  for (; row + 3 < outputs; row += 4) {
    const offset0 = row * inputs;
    const offset1 = offset0 + inputs;
    const offset2 = offset1 + inputs;
    const offset3 = offset2 + inputs;
    let sum0 = bias[row];
    let sum1 = bias[row + 1];
    let sum2 = bias[row + 2];
    let sum3 = bias[row + 3];
    for (let i = 0; i < inputs; i++) {
      const value = source[i];
      sum0 += weights[offset0 + i] * value;
      sum1 += weights[offset1 + i] * value;
      sum2 += weights[offset2 + i] * value;
      sum3 += weights[offset3 + i] * value;
    }
    result[row] = sum0;
    result[row + 1] = sum1;
    result[row + 2] = sum2;
    result[row + 3] = sum3;
  }
  for (; row < outputs; row++) {
    const start = row * inputs;
    let sum = bias[row];
    for (let i = 0; i < inputs; i++) sum += weights[start + i] * source[i];
    result[row] = sum;
  }
  return result;
}

// Only inference workers need the optional kernel. ArrayBuffer also works on
// static hosts that don't serve .wasm with the WebAssembly MIME type.
export async function loadSimd() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 5000);
  try {
    const response = await fetch(new URL("./simd.wasm", import.meta.url), { signal: controller.signal });
    if (!response.ok) return null;
    return await WebAssembly.compile(await response.arrayBuffer());
  } catch {
    // Missing asset, blocked compilation or a browser without SIMD.
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function createSimd(module) {
  if (!module) return null;
  let kernel, heap;
  try {
    kernel = new WebAssembly.Instance(module).exports;
    heap = new Float64Array(kernel.memory.buffer);
  } catch {
    return null;
  }

  // In elements of each view, input starts at 0 and output at "output".
  // Both FP32 regions fit below the FP64 output used for norm, QKV and GELU.
  // A partial 3-row tile still fits in the 8 * 30 reserved rows.
  const heap32 = new Float32Array(heap.buffer);
  const maxRows = 8 * 30;
  const stride = 3 * WIDTH;
  const output = maxRows * stride;
  const bytes = heap.BYTES_PER_ELEMENT;
  let next = 2 * output;
  const singleTiles = new WeakMap(), batchTiles = new WeakMap();
  const normWeights = new WeakMap();
  const views = new Map();
  let disabled = false;
  let lastBatch = null;

  function project(matrix, sources, results, single = false, norm = null) {
    const resident = !single && sources === lastBatch && matrix.inputs === stride;
    lastBatch = null;
    const count = single ? 1 : sources.length;
    if (disabled || count > maxRows) return false;
    const { inputs, outputs, weights, bias } = matrix;
    const packed = single ? singleTiles : batchTiles;
    let projection = packed.get(matrix);
    if (!projection) {
      const columns = single ? 8 : 12;
      const run = kernel[`${single ? "s" : "f32_"}${inputs}_${outputs}`];
      const storage = single ? heap : heap32;
      let cursor = next * bytes / storage.BYTES_PER_ELEMENT;
      if (!run || cursor + (inputs + 1) * outputs > storage.length) return false;
      if (!views.has(outputs)) views.set(outputs, []);
      projection = { run, base: next * bytes, rows: views.get(outputs) };
      // Each tile starts with its biases, followed by weights in input order.
      for (let j = 0; j < outputs; j += columns) {
        for (let c = 0; c < columns; c++) storage[cursor++] = bias[j + c];
        for (let k = 0; k < inputs; k++) {
          for (let c = 0; c < columns; c++) storage[cursor++] = weights[(j + c) * inputs + k];
        }
      }
      next = cursor * storage.BYTES_PER_ELEMENT / bytes;
      packed.set(matrix, projection);
    }
    let normBase;
    if (norm) {
      if (!kernel.norm96 || inputs !== WIDTH) return false;
      normBase = normWeights.get(norm);
      if (normBase === undefined) {
        if (next + 2 * WIDTH > heap.length) return false;
        normBase = next * bytes;
        heap.set(norm[0], next);
        heap.set(norm[1], next + WIDTH);
        next += 2 * WIDTH;
        normWeights.set(norm, normBase);
      }
    }
    try {
      if (single) {
        heap.set(sources);
        projection.run(projection.base, count, output * bytes);
      } else {
        if (norm) {
          for (let i = 0; i < count; i++) heap.set(sources[i], output + i * inputs);
          kernel.norm96(output * bytes, count, normBase);
        }
        if (norm || resident) heap32.set(heap.subarray(output, output + count * inputs));
        else for (let i = 0; i < count; i++) heap32.set(sources[i], i * inputs);
        projection.run(projection.base, count, output * heap32.BYTES_PER_ELEMENT);
        heap.set(heap32.subarray(output, output + count * outputs), output);
      }
    } catch (error) {
      if (!(error instanceof WebAssembly.RuntimeError)) throw error;
      disabled = true;
      // The FP32 kernel never writes into its FP64 sources.
      return false;
    }
    // QKV and the expanded FFN are consumed before any other projection.
    // Keep their rows in Wasm, including for the scalar attention fallback.
    const keep = !single && outputs === stride;
    for (let i = 0; i < count; i++) {
      const start = output + i * outputs;
      const view = projection.rows[i] ??= heap.subarray(start, start + outputs);
      if (keep) results[i] = view;
      else (single ? results : results[i]).set(view);
    }
    if (keep) lastBatch = results;
    return true;
  }

  // The QKV projection is still in the output region. Reuse its input
  // region for up to 30 scores and one 96-element attention result.
  const vector = heap.subarray(32, 32 + WIDTH);
  function attend(qkv, start, end, index, result) {
    if (disabled || lastBatch !== qkv || !kernel.scores || !kernel.values) return false;
    const length = end - start;
    try {
      for (let h = 0; h < WIDTH; h += HEAD_WIDTH) {
        const key = output + start * stride + h + WIDTH;
        const query = output + index * stride + h;
        const stop = key + length * stride;
        kernel.scores(key * bytes, stop * bytes, query * bytes);
        attentionProbabilities(heap, length);
        kernel.values((key + WIDTH) * bytes, (stop + WIDTH) * bytes, (32 + h) * bytes);
      }
    } catch (error) {
      if (!(error instanceof WebAssembly.RuntimeError)) throw error;
      disabled = true;
      return false;
    }
    result.set(vector);
    return true;
  }
  return { project, attend };
}

function linearMany(matrix, sources, norm = null, scratch = null) {
  if (!sources.length) return [];
  const { inputs, outputs, weights, bias } = matrix;
  const grouped = sources.length - sources.length % 4;
  // Two outputs share four inputs. Preserve the summation order of linear().
  if (outputs % 2) return sources.map((source) => linear(matrix, source));
  // The caller consumes these rows before the next use of the same matrix.
  const rows = matrix.rows ??= [];
  while (rows.length < sources.length) rows.push(new Float64Array(outputs));
  const results = rows.slice(0, sources.length);
  if (matrix.simd && matrix.simd.project(matrix, sources, results, false, norm)) return results;
  if (norm) sources = sources.map((row, i) => layerNorm(row, norm, scratch[i]));
  for (let row = 0; row < outputs; row += 2) {
    const offset = row * inputs;
    for (let first = 0; first < grouped; first += 4) {
      const source0 = sources[first];
      const source1 = sources[first + 1];
      const source2 = sources[first + 2];
      const source3 = sources[first + 3];
      const result0 = results[first];
      const result1 = results[first + 1];
      const result2 = results[first + 2];
      const result3 = results[first + 3];
      let s00 = bias[row], s01 = bias[row], s02 = bias[row], s03 = bias[row];
      let s10 = bias[row + 1], s11 = bias[row + 1], s12 = bias[row + 1], s13 = bias[row + 1];
      for (let i = 0; i < inputs; i++) {
        const x0 = source0[i], x1 = source1[i], x2 = source2[i], x3 = source3[i];
        const w0 = weights[offset + i];
        s00 += w0 * x0;
        s01 += w0 * x1;
        s02 += w0 * x2;
        s03 += w0 * x3;
        const w1 = weights[offset + inputs + i];
        s10 += w1 * x0;
        s11 += w1 * x1;
        s12 += w1 * x2;
        s13 += w1 * x3;
      }
      result0[row] = s00;
      result1[row] = s01;
      result2[row] = s02;
      result3[row] = s03;
      result0[row + 1] = s10;
      result1[row + 1] = s11;
      result2[row + 1] = s12;
      result3[row + 1] = s13;
    }
  }
  for (let i = grouped; i < sources.length; i++) linear(matrix, sources[i], results[i]);
  return results;
}

const WIDTH = 96;
const HEAD_WIDTH = 24;
const HEAD_SCALE = Math.sqrt(HEAD_WIDTH);
const gelu = (x) => 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));

function layerNorm(vector, [weight, bias], result = new Float64Array(WIDTH)) {
  let mean = 0;
  for (let i = 0; i < WIDTH; i++) mean += vector[i] / WIDTH;
  let variance = 0;
  for (let i = 0; i < WIDTH; i++) variance += (vector[i] - mean) ** 2;
  const scale = 1 / Math.sqrt(variance / WIDTH + 1e-5);
  for (let i = 0; i < WIDTH; i++) result[i] = (vector[i] - mean) * scale * weight[i] + bias[i];
  return result;
}

function addResidual(vector, residual) {
  for (let i = 0; i < vector.length; i++) vector[i] += residual[i];
  return vector;
}

function activate(vector) {
  for (let i = 0; i < vector.length; i++) vector[i] = gelu(vector[i]);
  return vector;
}

function colorSum(weights, colors) {
  const mixed = new Float64Array(WIDTH);
  weights.forEach((weight, color) => {
    if (!weight) return;
    for (let i = 0; i < WIDTH; i++) mixed[i] += weight * colors[color][i];
  });
  return mixed;
}

function attentionProbabilities(ratings, length) {
  let highest = -Infinity;
  for (let j = 0; j < length; j++) {
    ratings[j] /= HEAD_SCALE;
    highest = Math.max(highest, ratings[j]);
  }
  let mass = 0;
  for (let j = 0; j < length; j++) {
    ratings[j] = Math.exp(ratings[j] - highest);
    mass += ratings[j];
  }
  for (let j = 0; j < length; j++) ratings[j] /= mass;
}

function attention(qkv, query, result, ratings) {
  result.fill(0);
  for (let start = 0; start < WIDTH; start += HEAD_WIDTH) {
    for (let j = 0; j < qkv.length; j++) {
      let similarity = 0;
      for (let i = start; i < start + HEAD_WIDTH; i++) similarity += query[i] * qkv[j][WIDTH + i];
      ratings[j] = similarity;
    }
    attentionProbabilities(ratings, qkv.length);
    for (let j = 0; j < qkv.length; j++) {
      const probability = ratings[j];
      for (let i = start; i < start + HEAD_WIDTH; i++) result[i] += probability * qkv[j][2 * WIDTH + i];
    }
  }
  return result;
}

// Restore the same rows as entity_inputs using only lookup and transposition.
export function expandEntities([ids, nobles, base, levels, gaps, decks, summary], cardTable) {
  const cards = ids.map(id => cardTable[id]);
  const costs = cards.map(row => row[0]);
  const bonuses = cards.map(row => row[1]);
  const features = cards.map(row => row[2]);
  const requirements = nobles.map(row => row.slice(1));
  const columns = [...base, ...costs, ...bonuses, ...requirements, ...levels, ...gaps];
  const colors = [0, 1, 2, 3, 4].map(i => columns.map(row => row[i]));
  return [colors, features, costs, bonuses, nobles, requirements, decks, [summary]];
}

function createEntityContext(read, affine, simd) {
  const [colorEncoder, cardEncoder, nobleEncoder, deckEncoder, globalEncoder] =
    Array.from({ length: 5 }, () => [affine(), affine()]);
  const [cardCost, cardBonus, nobleRequirement] = Array.from({ length: 3 }, affine);
  const blocks = Array.from({ length: 3 }, () => ({
    qkv: affine(), project: affine(), expand: affine(), contract: affine(),
  }));
  const [valueIn, valueHidden, valueOut] = Array.from({ length: 3 }, affine);
  const entityProjection = affine();
  const targetScorer = affine();
  const normalization = () => [read(WIDTH), read(WIDTH)];
  const [colorNorm, cardNorm, nobleNorm] = Array.from({ length: 3 }, normalization);
  for (const block of blocks) {
    block.norm1 = normalization();
    block.norm2 = normalization();
  }
  const [finalNorm, valueNorm] = [normalization(), normalization()];
  const zones = Array.from({ length: 3 }, () => read(WIDTH));
  const levels = Array.from({ length: 3 }, () => read(WIDTH));
  const globalBias = read(WIDTH);
  const scratch = [];
  const encode = ([first, second], input) => linear(second, activate(linear(first, input)));
  const cardEncodings = new Map();
  const nobleEncodings = new Map();
  const encodeFixed = (encoder, cache, row) => {
    const key = row.join(",");
    let result = cache.get(key);
    if (result === undefined) {
      if (cache.size === 128) cache.clear();
      result = encode(encoder, row);
      cache.set(key, result);
    }
    return result;
  };

  function embed([colorInput, cards, costs, bonuses, nobles, requirements, decks, principal]) {
    const global = addResidual(encode(globalEncoder, principal[0]), globalBias);
    const colors = colorInput.map((row) => layerNorm(encode(colorEncoder, row), colorNorm));
    const entities = [global, ...colors];
    const slots = [0, 1, 2, 3, 4, 5];
    const cardBonuses = new Map();
    const projectedCosts = linearMany(cardCost, costs.filter((_, i) => cards[i][0]).map((row) => colorSum(row, colors)));
    let activeCard = 0;
    cards.forEach((row, index) => {
      if (!row[0]) return;
      const intrinsic = encodeFixed(cardEncoder, cardEncodings, row);
      const cost = projectedCosts[activeCard++];
      const key = bonuses[index].join(",");
      let bonus = cardBonuses.get(key);
      if (bonus === undefined) {
        bonus = linear(cardBonus, colorSum(bonuses[index], colors));
        cardBonuses.set(key, bonus);
      }
      const zone = zones[index < 3 ? 0 : index < 6 ? 1 : 2];
      // Reuse the per-card projection. Intrinsic encodings and bonuses are shared.
      for (let i = 0; i < WIDTH; i++) cost[i] = intrinsic[i] + cost[i] + bonus[i] + zone[i];
      entities.push(layerNorm(cost, cardNorm));
      slots.push(6 + index);
    });
    nobles.forEach((row, index) => {
      if (!row[0]) return;
      const requirement = linear(nobleRequirement, colorSum(requirements[index], colors));
      const intrinsic = encodeFixed(nobleEncoder, nobleEncodings, row);
      entities.push(layerNorm(addResidual(requirement, intrinsic), nobleNorm));
      slots.push(24 + index);
    });
    decks.forEach((row, level) => {
      entities.push(addResidual(encode(deckEncoder, row), levels[level]));
      slots.push(27 + level);
    });
    return { entities, slots };
  }

  return (batch, cardTable) => {
    const rows = [], ranges = [], outputs = [];
    for (const { entities, needed } of batch) {
      const input = JSON.parse(entities);
      const board = embed(cardTable ? expandEntities(input, cardTable) : input);
      const start = rows.length;
      rows.push(...board.entities);
      board.slots.forEach((slot, i) => {
        if (needed[slot]) outputs.push(start + i);
      });
      ranges.push({ start, end: rows.length, slots: board.slots, ratings: new Float64Array(board.slots.length) });
    }
    while (scratch.length < rows.length) scratch.push(new Float64Array(WIDTH));
    const indices = rows.map((_, i) => i);
    for (const [layer, block] of blocks.entries()) {
      const active = layer === blocks.length - 1 ? outputs : indices;
      const qkv = linearMany(block.qkv, rows, block.norm1, scratch);
      // Projections span all boards, but each query sees only its own keys and values.
      const queries = [];
      for (const { start, end, ratings } of ranges) {
        let local;
        while (queries.length < active.length && active[queries.length] < end) {
          const i = active[queries.length];
          if (!simd?.attend(qkv, start, end, i, scratch[i])) {
            local ??= qkv.slice(start, end);
            attention(local, qkv[i], scratch[i], ratings);
          }
          queries.push(scratch[i]);
        }
      }
      const attended = linearMany(block.project, queries);
      attended.forEach((vector, i) => addResidual(vector, rows[active[i]]));
      const expanded = linearMany(block.expand, attended, block.norm2, scratch);
      expanded.forEach(activate);
      const updated = linearMany(block.contract, expanded);
      updated.forEach((vector, i) => { rows[active[i]] = addResidual(vector, attended[i]); });
    }
    return ranges.map(({ start, end, slots }, i) => readout(rows.slice(start, end), slots, batch[i].needed));
  };

  function readout(entities, slots, needed) {
    const summary = layerNorm(entities[0], finalNorm);
    const value = layerNorm(activate(linear(valueIn, summary)), valueNorm);
    const values = Array.from(linear(valueOut, activate(linear(valueHidden, value))), Math.tanh);
    return [summary, values, () => {
      const vectors = Array(30);
      entities.forEach((entity, index) => {
        if (needed[slots[index]]) {
          vectors[slots[index]] = linear(entityProjection, index ? layerNorm(entity, finalNorm) : summary);
        }
      });
      const empty = new Float64Array(entityProjection.outputs);
      const resources = [vectors[1], vectors[2], vectors[3], vectors[4], vectors[5], vectors[0]];
      const mix = (result, offset, delta) => {
        result.fill(0, offset, offset + empty.length);
        delta.forEach((amount, color) => {
          if (!amount) return;
          for (let i = 0; i < empty.length; i++) result[offset + i] += amount * resources[color][i];
        });
      };
      return {
        target([reference, delta]) {
          const input = new Float64Array(empty.length + delta.length);
          // Card/deck targets have zero deltas. Pickups have no entity.
          if (reference >= 0) input.set(vectors[reference]);
          else mix(input, 0, delta);
          input.set(delta, empty.length);
          return input;
        },
        variant(input, offset, [reference, delta]) {
          input.set(reference < 0 ? empty : vectors[reference], offset);
          mix(input, offset + empty.length, delta);
          input.set(delta, offset + 2 * empty.length);
        },
        score: (kind, features) => linearRow(targetScorer, kind, features),
      };
    }];
  }
}

function probabilities(scores, indices) {
  if (indices.length === 1) return [1];
  const top = Math.max(...indices.map((i) => scores[i]));
  const weights = indices.map((i) => Math.exp(scores[i] - top));
  const sum = weights.reduce((a, b) => a + b, 0);
  return weights.map((weight) => weight / sum);
}

export function createPredictor(buffer, simdModule = null) {
  // Widen the stored FP32 weights once. All JS dot products already use doubles.
  const data = new Float64Array(new Float32Array(buffer));
  if (data[0] !== -3) throw new Error("Expected an entity-v3 model");
  let offset = 1;
  const read = (size) => {
    const start = offset;
    offset += size;
    return data.subarray(start, offset);
  };
  const simd = createSimd(simdModule);
  function affine() {
    const [inputs, outputs] = read(2);
    return { inputs, outputs, weights: read(inputs * outputs), bias: read(outputs), simd };
  }
  const encode = createEntityContext(read, affine, simd);
  const [typeOut, targetOut] = Array.from({ length: 2 }, affine);
  const variants = Array.from({ length: 3 }, () => [affine(), affine(), affine()]);
  if (offset !== data.length) throw new Error("Invalid bundled model");

  function prepare(request, entities) {
    const policy = JSON.parse(request);
    const [count, , features, routes] = policy;
    const needed = new Uint8Array(30);
    needed[0] = 1;
    if (count !== 1) {
      needed.fill(1, 1, 6);
      for (const [, , [reference]] of routes) if (reference >= 0) needed[reference] = 1;
      for (const [, , options] of features) {
        for (const [, [reference]] of options) if (reference >= 0) needed[reference] = 1;
      }
    }
    return { request, entities, policy, needed };
  }

  function score([count, groups, features, routes], [context, values, makeActionContext]) {
    if (count === 1) return JSON.stringify([[1], values]);
    const targets = new Float64Array(targetOut.outputs);
    const typeProbabilities = probabilities(linear(typeOut, context), groups.map(([kind]) => kind));
    const scores = new Float64Array(count);
    const actionContext = makeActionContext();
    const targetFeatures = [];
    for (const [kind, target, route] of routes) {
      const input = actionContext.target(route);
      targetFeatures[target] = input;
      // Mandatory choices share one target and only need the variant head.
      if (kind < 3) targets[target] = linearRow(targetOut, target, context) + actionContext.score(kind, input);
    }
    for (const [kind, target, options] of features) {
      const [conditioning, hidden, out] = variants[kind];
      const input = new Float64Array(Math.max(conditioning.inputs, hidden.inputs));
      input.set(context);
      input.set(targetFeatures[target], context.length);
      const conditioned = relu(linear(conditioning, input));
      input.set(conditioned);
      const work = new Float64Array(hidden.outputs);
      for (const [index, route] of options) {
        actionContext.variant(input, conditioned.length, route);
        scores[index] = linearRow(out, 0, relu(linear(hidden, input, work)));
      }
    }
    const priors = Array(count);
    groups.forEach(([, slots], groupIndex) => {
      const targetProbabilities = probabilities(targets, slots.map(([target]) => target));
      slots.forEach(([, leaves], slot) => {
        const mass = typeProbabilities[groupIndex] * targetProbabilities[slot];
        probabilities(scores, leaves).forEach((probability, index) => {
          priors[leaves[index]] = mass * probability;
        });
      });
    });
    return JSON.stringify([priors, values]);
  }

  // Different hidden draws can give the acting seat exactly the same inputs.
  // Cache only network outputs, never tree visits or sampled positions.
  const predictions = new Map();
  function predict(request, entities) {
    return predict.batch([request], [entities])[0];
  }
  predict.batch = (requests, entities, cardTable) => {
    if (requests.length !== entities.length || requests.length > 8) throw new RangeError("Invalid prediction batch");
    const pending = [];
    const entries = requests.map((request, i) => {
      const key = entities[i];
      const previous = predictions.get(key);
      if (previous && previous.request === request) return previous;
      const duplicate = pending.find((job) => job.entities === key && job.request === request);
      if (duplicate) return duplicate;
      const job = prepare(request, key);
      pending.push(job);
      return job;
    });
    if (pending.length) {
      const contexts = encode(pending, cardTable);
      pending.forEach((job, i) => {
        const { request, entities } = job;
        job.result = score(job.policy, contexts[i]);
        if (predictions.size >= 2048) predictions.delete(predictions.keys().next().value);
        predictions.set(entities, { request, result: job.result });
      });
    }
    return entries.map((entry) => entry.result);
  };
  return predict;
}
