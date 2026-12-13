// Entity inference for the same checkpoint as the native model.

const relu = (x) => Math.max(x, 0);

function linearRow({ inputs, weights, bias }, row, source) {
  const start = row * inputs;
  let sum = bias[row];
  for (let i = 0; i < inputs; i++) sum += weights[start + i] * source[i];
  return sum;
}

function linear({ inputs, outputs, weights, bias }, source) {
  const result = new Float64Array(outputs);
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

function linearMany(matrix, sources) {
  const { inputs, outputs, weights, bias } = matrix;
  const results = [];
  let first = 0;
  // Two outputs share four inputs. Preserve the summation order of linear().
  if (outputs % 2) return sources.map((source) => linear(matrix, source));
  for (; first + 3 < sources.length; first += 4) {
    const source0 = sources[first];
    const source1 = sources[first + 1];
    const source2 = sources[first + 2];
    const source3 = sources[first + 3];
    const result0 = new Float64Array(outputs);
    const result1 = new Float64Array(outputs);
    const result2 = new Float64Array(outputs);
    const result3 = new Float64Array(outputs);
    for (let row = 0; row < outputs; row += 2) {
      const offset = row * inputs;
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
    results.push(result0, result1, result2, result3);
  }
  for (; first < sources.length; first++) results.push(linear(matrix, sources[first]));
  return results;
}

const WIDTH = 96;
const HEAD_WIDTH = 24;
const HEAD_SCALE = Math.sqrt(HEAD_WIDTH);
const gelu = (x) => 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));

function layerNorm(vector, [weight, bias]) {
  let mean = 0;
  for (let i = 0; i < WIDTH; i++) mean += vector[i] / WIDTH;
  let variance = 0;
  for (let i = 0; i < WIDTH; i++) variance += (vector[i] - mean) ** 2;
  const scale = 1 / Math.sqrt(variance / WIDTH + 1e-5);
  const result = new Float64Array(WIDTH);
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

function attention(qkv, query) {
  const result = new Float64Array(WIDTH);
  const ratings = new Float64Array(qkv.length);
  for (let start = 0; start < WIDTH; start += HEAD_WIDTH) {
    let highest = -Infinity;
    for (let j = 0; j < qkv.length; j++) {
      let similarity = 0;
      for (let i = start; i < start + HEAD_WIDTH; i++) similarity += query[i] * qkv[j][WIDTH + i];
      ratings[j] = similarity / HEAD_SCALE;
      highest = Math.max(highest, ratings[j]);
    }
    let mass = 0;
    for (let j = 0; j < ratings.length; j++) {
      ratings[j] = Math.exp(ratings[j] - highest);
      mass += ratings[j];
    }
    for (let j = 0; j < qkv.length; j++) {
      const probability = ratings[j] / mass;
      for (let i = start; i < start + HEAD_WIDTH; i++) result[i] += probability * qkv[j][2 * WIDTH + i];
    }
  }
  return result;
}

function createEntityContext(read, affine) {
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

  return ([colorInput, cards, costs, bonuses, nobles, requirements, decks, principal], needed) => {
    const global = addResidual(encode(globalEncoder, principal[0]), globalBias);
    const colors = colorInput.map((row) => layerNorm(encode(colorEncoder, row), colorNorm));
    let entities = [global, ...colors];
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
    const indices = entities.map((_, index) => index);
    for (const [layer, block] of blocks.entries()) {
      // Every input entity still contributes its key and value in the last
      // block. Compute updated embeddings only where a head will read them.
      const active = layer === blocks.length - 1 ? indices.filter((index) => needed[slots[index]]) : indices;
      const qkv = linearMany(block.qkv, entities.map((entity) => layerNorm(entity, block.norm1)));
      const attended = linearMany(block.project, active.map((index) => attention(qkv, qkv[index])));
      attended.forEach((vector, i) => addResidual(vector, entities[active[i]]));
      const expanded = linearMany(block.expand, attended.map((vector) => layerNorm(vector, block.norm2))).map(activate);
      const updated = linearMany(block.contract, expanded);
      updated.forEach((vector, i) => { entities[active[i]] = addResidual(vector, attended[i]); });
    }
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
      const mix = (delta) => {
        const result = new Float64Array(empty.length);
        delta.forEach((amount, color) => {
          if (!amount) return;
          for (let i = 0; i < result.length; i++) result[i] += amount * resources[color][i];
        });
        return result;
      };
      return {
        target([reference, delta]) {
          const entity = reference < 0 ? empty : vectors[reference];
          return [...addResidual(mix(delta), entity), ...delta];
        },
        variant([reference, delta]) {
          const noble = reference < 0 ? empty : vectors[reference];
          return [...noble, ...mix(delta), ...delta];
        },
        score: (kind, features) => linearRow(targetScorer, kind, features),
      };
    }];
  };
}

function probabilities(scores, indices) {
  if (indices.length === 1) return [1];
  const top = Math.max(...indices.map((i) => scores[i]));
  const weights = indices.map((i) => Math.exp(scores[i] - top));
  const sum = weights.reduce((a, b) => a + b, 0);
  return weights.map((weight) => weight / sum);
}

export function createPredictor(buffer) {
  // Widen the stored FP32 weights once. All JS dot products already use doubles.
  const data = new Float64Array(new Float32Array(buffer));
  if (data[0] !== -3) throw new Error("Expected an entity-v3 model");
  let offset = 1;
  const read = (size) => {
    const start = offset;
    offset += size;
    return data.subarray(start, offset);
  };
  function affine() {
    const [inputs, outputs] = read(2);
    return { inputs, outputs, weights: read(inputs * outputs), bias: read(outputs) };
  }
  const encode = createEntityContext(read, affine);
  const [typeOut, targetOut] = Array.from({ length: 2 }, affine);
  const variants = Array.from({ length: 3 }, () => [affine(), affine(), affine()]);
  if (offset !== data.length) throw new Error("Invalid bundled model");

  function predict(request, entities) {
    const [count, groups, features, routes] = JSON.parse(request);
    const needed = new Uint8Array(30);
    needed[0] = 1;
    if (count !== 1) {
      needed.fill(1, 1, 6);
      for (const [, , [reference]] of routes) if (reference >= 0) needed[reference] = 1;
      for (const [, , options] of features) {
        for (const [, [reference]] of options) if (reference >= 0) needed[reference] = 1;
      }
    }
    const [context, values, makeActionContext] = encode(JSON.parse(entities), needed);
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
      const conditioned = linear(conditioning, [...context, ...targetFeatures[target]]).map(relu);
      for (const [index, route] of options) {
        const variant = actionContext.variant(route);
        scores[index] = linear(out, linear(hidden, [...conditioned, ...variant]).map(relu))[0];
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
  return (request, entities) => {
    const previous = predictions.get(entities);
    if (previous && previous.request === request) return previous.result;
    const result = predict(request, entities);
    if (predictions.size >= 2048) predictions.delete(predictions.keys().next().value);
    predictions.set(entities, { request, result });
    return result;
  };
}
