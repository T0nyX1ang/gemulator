// Entity inference for the same checkpoint as the native model.

const relu = (x) => Math.max(x, 0);

function linear({ inputs, outputs, weights, bias }, source) {
  const result = new Float64Array(outputs);
  for (let row = 0; row < outputs; row++) {
    const start = row * inputs;
    let sum = bias[row];
    for (let i = 0; i < inputs; i++) sum += weights[start + i] * source[i];
    result[row] = sum;
  }
  return result;
}

const WIDTH = 96;
const HEAD_WIDTH = 24;
const gelu = (x) => 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));

function layerNorm(vector, [weight, bias]) {
  let mean = 0;
  for (const x of vector) mean += x / WIDTH;
  let variance = 0;
  for (const x of vector) variance += (x - mean) ** 2;
  const scale = 1 / Math.sqrt(variance / WIDTH + 1e-5);
  return vector.map((x, i) => (x - mean) * scale * weight[i] + bias[i]);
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
      ratings[j] = similarity / Math.sqrt(HEAD_WIDTH);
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
  const encode = ([first, second], input) => linear(second, linear(first, input).map(gelu));

  return ([colorInput, cards, costs, bonuses, nobles, requirements, decks, principal]) => {
    const global = encode(globalEncoder, principal[0]).map((value, i) => value + globalBias[i]);
    const colors = colorInput.map((row) => layerNorm(encode(colorEncoder, row), colorNorm));
    let entities = [global, ...colors];
    const slots = [0, 1, 2, 3, 4, 5];
    cards.forEach((row, index) => {
      if (!row[0]) return;
      const intrinsic = encode(cardEncoder, row);
      const cost = linear(cardCost, colorSum(costs[index], colors));
      const bonus = linear(cardBonus, colorSum(bonuses[index], colors));
      const zone = zones[index < 3 ? 0 : index < 6 ? 1 : 2];
      entities.push(layerNorm(intrinsic.map((value, i) => value + cost[i] + bonus[i] + zone[i]), cardNorm));
      slots.push(6 + index);
    });
    nobles.forEach((row, index) => {
      if (!row[0]) return;
      const requirement = linear(nobleRequirement, colorSum(requirements[index], colors));
      entities.push(layerNorm(encode(nobleEncoder, row).map((value, i) => value + requirement[i]), nobleNorm));
      slots.push(24 + index);
    });
    decks.forEach((row, level) => {
      entities.push(encode(deckEncoder, row).map((value, i) => value + levels[level][i]));
      slots.push(27 + level);
    });
    for (const block of blocks) {
      const qkv = entities.map((entity) => linear(block.qkv, layerNorm(entity, block.norm1)));
      entities = entities.map((entity, index) => {
        const attended = linear(block.project, attention(qkv, qkv[index])).map((value, i) => value + entity[i]);
        const expanded = linear(block.expand, layerNorm(attended, block.norm2)).map(gelu);
        return linear(block.contract, expanded).map((value, i) => value + attended[i]);
      });
    }
    const summary = layerNorm(entities[0], finalNorm);
    const value = layerNorm(linear(valueIn, summary).map(gelu), valueNorm);
    const values = Array.from(linear(valueOut, linear(valueHidden, value).map(gelu)), Math.tanh);
    return [summary, values, () => {
      const vectors = Array(30);
      entities.forEach((entity, index) => {
        vectors[slots[index]] = linear(entityProjection, index ? layerNorm(entity, finalNorm) : summary);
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
          return [...mix(delta).map((value, i) => value + entity[i]), ...delta];
        },
        variant([reference, delta]) {
          const noble = reference < 0 ? empty : vectors[reference];
          return [...noble, ...mix(delta), ...delta];
        },
        scores: (features) => linear(targetScorer, features),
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
  const data = new Float32Array(buffer);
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

  return (request, entities) => {
    const [context, values, makeActionContext] = encode(JSON.parse(entities));

    const [count, groups, features, routes] = JSON.parse(request);
    if (count === 1) return JSON.stringify([[1], values]);
    const targets = linear(targetOut, context);
    const types = probabilities(linear(typeOut, context), groups.map(([kind]) => kind));
    const scores = new Float64Array(count);
    const actionContext = makeActionContext();
    const targetFeatures = [];
    for (const [kind, target, route] of routes) {
      const input = actionContext.target(route);
      targetFeatures[target] = input;
      if (kind < 3) targets[target] += actionContext.scores(input)[kind];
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
    groups.forEach(([, slots], kind) => {
      const targetProbabilities = probabilities(targets, slots.map(([target]) => target));
      slots.forEach(([, leaves], slot) => {
        const mass = types[kind] * targetProbabilities[slot];
        probabilities(scores, leaves).forEach((probability, index) => {
          priors[leaves[index]] = mass * probability;
        });
      });
    });
    return JSON.stringify([priors, values]);
  };
}
