// Inference for the same checkpoint as the native model. Policy input features
// and legal-action masks come from the shared Python code.
const COLS = 7;
const relu = (x) => Math.max(x, 0);
const sigmoid = (x) => Math.min(Math.max((x + 3) / 6, 0), 1);
const swish = (x) => x * sigmoid(x);

function linear({ inputs, outputs, weights, bias }, source, columns = 1) {
  const result = new Float64Array(outputs * columns);
  for (let row = 0; row < outputs; row++) {
    const start = row * columns;
    const base = row * inputs;
    if (columns === 1) {
      let sum = bias[row];
      for (let i = 0; i < inputs; i++) sum += weights[base + i] * source[i];
      result[row] = sum;
    } else {
      result.fill(bias[row], start, start + columns);
      for (let i = 0; i < inputs; i++) {
        const weight = weights[base + i];
        for (let column = 0; column < columns; column++) {
          result[start + column] += weight * source[i * columns + column];
        }
      }
    }
  }
  return result;
}

function residual(block, source, head) {
  const activation = head ? swish : relu;
  const hidden = linear(block.expand, source, COLS).map(activation);
  const channels = block.expand.outputs;
  const pooled = new Float64Array(channels);
  for (let channel = 0; channel < channels; channel++) {
    const start = channel * COLS;
    const mixed = linear(block.depth, hidden.subarray(start, start + COLS));
    let aggregate = head ? -Infinity : 0;
    for (let column = 0; column < COLS; column++) {
      const value = activation(mixed[column] * block.scale[channel] + block.shift[channel]);
      hidden[start + column] = value;
      aggregate = head ? Math.max(aggregate, value) : aggregate + value;
    }
    pooled[channel] = head ? aggregate : aggregate / COLS;
  }
  const gate = linear(block.excite, linear(block.squeeze, pooled).map(relu)).map(sigmoid);
  for (let i = 0; i < hidden.length; i++) hidden[i] *= gate[Math.floor(i / COLS)];
  return linear(block.project, hidden, COLS).map((value, i) => value + source[i]);
}

function probabilities(scores, indices) {
  if (indices.length === 1) return [1];
  const top = Math.max(...indices.map((i) => scores[i]));
  const weights = indices.map((i) => Math.exp(scores[i] - top));
  const sum = weights.reduce((a, b) => a + b, 0);
  return weights.map((weight) => weight / sum);
}

export function createPredictor(buffer) {
  const data = new Float64Array(buffer);
  let offset = 0;
  const read = (size) => {
    const start = offset;
    offset += size;
    return data.subarray(start, offset);
  };
  function affine() {
    const [inputs, outputs] = read(2);
    return { inputs, outputs, weights: read(inputs * outputs), bias: read(outputs) };
  }
  function block() {
    const expand = affine();
    return { expand, depth: affine(), scale: read(expand.outputs), shift: read(expand.outputs),
      squeeze: affine(), excite: affine(), project: affine() };
  }
  const first = affine();
  const [trunk, policy, value] = [block(), block(), block()];
  const [policyDense, valueDense, valueOut, typeOut, targetOut] = Array.from({ length: 5 }, affine);
  const variants = Array.from({ length: 3 }, () => [affine(), affine(), affine()]);
  if (offset !== data.length) throw new Error("Invalid bundled model");

  return (encoded, request) => {
    const board = new Int8Array(encoded.length / 2);
    for (let i = 0; i < board.length; i++) board[i] = parseInt(encoded.slice(2 * i, 2 * i + 2), 16);
    const shared = residual(trunk, linear(first, board, COLS), false);
    const valueInput = linear(valueDense, residual(value, shared, true)).map((x) => x < 0 ? 0.01 * x : x);
    const values = Array.from(linear(valueOut, valueInput), Math.tanh);
    if (!request) return JSON.stringify(values);

    const [count, groups, features] = JSON.parse(request);
    if (count === 1) return JSON.stringify([[1], values]);
    const context = linear(policyDense, residual(policy, shared, true)).map(relu);
    const targets = linear(targetOut, context);
    const types = probabilities(linear(typeOut, context), groups.map(([kind]) => kind));
    const scores = new Float64Array(count);
    for (const [kind, target, options] of features) {
      const [conditioning, hidden, out] = variants[kind];
      const conditioned = linear(conditioning, [...context, ...target]).map(relu);
      for (const [index, variant] of options) {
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
