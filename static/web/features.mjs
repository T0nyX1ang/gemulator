// Expand the acting seat's compact observation using the Python model schema.
// All tables and bounded caches belong to a single inference worker.
function cached(limit, compute) {
  const cache = new Map();
  return (key, ...args) => {
    if (cache.has(key)) return cache.get(key);
    const value = compute(key, ...args);
    if (cache.size >= limit) cache.delete(cache.keys().next().value);
    cache.set(key, value);
    return value;
  };
}

function drawChance(size, matches, draws) {
  if (!matches || !draws) return 0;
  const misses = size - matches;
  if (misses < draws) return 1;
  let none = 1;
  for (let i = 0; i < draws; i++) none *= (misses - i) / (size - i);
  return 1 - none;
}

function createTier(catalog) {
  const bits = catalog.map(([id]) => 1n << BigInt(id));
  const pool = cached(768, mask => {
    const unknown = BigInt(mask);
    const colors = [0, 0, 0, 0, 0], points = [0, 0, 0, 0, 0, 0];
    const indices = [];
    for (let i = 0; i < catalog.length; i++) {
      if (!(unknown & bits[i])) continue;
      indices.push(i);
      colors[catalog[i][1]]++;
      points[catalog[i][2]]++;
    }
    const fraction = n => n / (indices.length || 1);
    return { indices, colors: colors.map(fraction), points: points.map(fraction) };
  });
  const discounted = cached(128, (_, owned) => catalog.map(([, , points, costs]) => {
    const cost = costs.map((n, i) => Math.max(0, n - owned[i]));
    const total = cost.reduce((a, b) => a + b, 0);
    return [cost, Math.min(5, points / Math.max(1, total))];
  }));
  const reach = cached(768, (_, indices, draws, owned, held) => {
    const prices = discounted(owned.join(), owned);
    const reachable = [0, 0, 0, 0], gaps = [0, 0, 0, 0, 0];
    let missing = 0, efficiency = 0;
    for (const index of indices) {
      const [cost, ratio] = prices[index];
      efficiency += ratio;
      let colored = 0;
      for (let i = 0; i < 5; i++) {
        const gap = cost[i] - held[i];
        if (gap > 0) {
          colored += gap;
          gaps[i] += gap;
        }
      }
      const distance = Math.max(0, colored - held[5]);
      missing += distance;
      if (distance < 4) reachable[distance]++;
    }
    for (let i = 1; i < 4; i++) reachable[i] += reachable[i - 1];
    const n = indices.length || 1;
    return {
      gaps: gaps.map(x => x / (15 * n)),
      stats: [...reachable.map(x => x / n), ...reachable.map(x => drawChance(n, x, draws)),
              missing / (15 * n), efficiency / (5 * n)],
    };
  });

  return (mask, size, hidden, ourOwned, ourHeld, theirOwned, theirHeld) => {
    const { indices, colors, points } = pool(mask);
    const draws = Math.min(size, 3);
    const side = (owned, held) => reach([mask, draws, ...owned, ...held].join(), indices, draws, owned, held);
    const ours = side(ourOwned, ourHeld), theirs = side(theirOwned, theirHeld);
    // Match board.deck_inputs, including the order of floating-point operations.
    const count = (size / 40) * 40, blind = hidden / 3;
    const deck = [(count + blind * 3) / catalog.length, blind, count / catalog.length,
                  ...points, ...ours.stats, ...theirs.stats];
    return { colors, gaps: ours.gaps.map((x, i) => x - theirs.gaps[i]), deck };
  };
}

function createPolicy({ spans, targets, noble_start, noble_choices, noble_action }) {
  const bases = [];
  for (const [kind, start, count, deltas] of spans) {
    for (let i = 0; i < count; i++) {
      for (const delta of deltas) bases.push([kind, start + i, delta]);
    }
  }
  if (bases.length * noble_choices !== noble_start) throw new Error("Invalid action table");
  const part = id => id >= noble_start ? noble_action : bases[Math.floor(id / noble_choices)];
  return cached(1024, request => {
    const [actions, nobles] = JSON.parse(request);
    const kinds = [new Map(), new Map(), new Map(), new Map()];
    actions.forEach((id, leaf) => {
      const [kind, target] = part(id);
      const group = kinds[kind];
      if (!group.has(target)) group.set(target, []);
      group.get(target).push(leaf);
    });
    const groups = [], variants = [], routes = [];
    kinds.forEach((group, kind) => {
      if (!group.size) return;
      const slots = [...group].sort((a, b) => a[0] - b[0]);
      groups.push([kind, slots]);
      for (const [target, leaves] of slots) {
        routes.push([kind, target, targets[target]]);
        if (leaves.length < 2) continue;
        const options = leaves.map(leaf => {
          const id = actions[leaf];
          const slot = id >= noble_start ? id - noble_start : (id % noble_choices) - 1;
          return [leaf, [slot < 0 ? -1 : nobles[slot], part(id)[2]]];
        });
        variants.push([Math.min(kind, 2), target, options]);
      }
    });
    return [actions.length, groups, variants, routes];
  });
}

export function createFeatures(tables) {
  const tiers = tables.catalog.map(createTier);
  const byTen = n => n / 10;
  function board([ids, nobleIds, bank, ourHeld, theirHeld, ourOwned, theirOwned,
                  ourScore, theirScore, actor, returning, choosing, sizes, masks, hidden]) {
    const cards = ids.map(id => tables.cards[id]);
    const costs = cards.map(row => row[0]);
    const bonuses = cards.map(row => row[1]);
    const features = cards.map(row => row[2]);
    const nobles = nobleIds.map(id => tables.nobles[id]);
    const requirements = nobles.map(row => row.slice(1));
    const levels = tiers.map((tier, i) => tier(masks[i], sizes[i], hidden[i], ourOwned, ourHeld, theirOwned, theirHeld));
    const base = [bank.slice(0, 5).map(n => n / 7), ourHeld.slice(0, 5).map(byTen), ourOwned.map(byTen),
                  theirHeld.slice(0, 5).map(byTen), theirOwned.map(byTen)];
    const columns = [...base, ...costs, ...bonuses, ...requirements, ...levels.map(x => x.colors), ...levels.map(x => x.gaps)];
    const colors = [0, 1, 2, 3, 4].map(i => columns.map(row => row[i]));
    const summary = [ourScore / 15, theirScore / 15, ourHeld[5] / 10, theirHeld[5] / 10,
                     ...sizes.map(n => n / 40), bank[5] / 7, actor, returning, choosing];
    return [colors, features, costs, bonuses, nobles, requirements, levels.map(x => x.deck), [summary]];
  }
  return { board, policy: createPolicy(tables) };
}
