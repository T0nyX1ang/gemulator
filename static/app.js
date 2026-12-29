"use strict";

const COLORS = ["white", "blue", "green", "red", "black"];
const TOKEN_COLORS = [...COLORS, "gold"];
const GEMS = {
  white: { name: "钻石", short: "白", color: "#ffffff" },
  blue: { name: "蓝宝石", short: "蓝", color: "#5885b0" },
  green: { name: "祖母绿", short: "绿", color: "#5e9175" },
  red: { name: "红宝石", short: "红", color: "#bd716b" },
  black: { name: "缟玛瑙", short: "黑", color: "#171c20" },
  gold: { name: "黄金", short: "金", color: "#bda05c" },
};
const $ = (selector) => document.querySelector(selector);
const icon = (name) =>
  `<svg aria-hidden="true"><use href="#i-${name}"/></svg>`;
const gemIcon = (color) =>
  `<svg class="gem-icon" data-gem="${color}" aria-hidden="true"><use href="#i-gem-${color}"/></svg>`;
const escapeHTML = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const gemStyle = (color) => `--gem:${GEMS[color].color}`;
const total = (tokens) => Object.values(tokens).reduce((a, b) => a + b, 0);
const cleanTokens = (tokens) =>
  Object.fromEntries(Object.entries(tokens).filter(([, value]) => value > 0));
let state = null;
let liveState = null;
let replay = null;
let replayTimer;
let replayRequest = 0;
let replayAnalysisTimer;
let replayAnalysisRequest = 0;
let replayAnalysisJob = null;
let showReplayScores = true;
let replaySelectedTokens = {};
let busy = false;
let recordInFlight = false;
let selectedTokens = {};
let lastTakeColor = null;
let pendingTake = null;
let pendingPurchase = null;
let focusedCard = null;
let toastTimeout;
let fetching = false;
let aiTimer;
let aiInFlight = false;
let aiControlInFlight = false;
let aiRestart = null;
let bonusAnchor = null;
let bonusHideTimer;
const AI_LEVEL_NAMES = {
  fast: "快速思考",
  standard: "标准思考",
  strong: "深度思考",
  extreme: "极限思考",
};
const AI_LEVEL_STORAGE = "gemulator.ai-level";

function savedAILevel(key) {
  try {
    const value = localStorage.getItem(`${AI_LEVEL_STORAGE}.${key}`);
    if (Object.hasOwn(AI_LEVEL_NAMES, value)) return value;
  } catch {
    // Games remain playable when browser storage is unavailable.
  }
  return null;
}

function saveAILevel(key, value) {
  try {
    localStorage.setItem(`${AI_LEVEL_STORAGE}.${key}`, value);
  } catch {
    // The selected level remains in the current game or replay.
  }
}

let replayAILevel = savedAILevel("replay") || "extreme";

function preferredAILevels(current) {
  return current.ai_levels.map((level, seat) => savedAILevel(seat) || level);
}

function isAITurn() {
  return state?.controllers?.[state.current_player] === "ai";
}

function aiTurnLocked() {
  return isAITurn() || aiInFlight || state?.ai_thinking;
}

function aiLevel(player) {
  return state.ai_levels?.[player] || state.ai_level || "strong";
}

function renderAIControls() {
  const controllers = state.controllers || ["human", "ai"];
  const hasAI = controllers.includes("ai");
  $("#ai-toolbar").hidden = !hasAI || Boolean(replay);
  const mode = controllers.every((c) => c === "ai")
    ? "AI 自战"
    : hasAI
      ? "人机对战"
      : "人人对战";
  $("#game-edition").textContent = mode;
  if (!hasAI) return;
  const levels = controllers.flatMap((controller, player) =>
    controller === "ai"
      ? [
          `${player === 0 ? "先手" : "后手"}：${AI_LEVEL_NAMES[aiLevel(player)]}`,
        ]
      : [],
  );
  $("#ai-mode-label").textContent = `${mode} · ${levels.join(" · ")}`;
  controllers.forEach((controller, player) => {
    $(`#ai-level-field-${player}`).hidden = controller !== "ai";
    const select = $(`#ai-level-${player}`);
    if (!aiControlInFlight) select.value = aiLevel(player);
    select.disabled = aiControlInFlight || Boolean(replay) || state.phase === "finished";
  });
  $("#ai-status").textContent =
    aiControlInFlight
      ? "正在更新 AI 设置…"
      : state.phase === "finished"
      ? "对局已结束"
      : aiInFlight || state.ai_thinking
        ? "AI 正在分析局面，可随时暂停"
        : state.ai_running
          ? isAITurn()
            ? "即将进行下一步"
            : "等待你的行动"
          : "自动对局已暂停，可逐步观战";
  $("#ai-toggle-button").textContent = state.ai_running
    ? "暂停 AI"
    : "开始自动对局";
  $("#ai-toggle-button").disabled = state.phase === "finished" || aiControlInFlight;
  const stepDisabled =
    state.phase === "finished" ||
    !isAITurn() ||
    aiInFlight ||
    state.ai_thinking ||
    aiControlInFlight ||
    state.ai_running;
  for (const button of document.querySelectorAll("#ai-step-button, #board-ai-step")) {
    button.disabled = stepDisabled;
  }
  const recent = (state.last_ai || [])
    .map((decision, player) => ({ decision, player }))
    .filter((item) => item.decision)
    .sort((a, b) => b.decision.turn - a.decision.turn)[0];
  $("#ai-analysis").hidden = !recent;
  const actions = recent ? recent.decision.parts ?? [recent.decision.explanation] : [];
  $("#ai-last-decision").textContent = actions
    .map(action => `${state.players[recent.player].name}：${action}`)
    .join("\n");
  const effects = recent?.decision.effects || [];
  const list = $("#ai-last-effects");
  list.hidden = !effects.length;
  list.replaceChildren(...effects.map(text => {
    const [label, detail] = text.split(" · ");
    const row = document.createElement("li");
    const tag = document.createElement("strong");
    tag.textContent = label;
    row.append(tag, detail);
    return row;
  }));
  const stats = recent?.decision.stats || {};
  $("#ai-last-stats").textContent = [
    Number.isFinite(stats.nodes)
      ? `推演 ${stats.nodes.toLocaleString("zh-CN")} 个局面`
      : "",
    Number.isFinite(stats.elapsed_ms)
      ? `耗时 ${(stats.elapsed_ms / 1000).toLocaleString("zh-CN", { maximumFractionDigits: 2 })} 秒`
      : "",
  ].filter(Boolean).join(" · ");
}

function scheduleAI() {
  clearTimeout(aiTimer);
  if (aiRestart && (!state || state.id !== aiRestart.gameId ||
      state.session_id !== aiRestart.sessionId || state.turn !== aiRestart.turn ||
      state.current_player !== aiRestart.player)) aiRestart = null;
  const automatic = state?.ai_running;
  if (
    !replay &&
    state &&
    state.phase !== "finished" &&
    (automatic || aiRestart) &&
    isAITurn() &&
    !aiInFlight &&
    !aiControlInFlight &&
    !state.ai_thinking &&
    !busy
  ) {
    aiTimer = setTimeout(() => {
      aiRestart = null;
      playAIStep(Boolean(automatic));
    }, 400);
  }
}

// Measure Georgia's digit bounds in em so the centering offsets scale with the font.
function measureCostDigits() {
  const context = document.createElement("canvas").getContext("2d");
  if (!context) return [];
  const size = 100;
  context.font = `600 ${size}px Georgia, serif`;
  context.textAlign = "center";
  return Array.from("0123456789", (digit) => {
    const ink = context.measureText(digit);
    const x = (ink.actualBoundingBoxLeft - ink.actualBoundingBoxRight) / (2 * size);
    const y = (ink.actualBoundingBoxAscent - ink.actualBoundingBoxDescent) / (2 * size);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return digit;
    return `<svg class="cost-number" aria-hidden="true"><text x="50%" y="50%" dx="${x}em" dy="${y}em" text-anchor="middle">${digit}</text></svg>`;
  });
}

const costDigits = measureCostDigits();

function cardCount(color, count) {
  return `${GEMS[color].name}卡牌 x${count}`;
}

function costChips(cost, { centered = false, cards = false } = {}) {
  return TOKEN_COLORS.filter((c) => cost[c] > 0)
    .map((c) => {
      const title = cards ? "" : ` title="${GEMS[c].name} ×${cost[c]}"`;
      const label = cards ? `${GEMS[c].name}卡牌 ${cost[c]} 张` : `${GEMS[c].name} ${cost[c]} 枚`;
      return `<span class="cost-chip" data-color="${c}" style="${gemStyle(c)}"${title} aria-label="${label}">${centered ? costDigits[cost[c]] ?? cost[c] : cost[c]}</span>`;
    })
    .join("");
}

function formatAIScore(value) {
  return `${value > 0 ? "+" : ""}${value.toFixed(1)}`;
}

function checkmateDepthLabel(depth = 1) {
  return ["", "一步", "两手", "三手", "四手"][depth] || `${depth} 手`;
}

function formatAIVisits({ visits }) {
  if (!Number.isInteger(visits) || visits < 0) return "";
  return `访问 ${visits} 次`;
}

function formatWinProbability(value, exact = false) {
  if (!exact && value > 0.9995) return ">99.9%";
  if (!exact && value < 0.0005) return "<0.1%";
  return `${(value * 100).toFixed(1)}%`;
}

function formatReplayScore(item) {
  if (!Number.isFinite(item.score)) return "未估值";
  const score = formatAIScore(item.score);
  if (!item.forced_win && score === "+100.0") return "≥99.9";
  if (!item.forced_loss && score === "-100.0") return "≤-99.9";
  return score;
}

function formatActionScore(item) {
  return [formatReplayScore(item), actionWinRate(item), formatAIVisits(item)].filter(Boolean).join(" · ");
}

function actionWinRate(item) {
  return Number.isFinite(item?.win_probability)
    ? `胜率 ${formatWinProbability(item.win_probability, item.forced_win || item.forced_loss)}`
    : "";
}

function replayRating(id, deck = false) {
  if (
    !replay ||
    replay.stage === "return" ||
    replay.loading ||
    replay.playing ||
    !showReplayScores ||
    replay.analysisStatus !== "ready"
  )
    return null;
  const item = (deck ? replay.analysis.decks : replay.analysis.cards)?.[id];
  return item?.kind === "action" ? item : null;
}

function cardRatingOptions(item) {
  return Object.entries(item.alternatives || {}).sort(
    ([a], [b]) => Number(b === item.best_action) - Number(a === item.best_action),
  );
}

function deckFaceMarkup(level) {
  return `<span class="deck-info">
    <span class="deck-level">LEVEL ${"I".repeat(level)}</span>
    <span class="deck-count">剩 ${state.deck_counts[level]} 张</span>
  </span>`;
}

function ratingMarkup(id, deck = false) {
  const item = replayRating(id, deck);
  if (!item || item.score === null) return "";
  const label = deck
    ? "盲抽"
    : item.best_action === "buy" ? "购买" : "预留";
  const ratedAction = item.alternatives?.[item.best_action] ?? item;
  const summary = `${label} ${formatActionScore(ratedAction)}`;
  const choices = cardRatingOptions(item)
    .map(
      ([action, alternative]) =>
        `${action === "buy" ? "购买评分" : "预留评分"} ${formatActionScore(alternative)}`,
    )
    .join("；");
  const description =
    choices ||
    (deck
      ? "按未知牌抽样计算，不使用真实牌堆顺序。"
      : "当前可执行操作的搜索评分。");
  const displayScore = formatReplayScore(ratedAction);
  const visits = Number.isInteger(ratedAction.visits)
    ? `<small class="ai-card-visits">${ratedAction.visits}次</small>`
    : "";
  return `<span class="ai-card-rating" title="${escapeHTML(`${summary}；${description}`)}" aria-label="${escapeHTML(summary)}"><span>${label}</span><strong>${displayScore}</strong>${visits}</span>`;
}

function purchaseCostMarkup(cost, recommended) {
  if (!cost) return "";
  const title = recommended ? "购买方案" : "已购卡牌抵扣后的费用";
  const contents = total(cost) ? costChips(cost, { centered: true }) : '<span class="detail-caption">无需支付宝石</span>';
  return `<div class="detail-section-label">${title}</div><div class="detail-costs">${contents}</div>`;
}

function refreshRatingBadges() {
  document
    .querySelectorAll(".ai-card-rating")
    .forEach((element) => element.remove());
  document
    .querySelectorAll(".gem-card[data-card-id]")
    .forEach((element) =>
      element.insertAdjacentHTML(
        "beforeend",
        ratingMarkup(element.dataset.cardId),
      ),
    );
  document
    .querySelectorAll("#market .deck[data-level], #card-detail .deck[data-level]")
    .forEach((element) =>
      element.insertAdjacentHTML(
        "beforeend",
        ratingMarkup(element.dataset.level, true),
      ),
    );
  $("#card-ai-details")?.remove();
  const preview = $("#card-detail :is(.gem-card[data-card-id], .deck[data-level])");
  const deck = preview?.dataset.level;
  const item = preview ? replayRating(deck ?? preview.dataset.cardId, Boolean(deck)) : null;
  const purchaseCost = $("#card-purchase-cost");
  if (purchaseCost) {
    const recommended = item?.alternatives?.buy?.action.payment;
    purchaseCost.innerHTML = purchaseCostMarkup(recommended ?? focusedCard?.discounted_cost, Boolean(recommended));
  }
  if (item) {
    const labels = { blind: "盲抽评分", buy: "购买评分", reserve: "预留评分" };
    const choices = (deck ? [["blind", item]] : cardRatingOptions(item))
      .map(
        ([action, value]) =>
          `<div class="card-ai-option"><span>${labels[action]}：${formatActionScore(value)}</span></div>`,
      )
      .join("");
    $("#card-detail").insertAdjacentHTML(
      "beforeend",
      `<div id="card-ai-details" class="card-ai-details"><strong>${AI_LEVEL_NAMES[replay.analysis.level]}评估</strong>${choices}</div>`,
    );
  }
}

function buyableMarker(cardId) {
  return !isAITurn() && !pendingTake && !pendingPurchase && state?.phase === "action" && state.legal_actions.buy.includes(cardId)
    ? '<span class="buyable-marker" title="可购买">可购买</span>'
    : "";
}

function cardMarkup(
  card,
  { interactive = true, publicView = false } = {},
) {
  const description = escapeHTML(card.description);
  const tag = interactive ? "button" : "div";
  const selected = interactive && card.id === pendingPurchase?.card.id;
  return `<${tag} class="gem-card${selected ? " is-purchase-selected" : ""}" data-card-id="${card.id}" data-bonus="${card.bonus}" style="${gemStyle(card.bonus)}" ${interactive ? `${publicView ? "data-public-card" : "data-card"}="${card.id}" aria-label="${description}${selected ? "，已选购买" : ""}"` : ""}>
    <span class="card-top"><span class="card-points"><strong>${card.points}</strong><small>声望</small></span><span class="card-bonus" title="${GEMS[card.bonus].name}卡牌">${gemIcon(card.bonus)}</span></span>
    <span class="card-center"><span class="card-level">LEVEL ${["", "Ⅰ", "Ⅱ", "Ⅲ"][card.level]}</span>${buyableMarker(card.id)}</span>
    <span class="card-cost">${costChips(card.cost, { centered: true })}</span>
    ${ratingMarkup(card.id)}
  </${tag}>`;
}

function nobleMarkup(noble, choice = false) {
  const player = state.players[state.viewer];
  const colors = COLORS.filter(c => noble.requirements[c]);
  const requirements = colors.map(c => cardCount(c, noble.requirements[c])).join("、");
  const missing = colors
    .filter(c => noble.requirements[c] > player.bonuses[c])
    .map(c => cardCount(c, noble.requirements[c] - player.bonuses[c]));
  const progress = missing.length ? `还需 ${missing.join("、")}` : "已满足来访条件";
  const tag = choice ? "button" : "div";
  return `<${tag} class="noble${missing.length ? "" : " eligible"}${choice ? " noble-choice" : ""}" title="来访条件：${requirements}&#10;${progress}&#10;获得 3 点声望" ${choice ? `data-noble="${noble.id}"` : ""}>
    <span class="noble-name">${icon("crown")}${escapeHTML(noble.name)}</span>
    <div class="noble-cost">${costChips(noble.requirements, { centered: true, cards: true })}</div>
    <span class="noble-points"><strong>3</strong><span>声望</span></span>
  </${tag}>`;
}

function reservedMarkup(player) {
  const known = new Set(player.public_reserved.map((card) => card.id));
  const blind = player.reserved.filter((card) => !known.has(card.id));
  const own = player.id === state.viewer;
  const publicCards = player.public_reserved.map((card) =>
    cardMarkup(card, { publicView: !own }),
  );
  const blindCards = blind.map((card) => {
    if (own && !card.hidden) return cardMarkup(card);
    return `<div class="reserve-slot reservation-back" data-level="${card.level}" role="img" aria-label="${card.level} 级盲预留，牌面保密"><span class="reserve-back-mark" aria-hidden="true">${["", "Ⅰ", "Ⅱ", "Ⅲ"][card.level]}</span><span>${card.level} 级盲预留</span></div>`;
  });
  const empty = Array.from({ length: Math.max(0, 3 - player.reserved.length) },
    () => '<div class="reserve-slot reserve-empty" aria-label="空预留席"><span>空席</span></div>');
  return [...publicCards, ...blindCards, ...empty].join("");
}

function showGameResult() {
  return state.phase === "finished" && (!replay || replay.step > state.history_length);
}

function playerTokenMarkup(color, count, { attribute, selected, disabled } = {}) {
  const tag = attribute ? "button" : "span";
  const name = GEMS[color].name;
  const verb = attribute === "data-return-color" ? "归还" : "调整支付";
  const action = attribute
    ? `type="button" ${attribute}="${color}" aria-label="${verb}${name}，持有${count}枚，已选${selected}枚" aria-pressed="${Boolean(selected)}" ${disabled ? "disabled" : ""}`
    : "";
  return `<${tag} class="small-token" data-token-color="${color}" style="${gemStyle(color)}" title="${name} ${count} 枚" ${action}><span class="coin">${gemIcon(color)}</span><span>${count}</span></${tag}>`;
}

function playerCounter(value, limit, label, classes = "") {
  return `<span class="score-value ${classes}"><strong>${value}</strong><span>/ ${limit}</span><span>${label}</span></span>`;
}

function renderPlayers() {
  hideBonusCards();
  const result = showGameResult();
  const returning = returnPreview();
  const purchase = pendingPurchase ? purchasePreview() : null;
  $("#players").innerHTML = state.players
    .map((player) => {
      const active =
        player.id === state.current_player && state.phase !== "finished";
      const winner = result && state.winners.includes(player.id);
      const preview = active ? returning : null;
      const paying = active ? purchase : null;
      const held = preview?.remaining ?? paying?.remaining ?? player.tokens;
      const count = total(held);
      const tokenClass = count > 10 ? "over-limit" : count >= 8 ? "near-limit" : "";
      const token = (color) => {
        if (preview?.held[color] > 0) return playerTokenMarkup(color, held[color], {
          attribute: "data-return-color", selected: selectedTokens[color] || 0, disabled: !canSelectReturn(color, preview),
        });
        if (paying?.adjustable.includes(color)) return playerTokenMarkup(color, held[color], {
          attribute: "data-payment-color", selected: paying.payment[color],
        });
        return playerTokenMarkup(color, held[color]);
      };
      return `<section class="player-panel${active ? " active" : ""}" data-player="${player.id}" aria-label="${escapeHTML(player.name)}的信息">
      ${active ? '<span class="turn-tag">当前回合</span>' : winner ? '<span class="turn-tag">获胜者</span>' : ""}
      <div class="player-top"><span class="avatar">${player.id === 0 ? "Ⅰ" : "Ⅱ"}</span><div><div class="player-name">${escapeHTML(player.name)}</div><div class="player-position">${state.controllers?.[player.id] === "ai" ? "AI · " : ""}${player.id === 0 ? "先手商人" : "后手商人"}</div></div></div>
      <div class="player-score">${playerCounter(player.score, 15, "声望")}${playerCounter(count, 10, "宝石", `token-total ${tokenClass}`)}</div>
      <div class="player-resources">
        <div class="mini-label">已购卡牌</div>
        <div class="bonus-row">${COLORS.map((c) => `<button class="bonus-box" data-color="${c}" data-bonus-color="${c}" data-bonus-player="${player.id}" style="${gemStyle(c)}" aria-label="${escapeHTML(player.name)}已购${GEMS[c].name}卡牌 ${player.bonuses[c]} 张，查看已购卡牌" aria-expanded="false" aria-controls="bonus-cards-popover"><span class="bonus-value">${player.bonuses[c]}</span></button>`).join("")}</div>
        <div class="mini-label">持有宝石</div><div class="mini-label gold-label">黄金</div>
        <div class="token-row">${TOKEN_COLORS.map(token).join("")}</div>
      </div>
      <div class="player-reservations"><div class="mini-label"><span>预留卡牌</span><span>${player.reserved.length} / 3</span></div><div class="player-reserved-cards">${reservedMarkup(player)}</div></div>
      <div class="player-footer"><div class="noble-owned">${player.nobles.length ? `${icon("crown")}已获 ${player.nobles.length} 位贵族来访` : ""}</div><button class="text-button collection-button" data-collection="${player.id}">发展卡 ${player.card_count} 张<span class="collection-arrow" aria-hidden="true"> ↗</span></button></div>
    </section>`;
    })
    .join("");
}

function hideBonusCards() {
  clearTimeout(bonusHideTimer);
  bonusAnchor?.setAttribute("aria-expanded", "false");
  bonusAnchor = null;
  $("#bonus-cards-popover").hidden = true;
}

function positionBonusCards() {
  const popover = $("#bonus-cards-popover");
  if (!bonusAnchor?.isConnected || popover.hidden) return;
  const anchor = bonusAnchor.getBoundingClientRect();
  const panel = bonusAnchor.closest(".player-panel").getBoundingClientRect();
  popover.style.maxHeight = `${Math.min(640, innerHeight - 24)}px`;
  const box = popover.getBoundingClientRect();
  let left = panel.right + 10;
  let top = anchor.top;
  if (left + box.width > innerWidth - 12) left = panel.left - box.width - 10;
  if (left < 12) {
    left = anchor.left;
    const below = innerHeight - anchor.bottom - 24;
    const above = anchor.top - 24;
    const space = Math.max(100, below >= above ? below : above);
    popover.style.maxHeight = `${Math.min(640, space)}px`;
    top = below >= above ? anchor.bottom + 10 : anchor.top - Math.min(box.height, space) - 10;
  }
  const height = popover.getBoundingClientRect().height;
  popover.style.left = `${Math.max(12, Math.min(left, innerWidth - box.width - 12))}px`;
  popover.style.top = `${Math.max(12, Math.min(top, innerHeight - height - 12))}px`;
}

function showBonusCards(anchor) {
  clearTimeout(bonusHideTimer);
  const popover = $("#bonus-cards-popover");
  if (bonusAnchor === anchor && !popover.hidden) return;
  bonusAnchor?.setAttribute("aria-expanded", "false");
  bonusAnchor = anchor;
  const player = state.players[Number(anchor.dataset.bonusPlayer)];
  const color = anchor.dataset.bonusColor;
  const cards = player.cards.filter((card) => card.bonus === color);
  popover.innerHTML = `<div class="bonus-popover-heading"><strong id="bonus-cards-title">${escapeHTML(player.name)} · ${GEMS[color].name}卡牌 · ${cards.length} 张</strong><button class="text-button" data-close-bonus aria-label="关闭已购卡牌">×</button></div><div class="bonus-preview-cards">${cards.length ? cards.map((card) => cardMarkup(card, { interactive: false })).join("") : '<p class="collection-empty">尚未购买此颜色的发展卡</p>'}</div>`;
  anchor.setAttribute("aria-expanded", "true");
  popover.hidden = false;
  positionBonusCards();
}

function scheduleBonusHide() {
  clearTimeout(bonusHideTimer);
  bonusHideTimer = setTimeout(hideBonusCards, 180);
}

function renderBoard() {
  const choosing = state.phase === "choose_noble" && !replay && !isAITurn();
  $("#nobles").innerHTML = state.nobles.length
    ? state.nobles.map((n) => nobleMarkup(n, choosing && state.eligible_nobles.includes(n.id))).join("")
    : '<div class="empty-slot">贵族均已来访</div>';
  $("#market").innerHTML = [3, 2, 1]
    .map((level) => {
      const cards = state.market[level];
      const canReserve =
        !isAITurn() && !pendingTake && !pendingPurchase && state.phase === "action" &&
        state.legal_actions.reserve_deck.includes(level);
      const label = replay ? `查看 ${level} 级盲抽牌堆` : `盲抽预留 ${level} 级卡牌`;
      return `<div class="market-row" aria-label="${level}级发展卡"><button class="deck" data-level="${level}" ${canReserve || replay ? "" : "disabled"} aria-label="${label}，剩余 ${state.deck_counts[level]} 张" title="${label}">
        ${deckFaceMarkup(level)}
        ${ratingMarkup(String(level), true)}
      </button>${cards.map((card) => cardMarkup(card)).join("")}${'<div class="empty-slot">已售罄</div>'.repeat(4 - cards.length)}</div>`;
    })
    .join("");
}

function renderTurnHeading() {
  const heading = $("#turn-heading");
  const finished = state.phase === "finished";
  const result = showGameResult();
  if (finished) {
    const title = result ? "对局结束" : replay.step === 0 ? "初始局面" : "最后一步";
    $(".action-panel").setAttribute("aria-label", result ? "对局结果" : title);
    heading.innerHTML = `
      <h2><span class="turn-light"></span><span>${title}</span>${replay ? '<small>复盘</small>' : ""}</h2>
      ${replay ? "" : `<button class="button primary" data-new-game>再来一局 ${icon("reset")}</button>`}`;
    return;
  }
  $(".action-panel").setAttribute("aria-label", "宝石选择与回合操作");
  const player = state.players[state.current_player];
  const finalRound = state.final_round
    ? '<span class="final-round-banner">最后一轮</span>'
    : "";
  heading.innerHTML = `
    <h2><span class="turn-light"></span><span>${escapeHTML(player.name)}的回合</span>${replay ? '<small>复盘</small>' : ""}</h2>
    <div class="game-meta">
      <span class="round-indicator" id="round-indicator">第 ${state.round} 轮</span>
      ${finalRound}
    </div>`;
}

function isValidTake() {
  const cleaned = cleanTokens(selectedTokens);
  return state.legal_actions.take.some((action) =>
    TOKEN_COLORS.every((c) => (action[c] || 0) === (cleaned[c] || 0)),
  );
}

function canTakePair(color) {
  return state.legal_actions.take.some(
    (action) => action[color] === 2 && total(action) === 2,
  );
}

function differentTakeCount() {
  return Math.min(3, COLORS.filter((color) => state.bank[color] > 0).length);
}

function confirmTake() {
  if (replay || busy || pendingTake || pendingPurchase || state?.phase !== "action" || isAITurn() || !isValidTake()) return;
  const tokens = cleanTokens(selectedTokens);
  const command = { action: "take", tokens };
  const excess = total(state.players[state.current_player].tokens) + total(tokens) - 10;
  if (excess <= 0) {
    act(command);
    return;
  }
  pendingTake = command;
  selectedTokens = {};
  lastTakeColor = null;
  render();
}

function resetActionSelection() {
  pendingTake = null;
  pendingPurchase = null;
  selectedTokens = {};
  lastTakeColor = null;
}

function canUndoAction() {
  return !replay && !isAITurn() && state.phase === "action" &&
    Boolean(pendingTake || pendingPurchase || total(selectedTokens));
}

function undoActionMarkup() {
  if (aiTurnLocked()) return "";
  return `<button id="undo-action" class="button outline take-button" ${canUndoAction() ? "" : "disabled"}>撤回动作 ${icon("reset")}</button>`;
}

function returnPreview() {
  if (replay || (!pendingTake && state.phase !== "return_tokens") || isAITurn()) return null;
  const taken = pendingTake?.tokens ?? {};
  const original = state.players[state.current_player].tokens;
  const held = Object.fromEntries(TOKEN_COLORS.map((color) => [color, original[color] + (taken[color] || 0)]));
  const remaining = Object.fromEntries(TOKEN_COLORS.map((color) => [color, held[color] - (selectedTokens[color] || 0)]));
  return { taken, held, remaining, excess: total(held) - 10, selected: total(selectedTokens) };
}

function canSelectReturn(color, preview) {
  return preview.held[color] > 0 && (preview.excess === 1 || selectedTokens[color] > 0 || preview.selected < preview.excess);
}

function bankTokenMarkup(color, { attribute, selected, stock, disabled, label, title = label, countHint }) {
  return `<button class="bank-token${selected ? " is-selected" : ""}" ${attribute}="${color}" style="${gemStyle(color)}" ${disabled ? "disabled" : ""} title="${title}" aria-label="${label}" aria-pressed="${Boolean(selected)}">
    <span class="coin">${gemIcon(color)}</span>
    ${selected ? `<span class="selected-number">${selected}</span>` : ""}
    <span class="bank-name">${GEMS[color].name}</span>
    <span class="bank-quantity">${stock}${countHint ? `<small class="bank-count-hint">${countHint}</small>` : ""}</span>
  </button>`;
}

function renderReturn(body, preview) {
  const choices = TOKEN_COLORS.map((color) => {
    const selected = selectedTokens[color] || 0;
    const stock = state.bank[color] - (preview.taken[color] || 0) + selected;
    const held = preview.remaining[color];
    return bankTokenMarkup(color, {
      attribute: "data-return-color",
      selected,
      stock,
      disabled: !canSelectReturn(color, preview),
      label: `归还${GEMS[color].name}，库存${stock}，持有${held}，已选${selected}`,
      countHint: `持有${held}`,
    });
  }).join("");
  body.className = "action-body take-action";
  body.innerHTML = `<div class="bank-grid">${choices}</div>
    <div class="take-footer"><div class="selection-summary">需归还 ${preview.selected} / ${preview.excess} 枚</div>
    ${undoActionMarkup()}
    <button id="return-confirm" class="button primary take-button" ${preview.selected === preview.excess ? "" : "disabled"}>确认归还 ${icon("arrow")}</button></div>`;
}

function paymentBounds(color) {
  const { card, payment } = pendingPurchase;
  const held = state.players[state.current_player].tokens;
  // The other colors are fixed, so any reduction here comes out of the remaining gold.
  return {
    min: Math.max(0, payment[color] + payment.gold - held.gold),
    max: Math.min(card.discounted_cost[color], held[color]),
  };
}

function purchasePreview() {
  const { payment } = pendingPurchase;
  const held = state.players[state.current_player].tokens;
  const remaining = Object.fromEntries(TOKEN_COLORS.map((color) => [color, held[color] - payment[color]]));
  const adjustable = COLORS.filter((color) => {
    const { min, max } = paymentBounds(color);
    return min < max;
  });
  return { payment, remaining, adjustable };
}

function renderPurchase(body) {
  const { payment, remaining, adjustable } = purchasePreview();
  const choices = TOKEN_COLORS.map((color) => {
    const stock = state.bank[color] + payment[color];
    return bankTokenMarkup(color, {
      attribute: "data-payment-color",
      selected: payment[color],
      stock,
      disabled: !adjustable.includes(color),
      label: `支付${GEMS[color].name}${payment[color]}枚，库存${stock}，持有${remaining[color]}`,
      countHint: `持有${remaining[color]}`,
    });
  }).join("");
  const atDefault = TOKEN_COLORS.every((color) => payment[color] === pendingPurchase.card.suggested_payment[color]);
  body.className = "action-body take-action";
  body.innerHTML = `<div class="bank-grid">${choices}</div>
    <div class="take-footer"><div class="selection-summary"><span>消耗 <strong>${total(payment)}</strong> 枚</span><button id="reset-payment" class="clear-selection" ${atDefault ? "disabled" : ""}>恢复默认</button></div>
    ${undoActionMarkup()}
    <button id="purchase-confirm" class="button primary take-button">确认购买 ${icon("arrow")}</button></div>`;
}

function isValidReplayTake() {
  if (!replay || state.phase !== "action") return false;
  const colors = Object.keys(cleanTokens(replaySelectedTokens));
  if (
    !colors.length ||
    colors.some(
      (color) =>
        !COLORS.includes(color) ||
        replaySelectedTokens[color] > state.bank[color],
    )
  )
    return false;
  if (colors.length === 1 && replaySelectedTokens[colors[0]] === 2)
    return state.bank[colors[0]] >= 4;
  return (
    colors.length === differentTakeCount() &&
    colors.every((color) => replaySelectedTokens[color] === 1)
  );
}

function takeBankMarkup(tokens, enabled = true) {
  const pairSelected = Object.values(tokens).includes(2);
  const attribute = replay ? "data-replay-color" : "data-color";
  return TOKEN_COLORS.map((color) => {
    const selected = tokens[color] || 0;
    const stock = state.bank[color];
    const remaining = stock - selected;
    // Use the stock before selection for legality, including when the last gem is selected.
    const disabled = !enabled || color === "gold" || stock === 0;
    const canPair = color !== "gold" && (replay ? stock >= 4 : canTakePair(color));
    const hint =
      color === "gold"
        ? "黄金只能通过预留卡牌获得"
        : pairSelected && !selected
          ? "点击后切回异色各一枚"
          : canPair
            ? "连续点击两次可选取同色 2 枚"
            : "库存不足 4 枚，不能取同色 2 枚";
    const label = `${replay ? "模拟选择" : ""}${GEMS[color].name}，剩余库存${remaining}，已选${selected}${canPair ? "，可取同色两枚" : ""}`;
    return bankTokenMarkup(color, { attribute, selected, stock: remaining, disabled, label, title: hint, countHint: canPair ? "可取2" : "" });
  }).join("");
}

function renderReplayTakeSelector(body) {
  body.className = "action-body replay-take-panel";
  const enabled =
    state.phase === "action" && !replay.loading && !replay.playing;
  body.innerHTML = `<div class="bank-grid">${takeBankMarkup(replaySelectedTokens, enabled)}</div>
    <div class="take-footer">
      <div class="selection-summary"><span>模拟选择 <strong>${total(replaySelectedTokens)}</strong> 枚</span><button id="replay-take-clear" class="clear-selection" ${enabled ? "" : "disabled"}>清空</button></div>
      <span class="simulation-note">仅模拟，不落子<span>，选择颜色后显示评分</span></span>
      <div id="replay-take-value" class="replay-take-value" role="status" aria-live="polite" hidden></div>
    </div>`;
  renderReplayTakeValue();
}

function renderReplayTakeValue() {
  const result = $("#replay-take-value");
  if (!replay || !result) return;
  const ready = showReplayScores && !replay.loading && !replay.playing &&
    replay.analysisStatus === "ready" && isValidReplayTake();
  const option = ready && replay.analysis.take_options.find((item) =>
    TOKEN_COLORS.every((color) =>
      (item.action.tokens[color] || 0) === (replaySelectedTokens[color] || 0),
    ),
  );
  result.hidden = !option;
  if (!option) {
    result.replaceChildren();
    return;
  }
  const returns = option.action.return_tokens;
  const details = [actionWinRate(option), formatAIVisits(option)].filter(Boolean).join(" · ");
  const message = `<div class="replay-take-score-line"><strong id="replay-take-score">${formatReplayScore(option)}</strong> ${details}</div>
    <div class="replay-take-returns">${returns ? `<span>建议归还</span>${costChips(returns)}` : "无需归还宝石"}</div>`;
  result.title = `${AI_LEVEL_NAMES[replay.analysis.level]} · ${state.players[replay.analysis.actor].name}的行动 · 组合评分`;
  if (result.innerHTML !== message) result.innerHTML = message;
}

function selectTakeToken(tokens, color, canPair) {
  const pair = COLORS.find((c) => tokens[c] === 2);
  if (pair) return pair === color ? {} : { [pair]: 1, [color]: 1 };
  if (tokens[color]) {
    if (Object.keys(tokens).length === 1 && canPair) return { [color]: 2 };
    delete tokens[color];
  } else if (total(tokens) < differentTakeCount()) {
    tokens[color] = 1;
  } else {
    toast(`最多选择 ${differentTakeCount()} 种颜色，请先取消一种。`);
  }
  return tokens;
}

function selectReplayToken(color, consecutive) {
  if (
    !replay ||
    replay.loading ||
    replay.playing ||
    state.phase !== "action" ||
    !COLORS.includes(color) ||
    !state.bank[color]
  )
    return;
  replaySelectedTokens = selectTakeToken(replaySelectedTokens, color, consecutive && state.bank[color] >= 4);
  renderAction();
}

function bankStockMarkup() {
  return `<div class="bank-grid">${TOKEN_COLORS.map((c) => `<span class="bank-token" style="${gemStyle(c)}"><span class="coin">${gemIcon(c)}</span><span class="bank-name">${GEMS[c].name}</span><span class="bank-quantity">${state.bank[c]}</span></span>`).join("")}</div>`;
}

function renderAction() {
  const body = $("#action-body");
  body.className = "action-body";
  if (state.phase === "finished") {
    if (!showGameResult()) {
      body.innerHTML = bankStockMarkup();
      return;
    }
    const tied = state.winners.length > 1;
    const winners = state.winners.map((i) => escapeHTML(state.players[i].name)).join("与");
    const [first, second] = state.players;
    const reason = tied ? "声望与发展卡数量均相同，双方共享胜利。" :
      first.score === second.score ? "声望相同，购买发展卡更少的商人获胜。" : "双方已完成相同回合数，声望高者获胜。";
    body.innerHTML = `
      <div class="result-summary" role="status">
        <h3><span>${winners}</span>${tied ? "共享胜利" : "获胜"}</h3>
        <div class="result-score">${first.score} : ${second.score}</div>
        <p class="result-caption">${reason}</p>
      </div>`;
    return;
  }
  if (replay) {
    renderReplayTakeSelector(body);
    return;
  }
  if (pendingPurchase) {
    renderPurchase(body);
    return;
  }
  const preview = returnPreview();
  if (preview) {
    renderReturn(body, preview);
    return;
  }
  if (state.phase !== "action" || isAITurn()) {
    let status;
    if (isAITurn()) {
      status = aiInFlight || state.ai_thinking
        ? '<span class="thinking-dot"></span>AI 正在思考…'
        : state.ai_running
          ? "AI 即将落子"
          : '<button id="board-ai-step" class="button outline">AI 走一步</button>';
    } else {
      status = "请在下方选择一位贵族，获得 3 声望";
    }
    body.innerHTML = `<div class="take-footer">${undoActionMarkup()}${status}</div>${bankStockMarkup()}`;
    return;
  }
  const chosen = total(selectedTokens);
  const canTake = isValidTake();
  const passing = state.legal_actions.pass;
  body.className = "action-body take-action";
  body.innerHTML = `<div class="bank-grid">${takeBankMarkup(selectedTokens)}</div><div class="take-footer">
    ${passing ? "" : `<div class="selection-summary"><span>已选 <strong>${chosen}</strong> 枚</span><button id="clear-selection" class="clear-selection">清空</button></div>`}
    ${undoActionMarkup()}
    ${passing ? '<button id="pass-button" class="button subtle">跳过回合</button>' : `<button id="take-confirm" class="button primary take-button" ${canTake ? "" : "disabled"}>${canTake ? `拿取 ${chosen} 枚` : "确认拿取"}${icon("arrow")}</button>`}</div>`;
}

function replayEnd(game) {
  return game.history_length + Number(game.phase === "finished");
}

function replayEntry(game, step) {
  // F presents the result of the last action without recording another action.
  return step > game.history_length && game.phase === "finished"
    ? { step, player_id: null, message: game.result_message }
    : game.log[step];
}

function renderLog() {
  const current = liveState || state;
  const canJump = current.phase === "finished";
  $("#activity-count").textContent = `${current.history_length} 次操作`;
  $(".activity-caption").textContent =
    `${canJump ? "点击序号复盘" : "对局结束后可点击序号复盘"} · 全部操作可滚动查看`;
  const entries = [...current.log];
  if (canJump) entries.push(replayEntry(current, replayEnd(current)));
  $("#activity").innerHTML = entries
    .reverse()
    .map((entry) => {
      const selected = replay?.step === entry.step;
      const opening = selected && replay.stage === "return";
      const start = entry.step === 0;
      const finished = entry.step > current.history_length;
      const number = start ? "S" : finished ? "F" : String(entry.step).padStart(2, "0");
      const description = start ? "初始局面 S" : finished ? "最终局面 F" : `操作 ${entry.step}`;
      const name = entry.player_id === null ? "" : `<span class="activity-name">${escapeHTML(current.players[entry.player_id].name)}</span> · `;
      function row(message, part, active) {
        const label = part === "opening" ? " · 预留" : part === "return" ? " · 退币" : "";
        return `<div class="activity-line"><button class="activity-number" data-replay-step="${entry.step}" data-replay-part="${part}" aria-label="${canJump ? "复盘" : ""}${description}${label}" ${canJump ? "" : 'disabled title="对局结束后可跳转复盘"'} ${active ? 'aria-current="step"' : ""}>${number}</button><span>${name}${escapeHTML(message)}</span></div>`;
      }
      const rows = entry.parts
        ? row(entry.parts.slice(1).join("\n"), "return", selected && !opening)
          + row(entry.parts[0], "opening", opening)
        : row(entry.message, "turn", selected);
      return `<li class="${selected ? "selected-operation" : ""}">${rows}</li>`;
    })
    .join("");
  requestAnimationFrame(sizeTable);
}

function sizeTable() {
  const activity = $("#activity");
  const stacked = $(".action-column").getBoundingClientRect().top >= $("#nobles").getBoundingClientRect().bottom;
  if (stacked) {
    const messages = [...activity.children].slice(0, 5);
    if (messages.length) {
      const height = Math.ceil(
        messages[messages.length - 1].getBoundingClientRect().bottom -
          messages[0].getBoundingClientRect().top,
      );
      activity.style.setProperty("--activity-max-height", `${height}px`);
    } else activity.style.removeProperty("--activity-max-height");
    return;
  }
  const height = Math.max(230, Math.floor(
    $("#nobles").getBoundingClientRect().bottom - activity.getBoundingClientRect().top,
  ));
  activity.style.setProperty("--activity-max-height", `${height}px`);
}

function renderReplayControls() {
  $("#replay-toolbar").hidden = !replay;
  $("#replay-button").hidden = Boolean(replay);
  $("#new-game-button").disabled = Boolean(replay);
  if (!replay) return;
  const last = replayEnd(liveState);
  const returning = replay.stage === "return";
  const atEnd = replay.step >= last && !returning;
  const position = replay.step > liveState.history_length ? "最终局面" :
    `${replay.step === 0 ? "初始局面" : `操作 ${replay.step}`} / ${liveState.history_length}`;
  $("#replay-position").textContent =
    `${position}${replay.loading ? " · 加载中" : ""}`;
  $("#replay-range").max = last;
  $("#replay-range").value = replay.step;
  $("#replay-range").disabled = Boolean(replay.preparing);
  $("#replay-first").disabled = $("#replay-prev").disabled =
    replay.loading || replay.step === 0;
  $("#replay-next").disabled = $("#replay-last").disabled =
    replay.loading || atEnd;
  $("#replay-play").disabled =
    !replay.playing && (replay.loading || atEnd);
  $("#replay-play").textContent = replay.playing ? "暂停回放" : "自动回放";
  const entry = replayEntry(liveState, replay.step);
  // The return-phase board already shows the reservation, but the tokens are still held.
  $("#replay-operation").textContent = entry
    ? `${entry.player_id === null ? "" : `${liveState.players[entry.player_id].name} · `}${entry.parts?.[returning ? 0 : 1] ?? entry.message}`
    : "";
  renderReplayAnalysis();
}

function usesPublicAnalysis(analysis) {
  return (
    (analysis.information_scope ||
      (analysis.viewer === analysis.actor ? "actor" : "public")) === "public"
  );
}

function renderRatedMove(row, label, description, item) {
  const score = Number.isFinite(item?.score) ? formatReplayScore(item) : "";
  const winRate = actionWinRate(item);
  const visits = item ? formatAIVisits(item) : "";
  const metrics = [
    score && `<span class="replay-move-metric replay-move-score">评分 ${escapeHTML(score)}</span>`,
    winRate && `<span class="replay-move-metric replay-move-win-rate">${escapeHTML(winRate)}</span>`,
    visits && `<span class="replay-move-metric replay-move-visits">${escapeHTML(visits)}</span>`,
  ].filter(Boolean).join(" ");
  row.innerHTML = `<strong>${escapeHTML(label)}：</strong>${escapeHTML(description)} ${metrics}`;
}

function sameReplayAction(actual, best) {
  const a = actual.action;
  const b = best.action;
  if (["action", "card_id", "level", "noble_id"].some((key) => a[key] !== b[key])) return false;
  const defaultPayment = a.action === "buy" ? findCard(a.card_id)?.suggested_payment : null;
  const matchesTokens = (left, right) => TOKEN_COLORS.every((color) => (left?.[color] ?? 0) === (right?.[color] ?? 0));
  return matchesTokens(a.tokens, b.tokens)
    && matchesTokens(a.return_tokens, b.return_tokens)
    && matchesTokens(a.payment ?? defaultPayment, b.payment ?? defaultPayment)
    && actual.followups?.find((step) => step.action === "choose_noble")?.noble_id
      === best.followups?.find((step) => step.action === "choose_noble")?.noble_id;
}

function replayActualNote(actual, best) {
  if (!Number.isFinite(actual?.score) || !Number.isFinite(best?.score)) return "";
  if (sameReplayAction(actual, best)) return "本次行动与 AI 建议一致";
  const difference = best.score - actual.score;
  return Math.abs(difference) < 0.05
    ? "本次行动与 AI 建议评分相同"
    : `本次行动比 AI 建议${difference > 0 ? "低" : "高"} ${Math.abs(difference).toFixed(1)} 分`;
}

function renderReplayMoves() {
  renderWinRate();
  const box = $("#replay-moves");
  const returning = replay?.stage === "return";
  const available = replay && showReplayScores && !replay.loading && state.phase !== "finished";
  const entry = available && liveState.log[returning ? replay.step : replay.step + 1];
  const analysis = available && !replay.playing && replay.analysisStatus === "ready" ? replay.analysis : null;
  box.hidden = !entry && !analysis;
  if (box.hidden) return;

  const playerRow = $("#replay-actual");
  const bestRow = $("#replay-score-best");
  const played = entry && analysis?.actual_operation?.step === entry.step ? analysis.actual_operation : null;
  const actual = returning ? analysis?.return_decision?.actual : played?.opening ?? played;
  const decision = returning ? analysis?.return_decision : analysis;
  const recommendation = decision?.recommendation;
  const player = entry ? liveState.players[entry.player_id].name : "";
  playerRow.hidden = !entry;
  if (entry) {
    const message = returning ? entry.parts?.[1] ?? actual?.explanation ?? "" : entry.parts?.[0] ?? entry.message;
    renderRatedMove(playerRow, player, message, actual);
  }
  bestRow.hidden = !analysis;
  if (analysis) {
    renderRatedMove(bestRow, "AI 建议", recommendation?.explanation ?? "当前没有可按公开信息比较的具体行动。", recommendation);
  }
  box.querySelectorAll(".replay-alternative").forEach((row, index) => {
    const item = decision?.alternatives[index];
    row.hidden = !item;
    if (item) renderRatedMove(row, `AI 备选方案 ${index + 1}`, item.explanation, item);
    else row.replaceChildren();
  });
  const note = $("#replay-move-note");
  note.textContent = replayActualNote(actual, recommendation);
  note.hidden = !note.textContent;
}

function checkmateStepText({ action, explanation, reveal, parts }) {
  const draw = action.level ? "示例盲抽" : "示例补牌";
  const noble = action.followups?.find((choice) => choice.action === "choose_noble")?.noble_id;
  const revealed = reveal ? `${draw} ${reveal}` : "";
  const chosen = noble ? `贵族 ${noble}` : "";
  if (parts) {
    const player = state.players[action.player_id].name;
    const opening = [parts[0], revealed].filter(Boolean).join(" · ");
    const repayment = [parts[1], chosen].filter(Boolean).join(" · ");
    return `${opening}\n${player} ${repayment}`;
  }
  return [explanation, chosen, revealed].filter(Boolean).join(" · ");
}

function renderCheckmateAnalysis(checkmate) {
  const summary = $("#replay-checkmate-summary");
  const evidence = $("#replay-checkmate-evidence");
  const line = $("#replay-checkmate-line");
  const attack = checkmate?.attack;
  const openings = attack?.proven_actions ?? [];
  const proved = attack?.status === "checkmate" || openings.length > 0;
  const steps = proved ? attack.line ?? [] : [];
  let status = "";
  if (attack && attack.status !== "skipped" && (attack.status !== "checkmate" || !steps.length)) {
    const name = state.players[attack.attacker].name;
    if (proved && attack.reason === "time") {
      status = "存在必胜路线（因达到限时而未搜索完全）";
    } else if (attack.status === "no_checkmate") {
      status = `${name}在 ${attack.checked_depth} 手内无必胜策略`;
    } else if (attack.status === "checkmate") {
      status = `${name}${checkmateDepthLabel(attack.depth)}必胜`;
    } else {
      const reason = attack.reason === "time" ? "（达到限时）" : "";
      status = `${name}的必胜检查未判定${reason}`;
    }
  }
  summary.hidden = !status;
  summary.textContent = status;
  evidence.hidden = !steps.length && !openings.length;
  $("#replay-checkmate-evidence-title").textContent = !evidence.hidden
    ? `${state.players[attack.attacker].name} · ${steps.length ? `${checkmateDepthLabel(attack.depth)}必胜实例路线` : "已证实的必胜首着"}`
    : "";
  const showOpenings = openings.length > 1 || (!steps.length && openings.length > 0);
  $("#replay-checkmate-openings").hidden = !showOpenings;
  $("#replay-checkmate-first-actions").replaceChildren(...(showOpenings ? openings : []).map((opening) => {
    const element = document.createElement("li");
    element.textContent = checkmateStepText(opening);
    return element;
  }));
  line.replaceChildren(...steps.map((step) => {
    const element = document.createElement("li");
    const player = state.players[step.action.player_id].name;
    element.textContent = `${player} ${checkmateStepText(step)}`;
    return element;
  }));
}

function renderReplayAnalysis() {
  if (!replay) return;
  renderReplayTakeValue();
  renderReplayMoves();
  $("#replay-scores-toggle").checked = showReplayScores;
  $("#replay-ai-level").value = replayAILevel;
  $("#replay-scores-retry").hidden = replay.analysisStatus !== "error";
  $("#replay-score-result").hidden = true;
  const status = $("#replay-score-status");
  if (!showReplayScores) {
    status.textContent = "评分已隐藏。";
    return;
  }
  if (replay.loading) {
    status.textContent = "等待历史局面加载…";
    return;
  }
  if (replay.playing) {
    status.textContent = "自动回放时暂停评估，暂停回放后自动计算。";
    return;
  }
  if (state.phase === "finished") {
    status.textContent = "";
    return;
  }
  if (replay.analysisStatus === "error") {
    status.textContent = replay.analysisError;
    return;
  }
  if (replay.analysisStatus !== "ready") {
    status.textContent = `${$("#replay-ai-level").selectedOptions[0].textContent} · ${replay.stage === "return" ? "正在评估退币方案…" : "正在评估卡牌、宝石与盲抽选项…"}`;
    return;
  }
  const analysis = replay.analysis;
  const tacticalSearch = (count) => count ? ` + ${count} 次战术选招模拟` : "";
  if (replay.stage === "return") {
    const count = analysis.stats.return_simulations;
    status.textContent = count
      ? `${AI_LEVEL_NAMES[analysis.level]} · 退币 · ${count} 次模拟${tacticalSearch(analysis.stats.return_tactical_simulations)}${analysis.cached ? " · 已缓存" : ""}`
      : "当前没有退币评分。";
    if (analysis.return_decision?.checkmate) {
      $("#replay-score-result").hidden = false;
      renderCheckmateAnalysis(analysis.return_decision.checkmate);
    }
    return;
  }
  const visited = analysis.actions.filter((item) => item.visits > 0).length;
  const returnSearch = analysis.stats.return_simulations
    ? ` + ${analysis.stats.return_simulations} 次独立退币模拟${tacticalSearch(analysis.stats.return_tactical_simulations)}`
    : "";
  status.textContent = `${AI_LEVEL_NAMES[analysis.level]} · ${state.players[analysis.actor].name}的选择 · ${usesPublicAnalysis(analysis) ? "双方公开信息" : "行动方已知信息"} · ${analysis.stats.simulations} 次模拟${tacticalSearch(analysis.stats.tactical_simulations)}${returnSearch} · 已访问 ${visited}/${analysis.actions.length} 个候选 · ${analysis.stats.elapsed_ms} ms${analysis.cached ? " · 已缓存" : ""}`;
  $("#replay-score-result").hidden = false;
  renderCheckmateAnalysis(analysis.checkmate);
}

function invalidateReplayAnalysis() {
  clearTimeout(replayAnalysisTimer);
  replayAnalysisRequest++;
  if (replayAnalysisJob) {
    const job = replayAnalysisJob;
    replayAnalysisJob = null;
    job.controller.abort();
    api("/api/replay-analysis-cancel", {
      method: "POST",
      body: JSON.stringify(job.position),
    }).catch(() => {});
  }
  if (replay) {
    $("#replay-checkmate-evidence").open = false;
    replay.analysis = null;
    replay.analysisStatus = "idle";
    replay.analysisError = "";
  }
  refreshRatingBadges();
  renderReplayTakeValue();
  renderReplayMoves();
}

function scheduleReplayAnalysis() {
  clearTimeout(replayAnalysisTimer);
  if (
    !replay ||
    replay.loading ||
    replay.preparing ||
    replay.playing ||
    !showReplayScores ||
    state.phase === "finished"
  )
    return;
  replay.analysisStatus = "loading";
  renderReplayAnalysis();
  const context = replay,
    step = replayAnalysisStep(),
    level = replayAILevel,
    request = ++replayAnalysisRequest;
  replayAnalysisTimer = setTimeout(async () => {
    const position = {
      step,
      level,
      viewer: context.viewer,
      game_id: context.gameId,
      session_id: context.sessionId,
      request_id: `${Date.now()}-${request}-${crypto.getRandomValues(new Uint32Array(1))[0]}`,
    };
    const job = { position, controller: new AbortController() };
    replayAnalysisJob = job;
    try {
      const query = new URLSearchParams(position);
      const result = await api(`/api/replay-analysis?${query}`, {
        timeoutMs: null,
        signal: job.controller.signal,
      });
      if (
        replay !== context ||
        request !== replayAnalysisRequest ||
        replayAnalysisStep() !== step ||
        replay.playing
      )
        return;
      if (
        result.game_id !== context.gameId ||
        result.session_id !== context.sessionId ||
        result.viewer !== context.viewer ||
        result.level !== level ||
        replayAILevel !== level
      )
        return;
      replay.analysis = result;
      replay.analysisStatus = "ready";
      refreshRatingBadges();
      renderReplayAnalysis();
    } catch (error) {
      if (replay !== context || request !== replayAnalysisRequest) return;
      replay.analysisStatus = "error";
      replay.analysisError = error.message;
      renderReplayAnalysis();
      if (error.status === 409) await refresh();
    } finally {
      if (replayAnalysisJob === job) replayAnalysisJob = null;
      renderWinRate();
    }
  }, 250);
}

function renderWinRate() {
  const box = $("#win-rate-result");
  box.hidden = true;
  box.textContent = "";
  if (!replay || !showReplayScores || replay.loading || replay.playing) return;
  let rate = replay.stage === "return" ? replay.analysis?.return_decision?.win_rate : replay.analysis?.win_rate;
  if (state.phase === "finished") {
    if (replay.step === 0) return;
    rate = {
      method: "terminal",
      probabilities: [...[0, 1].map((p) =>
        state.winners.length === 1 && state.winners[0] === p ? 1 : 0,
      ), state.winners.length === 2 ? 1 : 0],
    };
  } else if (replay.analysisStatus !== "ready") {
    return;
  }
  if (!rate) return;
  const exact = rate.method === "terminal" || rate.method === "forced";
  const labels = {
    terminal: "终局结果",
    forced: rate.probabilities[state.current_player] === 0 ? "当前胜率（已证明必败）" : "当前胜率（已证明必胜）",
    mcts: "当前胜率（MCTS 搜索估计）",
  };
  const [first, second, draw] = rate.probabilities;
  const drawResult = rate.method === "terminal" && draw === 1 ? " · 平局" : "";
  box.textContent = `${labels[rate.method]} · ${state.players[0].name} ${formatWinProbability(first, exact)} · ${state.players[1].name} ${formatWinProbability(second, exact)}${drawResult}`;
  box.hidden = false;
}

function pauseReplay() {
  clearTimeout(replayTimer);
  if (replay) replay.playing = false;
}

function exitReplay() {
  invalidateReplayAnalysis();
  pauseReplay();
  replayRequest++;
  replay = null;
  replaySelectedTokens = {};
  resetActionSelection();
  closeDialogs();
  state = liveState;
  render();
  scheduleAI();
}

function replayAnalysisStep() {
  return replay.step - Number(replay.stage === "return");
}

function advanceReplay(direction, keepPlaying = false) {
  const { step, stage } = replay;
  if (stage === "return") {
    return seekReplay(direction > 0 ? step : step - 1, { keepPlaying });
  }
  const turn = direction > 0 ? step + 1 : step;
  if (liveState.log[turn]?.parts) return seekReplay(turn, { stage: "return", keepPlaying });
  return seekReplay(step + direction, { keepPlaying });
}

async function seekReplay(step, { stage = null, keepPlaying = false } = {}) {
  if (!replay) return;
  const target = Math.max(0, Math.min(replayEnd(liveState), step));
  const actionStep = Math.min(target, liveState.history_length);
  const reuse = !replay.loading && !keepPlaying && replayAnalysisStep() === target - Number(stage === "return")
    && ["loading", "ready"].includes(replay.analysisStatus);
  if (!reuse) invalidateReplayAnalysis();
  if (!keepPlaying) pauseReplay();
  const context = replay;
  const request = ++replayRequest;
  replay.loading = true;
  replaySelectedTokens = {};
  lastTakeColor = null;
  closeDialogs();
  renderAction();
  renderReplayControls();
  try {
    const query = new URLSearchParams({
      step: actionStep,
      game_id: context.gameId,
      session_id: context.sessionId,
    });
    if (stage) query.set("stage", stage);
    const result = await api(`/api/replay?${query}`);
    if (replay !== context || replayRequest !== request) return;
    if (
      result.game_id !== liveState.id ||
      result.session_id !== liveState.session_id
    ) {
      await refresh();
      return;
    }
    state = result.state;
    context.viewer = state.viewer;
    replay.step = target > actionStep ? target : result.step;
    replay.stage = result.stage ?? null;
    replay.loading = false;
    if (replay.step >= replayEnd(liveState) && !replay.stage) pauseReplay();
    render();
    if (!reuse) scheduleReplayAnalysis();
    const activity = $("#activity");
    const selected = activity.querySelector(".selected-operation");
    if (selected) {
      const item = selected.getBoundingClientRect(),
        list = activity.getBoundingClientRect();
      if (item.top < list.top) activity.scrollTop += item.top - list.top;
      else if (item.bottom > list.bottom)
        activity.scrollTop += item.bottom - list.bottom;
    }
    if (replay.playing)
      replayTimer = setTimeout(
        () => advanceReplay(1, true),
        1000,
      );
  } catch (error) {
    if (replay !== context || replayRequest !== request) return;
    exitReplay();
    toast(error.message, true);
    await refresh();
  }
}

async function enterReplay(step = 0, stage = null) {
  if (busy || !liveState) return;
  if (replay) {
    if (replay.preparing) replay.target = { step, stage };
    else await seekReplay(step, { stage });
    if (replay && !replay.loading)
      $("#replay-toolbar").scrollIntoView({ block: "start" });
    return;
  }
  clearTimeout(aiTimer);
  resetActionSelection();
  replay = {
    step: 0,
    target: { step, stage },
    preparing: true,
    viewer: null,
    gameId: liveState.id,
    sessionId: liveState.session_id,
    loading: true,
    playing: false,
  };
  const context = replay;
  closeDialogs();
  render();
  try {
    // Cancel an in-flight AI before displaying history. A completed AI move can
    // advance the revision between the first read and this pause request.
    for (let attempt = 0; attempt < 2; attempt++) {
      if (
        !liveState.controllers.includes("ai") ||
        !(liveState.ai_running || liveState.ai_thinking || aiInFlight)
      )
        break;
      try {
        const paused = await api("/api/ai-control", {
          method: "POST",
          body: JSON.stringify({
            revision: liveState.revision,
            session_id: liveState.session_id,
            running: false,
          }),
        });
        acceptState(paused, { handoff: false });
        break;
      } catch (error) {
        if (error.status !== 409 || attempt === 1) throw error;
        acceptState(await api("/api/state"), { handoff: false });
      }
      if (replay !== context) return;
    }
    if (replay === context) {
      replay.preparing = false;
      await seekReplay(replay.target.step, { stage: replay.target.stage });
      if (replay === context && !replay.loading)
        $("#replay-toolbar").scrollIntoView({ block: "start" });
    }
  } catch (error) {
    if (replay === context) exitReplay();
    toast(error.message, true);
    await refresh();
  }
}

function render() {
  renderRecordControls();
  renderPlayers();
  renderBoard();
  renderTurnHeading();
  renderAction();
  renderLog();
  renderAIControls();
  renderReplayControls();
  $("#game").setAttribute("aria-busy", "false");
}

function toast(message, error = false) {
  clearTimeout(toastTimeout);
  $("#toast").textContent = message;
  $("#toast").className = `toast${error ? " error" : ""}`;
  $("#toast").hidden = false;
  if (error) {
    const dialog = document.querySelector("dialog[open]");
    if (dialog) {
      let feedback = dialog.querySelector(".dialog-feedback");
      if (!feedback) {
        feedback = document.createElement("p");
        feedback.className = "dialog-feedback";
        feedback.setAttribute("role", "alert");
        dialog.append(feedback);
      }
      feedback.textContent = message;
    }
  }
  toastTimeout = setTimeout(() => {
    $("#toast").hidden = true;
  }, 4500);
}

function showDialog(id) {
  hideBonusCards();
  const dialog = $(id);
  if (!dialog.open) dialog.showModal();
  if (id === "#card-dialog") refreshRatingBadges();
}

function closeDialogs() {
  document.querySelectorAll("dialog[open]").forEach((dialog) => dialog.close());
}

function acceptState(updated, { handoff = true } = {}) {
  // A slow polling response must never overwrite a more recent action response.
  if (
    liveState &&
    updated.session_id === liveState.session_id &&
    updated.revision < liveState.revision
  )
    return;
  const previous = liveState;
  liveState = updated;
  const wasReplaying = Boolean(replay);
  if (replay) {
    if (
      updated.id === replay.gameId &&
      updated.session_id === replay.sessionId
    ) {
      const completedPendingTurn = previous.history_length === updated.history_length &&
        ["return_tokens", "choose_noble"].includes(previous.phase) && previous.phase !== updated.phase;
      if (completedPendingTurn && replay.step === updated.history_length) {
        void seekReplay(replay.step);
        return;
      }
      if (completedPendingTurn || previous.history_length !== updated.history_length) {
        invalidateReplayAnalysis();
        scheduleReplayAnalysis();
      }
      renderLog();
      renderReplayControls();
      return;
    }
    pauseReplay();
    invalidateReplayAnalysis();
    replayRequest++;
    replay = null;
  }
  const restarted = previous && previous.session_id !== updated.session_id;
  // AI controls also increment revision without changing the position.
  const changed = !previous || restarted || previous.id !== updated.id ||
    previous.turn !== updated.turn || previous.phase !== updated.phase ||
    previous.current_player !== updated.current_player || previous.viewer !== updated.viewer ||
    previous.history_length !== updated.history_length;
  state = updated;
  if (changed) resetActionSelection();
  render();
  if (previous && changed) closeDialogs();
  if (restarted) toast("服务已重启，已开始新的对局。");
  if (
    handoff &&
    !wasReplaying &&
    previous &&
    !restarted &&
    state.controllers?.every((c) => c === "human") &&
    previous.current_player !== state.current_player &&
    state.phase !== "finished"
  ) {
    $("#handoff-title").textContent =
      `轮到${state.players[state.current_player].name}了`;
    $("#handoff-description").textContent = state.final_round
      ? "请将设备交给这位玩家。这是本轮最后一手，回合结束后将结算胜负。"
      : "请将设备交给这位玩家，准备好后查看牌桌与自己的预留卡牌。";
    showDialog("#handoff-dialog");
  }
  scheduleAI();
}

async function api(url, options = {}) {
  if (globalThis.Gemulator) return globalThis.Gemulator.request(url, options);
  const { timeoutMs = 25000, signal, ...requestOptions } = options;
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (signal?.aborted) controller.abort();
  signal?.addEventListener("abort", abort, { once: true });
  const timeout = timeoutMs === null ? null : setTimeout(abort, timeoutMs);
  try {
    const response = await fetch(url, {
      ...requestOptions,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...requestOptions.headers,
      },
      cache: "no-store",
    });
    const data = await response.json();
    if (!response.ok) {
      const error = new Error(
        typeof data.detail === "string"
          ? data.detail
          : "提交的信息有误，请检查后重试。",
      );
      error.status = response.status;
      throw error;
    }
    $("#connection-banner").hidden = true;
    return data;
  } catch (error) {
    if (signal?.aborted) throw error;
    if (!error.status) {
      $("#connection-banner").textContent =
        "暂时无法连接牌桌。请确认 Python 服务正在运行，连接恢复后会自动刷新。";
      $("#connection-banner").hidden = false;
      throw new Error("连接中断，请稍后重试。服务重启后将开始新对局。");
    }
    throw error;
  } finally {
    clearTimeout(timeout);
    signal?.removeEventListener("abort", abort);
  }
}

async function refresh() {
  if (busy || fetching) return;
  fetching = true;
  try {
    let updated = await api("/api/state");
    if (!liveState && updated.revision === 1 && updated.controllers.includes("ai")) {
      const levels = preferredAILevels(updated);
      if (levels.some((level, seat) => level !== updated.ai_levels[seat])) {
        try {
          updated = await api("/api/ai-control", {
            method: "POST",
            body: JSON.stringify({
              ai_levels: levels,
              revision: updated.revision,
              session_id: updated.session_id,
            }),
          });
        } catch {
          updated = await api("/api/state");
        }
      }
    }
    if (
      !liveState ||
      liveState.session_id !== updated.session_id ||
      liveState.revision !== updated.revision ||
      liveState.ai_thinking !== updated.ai_thinking
    )
      acceptState(updated);
    else scheduleAI();
  } catch (error) {
    if (!state)
      $("#players").innerHTML =
        '<div class="loading-panel">连接牌桌中…<br>服务恢复后自动重试</div>';
  } finally {
    fetching = false;
  }
}

async function act(command) {
  if (replay || busy || !state || aiTurnLocked()) return;
  if (pendingTake && (command.action !== "take" || !command.return_tokens)) return;
  if (pendingPurchase && (command.action !== "buy" || command.card_id !== pendingPurchase.card.id)) return;
  busy = true;
  document.body.classList.add("is-busy");
  try {
    const updated = await api("/api/actions", {
      method: "POST",
      body: JSON.stringify({
        ...command,
        player_id: state.current_player,
        revision: state.revision,
        session_id: state.session_id,
      }),
    });
    acceptState(updated);
  } catch (error) {
    toast(error.message, true);
    if (error.status === 409 || !error.status) {
      try {
        acceptState(await api("/api/state"));
      } catch (_) {
        /* polling will reconnect */
      }
    }
  } finally {
    busy = false;
    document.body.classList.remove("is-busy");
    scheduleAI();
  }
}

async function playAIStep(automatic = false) {
  if (
    replay ||
    busy ||
    !state ||
    !isAITurn() ||
    aiInFlight ||
    aiControlInFlight ||
    state.phase === "finished" ||
    (automatic && !state.ai_running)
  )
    return;
  clearTimeout(aiTimer);
  aiInFlight = true;
  renderAction();
  renderAIControls();
  try {
    const updated = await api("/api/ai-step", {
      method: "POST",
      timeoutMs: null,
      body: JSON.stringify({
        revision: state.revision,
        session_id: state.session_id,
        automatic,
      }),
    });
    acceptState(updated);
  } catch (error) {
    if (error.status !== 409) toast(error.message, true);
    try {
      acceptState(await api("/api/state"));
    } catch (_) {
      /* polling reconnects */
    }
  } finally {
    aiInFlight = false;
    if (state) {
      renderAction();
      renderAIControls();
      scheduleAI();
    }
  }
}

async function updateAIControl(change, restartThinking = false) {
  if (!liveState || replay || busy || aiControlInFlight) {
    if (state) renderAIControls();
    return;
  }
  clearTimeout(aiTimer);
  aiControlInFlight = true;
  renderAIControls();
  const gameId = liveState.id;
  const sessionId = liveState.session_id;
  const restart = restartThinking && !liveState.ai_running &&
    (aiInFlight || liveState.ai_thinking)
      ? { gameId, sessionId, turn: liveState.turn, player: liveState.current_player }
      : null;
  try {
    for (let attempt = 0; attempt < 2; attempt++) {
      const current = liveState;
      if (current.id !== gameId || current.session_id !== sessionId)
        throw new Error("对局已更换，请重新调整 AI 设置。");
      try {
        const updated = await api("/api/ai-control", {
          method: "POST",
          body: JSON.stringify({
            ...change(current),
            revision: current.revision,
            session_id: current.session_id,
          }),
        });
        if (restart) aiRestart = restart;
        acceptState(updated);
        return updated;
      } catch (error) {
        if (error.status !== 409 || attempt === 1) throw error;
        acceptState(await api("/api/state"));
      }
    }
  } catch (error) {
    toast(error.message, true);
    await refresh();
  } finally {
    aiControlInFlight = false;
    if (state) renderAIControls();
    scheduleAI();
  }
}

function setAIAutoplay(running) {
  aiRestart = null;
  return updateAIControl(() => ({ running }));
}

async function setAILevel(player, level) {
  const updated = await updateAIControl((current) => ({
    ai_levels: current.ai_levels.map((value, seat) => seat === player ? level : value),
  }), true);
  if (updated) saveAILevel(player, updated.ai_levels[player]);
}

function findCard(cardId) {
  return [
    ...Object.values(state.market).flat(),
    ...state.players[state.viewer].reserved,
  ].find((card) => card.id === cardId);
}

function openPublicCard(cardId) {
  const owner = state.players.find((player) =>
    player.public_reserved.some((card) => card.id === cardId),
  );
  if (!owner) return;
  if (owner.id === state.viewer) {
    openCard(cardId);
    return;
  }
  const card = owner.public_reserved.find((item) => item.id === cardId);
  focusedCard = null;
  $("#card-dialog .dialog-feedback")?.remove();
  $("#card-detail").innerHTML =
    `<p class="eyebrow">RESERVED CARD</p><h2 id="card-modal-title">发展卡 ${card.id}</h2><div class="detail-card-preview">${cardMarkup(card, { interactive: false })}</div><div id="card-purchase-cost"></div><p class="detail-caption">由${escapeHTML(owner.name)}公开预留，仅预留者可以购买。</p>`;
  showDialog("#card-dialog");
}

function openCard(cardId) {
  const card = findCard(cardId);
  if (!card) return;
  focusedCard = card;
  $("#card-dialog .dialog-feedback")?.remove();
  const aiLocked = aiTurnLocked();
  const canAct = !aiLocked && !pendingTake && state.phase === "action";
  const canBuy =
    canAct && (!pendingPurchase || pendingPurchase.card.id === card.id) && state.legal_actions.buy.includes(card.id);
  const buyLabel = canBuy && pendingPurchase ? "确认购买" : canBuy || aiLocked ? "选择支付宝石" : "暂不可购买";
  const canReserve =
    canAct && !pendingPurchase && state.legal_actions.reserve.includes(card.id);
  const player = state.players[state.viewer];
  const isReserved = player.reserved.some((item) => item.id === card.id);
  const caption = replay ? "复盘模式仅供查看，返回当前牌桌后可继续对局。" :
    aiLocked ? "AI 行动期间可查看卡牌。" :
    pendingTake ? "请先确认归还或撤回拿取。" : canBuy ? "" :
    pendingPurchase ? "请先确认支付或撤回购买。" : "目前宝石不足。先收集宝石，或预留这张卡牌。";
  $("#card-detail").innerHTML =
    `<p class="eyebrow">${isReserved ? "YOUR RESERVED CARD" : "A NEW OPPORTUNITY"}</p><h2 id="card-modal-title">发展卡 ${card.id}</h2><div class="detail-card-preview">${cardMarkup(card, { interactive: false })}</div><div id="card-purchase-cost"></div>
    ${caption ? `<p class="detail-caption">${caption}</p>` : ""}
    ${replay ? "" : `<div class="detail-actions"><button id="card-reserve" class="button outline" ${canReserve ? "" : "disabled"}>${isReserved ? "已经预留" : player.reserved.length >= 3 ? "预留已满" : "预留卡牌"}</button><button id="card-buy" class="button primary" ${canBuy ? "" : "disabled"}>${buyLabel}${icon("arrow")}</button></div>`}`;
  showDialog("#card-dialog");
}

function openBlindDeck(level) {
  focusedCard = null;
  const canReserve = !aiTurnLocked() && !pendingTake && !pendingPurchase &&
    state.phase === "action" && state.legal_actions.reserve_deck.includes(level);
  $("#card-dialog .dialog-feedback")?.remove();
  $("#card-detail").innerHTML = `<p class="eyebrow">A LEAP OF FAITH</p><h2 id="card-modal-title">盲抽 ${level} 级发展卡</h2>
    <div class="detail-card-preview"><div class="deck" data-level="${level}">${deckFaceMarkup(level)}</div></div>
    ${replay ? "" : `<p class="detail-caption">从牌堆顶部预留一张卡牌，只有你能查看它。${state.bank.gold > 0 ? "同时获得一枚黄金。" : "黄金库存已空，仍可预留。"}</p>
    <div class="detail-actions"><button class="button primary wide" data-blind-confirm="${level}" ${canReserve ? "" : "disabled"}>确认盲抽预留 ${icon("arrow")}</button></div>`}`;
  showDialog("#card-dialog");
}

function beginPurchase() {
  if (replay || pendingTake || pendingPurchase || state.phase !== "action" || aiTurnLocked()) return;
  const card = findCard(focusedCard?.id);
  if (!card || !state.legal_actions.buy.includes(card.id)) return;
  pendingPurchase = { card, payment: { ...card.suggested_payment } };
  lastTakeColor = null;
  $("#card-dialog").close();
  render();
}

function confirmPurchase() {
  if (!pendingPurchase) return;
  const { card, payment } = pendingPurchase;
  act({ action: "buy", card_id: card.id, payment });
}

function renderTokenSelection(button, selector) {
  const focusScope = document.activeElement === button ? button.closest("#players, #action-body") : null;
  renderPlayers();
  renderAction();
  focusScope?.querySelector(selector)?.focus({ preventScroll: true });
}

function renderRecordControls() {
  const disabled = !liveState || busy || recordInFlight;
  $("#record-import-button").disabled = disabled;
  $("#record-export-button").disabled = disabled;
}

async function exportRecord() {
  if (busy || recordInFlight || !liveState) return;
  busy = recordInFlight = true;
  clearTimeout(aiTimer);
  renderRecordControls();
  try {
    const record = await api("/api/record/export");
    const url = URL.createObjectURL(new Blob([JSON.stringify(record) + "\n"], {
      type: "application/json;charset=utf-8",
    }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `gemulator-record-${new Date().toISOString().replace(/[:.]/g, "-")}.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    toast("游玩记录已导出。");
  } catch (error) {
    toast(error.message, true);
  } finally {
    busy = recordInFlight = false;
    renderRecordControls();
    scheduleAI();
  }
}

async function importRecord(file) {
  if (busy || recordInFlight || !liveState) return;
  busy = recordInFlight = true;
  clearTimeout(aiTimer);
  renderRecordControls();
  try {
    if (file.size > 16 * 1024 * 1024)
      throw new Error("记录文件不能超过 16 MiB。");
    let record;
    try {
      record = JSON.parse((await file.text()).replace(/^\uFEFF/, ""));
    } catch (_) {
      throw new Error("无法读取记录，请选择导出的 JSON 文件。");
    }
    // Remove support for the integer schema 3 when the record format reaches version 4.
    const supported = record?.schema === "gemulator-record-3" || record?.schema === 3;
    const incremental = supported && record.initial && !Array.isArray(record.initial)
      && typeof record.initial === "object" && Array.isArray(record.actions);
    if (!incremental)
      throw new Error("记录格式不受支持，请选择宝石模拟器导出的 JSON 文件。");
    let current = await api("/api/state");
    acceptState(current, { handoff: false });
    if (current.phase !== "finished" && !window.confirm(
      "当前对局尚未结束。导入记录将覆盖当前对局并进入复盘，是否继续？",
    )) return;
    const gameId = current.id, sessionId = current.session_id;
    let updated;
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        updated = await api("/api/record/import", {
          method: "POST",
          body: JSON.stringify({ record, revision: current.revision, session_id: current.session_id }),
        });
        break;
      } catch (error) {
        if (error.status !== 409 || attempt === 1) throw error;
        current = await api("/api/state");
        acceptState(current, { handoff: false });
        if (current.id !== gameId || current.session_id !== sessionId)
          throw new Error("牌桌已更换，请重新导入并确认覆盖。");
      }
    }
    invalidateReplayAnalysis();
    pauseReplay();
    replayRequest++;
    replay = null;
    closeDialogs();
    focusedCard = null;
    acceptState(updated, { handoff: false });
    busy = false;
    await enterReplay(0);
    toast(`已导入 ${updated.history_length} 次操作，进入复盘。`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    busy = recordInFlight = false;
    renderRecordControls();
    scheduleAI();
  }
}

async function openNewGame() {
  if (!state || replay) return;
  if (state.ai_running) await setAIAutoplay(false);
  $("#new-game-dialog .dialog-feedback")?.remove();
  state.players.forEach((player) => {
    $(`#name-${player.id}`).value = player.name;
  });
  $("#game-mode").value = state.controllers.every((c) => c === "ai")
    ? "ai_ai"
    : state.controllers.includes("ai")
      ? "human_ai"
      : "human_human";
  $("#human-seat").value = Math.max(0, state.controllers.indexOf("human"));
  updateModeFields();
  showDialog("#new-game-dialog");
}

function updateModeFields() {
  const mode = $("#game-mode").value;
  $("#human-seat-field").hidden = mode !== "human_ai";
}

document.addEventListener("pointerover", (event) => {
  const anchor = event.target.closest("[data-bonus-color]");
  if (anchor && state) showBonusCards(anchor);
});
document.addEventListener("pointerout", (event) => {
  if (!event.target.closest("[data-bonus-color]") ||
      bonusAnchor?.contains(event.relatedTarget) ||
      $("#bonus-cards-popover").contains(event.relatedTarget)) return;
  scheduleBonusHide();
});
document.addEventListener("focusin", (event) => {
  const anchor = event.target.closest("[data-bonus-color]");
  if (anchor && state) showBonusCards(anchor);
  if ($("#bonus-cards-popover").contains(event.target)) clearTimeout(bonusHideTimer);
});
document.addEventListener("focusout", (event) => {
  if (bonusAnchor && !bonusAnchor.contains(event.relatedTarget) &&
      !$("#bonus-cards-popover").contains(event.relatedTarget)) scheduleBonusHide();
});
$("#bonus-cards-popover").addEventListener("pointerenter", () => clearTimeout(bonusHideTimer));
$("#bonus-cards-popover").addEventListener("pointerleave", (event) => {
  if (!bonusAnchor?.contains(event.relatedTarget)) scheduleBonusHide();
});
document.addEventListener("pointerdown", (event) => {
  if (bonusAnchor && !event.target.closest("[data-bonus-color], #bonus-cards-popover")) hideBonusCards();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") hideBonusCards();
});
window.addEventListener("resize", positionBonusCards);
window.addEventListener("scroll", (event) => {
  if (bonusAnchor && !event.target.closest?.("#bonus-cards-popover")) hideBonusCards();
}, true);

document.addEventListener("click", (event) => {
  const button = event.target.closest("button");
  const taking = button?.matches(".bank-token[data-color], .bank-token[data-replay-color]") &&
    !button.disabled && !busy;
  const color = taking ? button.dataset.replayColor || button.dataset.color : null;
  const consecutive = color !== null && color === lastTakeColor;
  lastTakeColor = color;
  if (!button) return;
  if (button.hasAttribute("data-close-bonus")) {
    hideBonusCards();
    return;
  }
  if (button.dataset.bonusColor) {
    if (state) showBonusCards(button);
    return;
  }
  if (button.disabled || busy) return;
  if (button.hasAttribute("data-close")) {
    button.closest("dialog").close();
    return;
  }
  if (button.id === "rules-button") {
    showDialog("#rules-dialog");
    return;
  }
  if (button.id === "record-import-button") {
    $("#record-file").value = "";
    $("#record-file").click();
    return;
  }
  if (button.id === "record-export-button") {
    exportRecord();
    return;
  }
  if (button.id === "new-game-button" || button.hasAttribute("data-new-game")) {
    openNewGame();
    return;
  }
  if (button.id === "handoff-button") {
    $("#handoff-dialog").close();
    return;
  }
  if (!state) return;
  if (button.id === "replay-button") {
    enterReplay();
    return;
  }
  if (button.dataset.replayStep !== undefined) {
    if (liveState?.phase === "finished") {
      // Log links show the position after the clicked action, before the next decision.
      const stage = button.dataset.replayPart === "opening" ? "return" : null;
      enterReplay(Number(button.dataset.replayStep), stage);
    }
    return;
  }
  if (button.id === "replay-exit") {
    exitReplay();
    return;
  }
  if (button.id === "replay-first") {
    seekReplay(0);
    return;
  }
  if (button.id === "replay-prev") {
    advanceReplay(-1);
    return;
  }
  if (button.id === "replay-next") {
    advanceReplay(1);
    return;
  }
  if (button.id === "replay-last") {
    seekReplay(replayEnd(liveState));
    return;
  }
  if (button.id === "replay-play") {
    if (replay.playing) {
      pauseReplay();
      scheduleReplayAnalysis();
    } else {
      replay.playing = true;
      advanceReplay(1, true);
    }
    renderAction();
    renderReplayControls();
    return;
  }
  if (button.id === "replay-scores-retry") {
    scheduleReplayAnalysis();
    return;
  }
  if (button.dataset.replayColor) {
    selectReplayToken(color, consecutive);
    return;
  }
  if (button.id === "replay-take-clear") {
    if (!replay || replay.loading || replay.playing || state.phase !== "action")
      return;
    replaySelectedTokens = {};
    renderAction();
    return;
  }
  if (button.id === "ai-toggle-button") {
    setAIAutoplay(!state.ai_running);
    return;
  }
  if (button.id === "ai-step-button" || button.id === "board-ai-step") {
    playAIStep();
    return;
  }
  if (button.dataset.publicCard) {
    openPublicCard(button.dataset.publicCard);
    return;
  }
  if (button.dataset.card) {
    openCard(button.dataset.card);
    return;
  }
  if (button.dataset.paymentColor) {
    const color = button.dataset.paymentColor;
    if (!pendingPurchase || !COLORS.includes(color)) return;
    const { min, max } = paymentBounds(color);
    if (min === max) return;
    const { payment } = pendingPurchase;
    const next = payment[color] === min ? max : payment[color] - 1;
    payment.gold += payment[color] - next;
    payment[color] = next;
    renderTokenSelection(button, `[data-payment-color="${color}"]`);
  } else if (button.id === "reset-payment") {
    if (!pendingPurchase) return;
    pendingPurchase.payment = { ...pendingPurchase.card.suggested_payment };
    renderPlayers();
    renderAction();
  } else if (button.id === "undo-action") {
    if (!canUndoAction()) return;
    if (pendingPurchase) pendingPurchase = null;
    else resetActionSelection();
    render();
  } else if (button.id === "purchase-confirm") {
    confirmPurchase();
  } else if (button.dataset.returnColor) {
    const color = button.dataset.returnColor;
    const preview = returnPreview();
    if (!preview || !canSelectReturn(color, preview)) return;
    const count = selectedTokens[color] || 0;
    if (preview.excess === 1) selectedTokens = count ? {} : { [color]: 1 };
    else if (preview.selected === preview.excess || count === preview.held[color]) delete selectedTokens[color];
    else selectedTokens[color] = count + 1;
    renderTokenSelection(button, `[data-return-color="${color}"]`);
  } else if (button.id === "return-confirm") {
    const preview = returnPreview();
    if (!preview || preview.selected !== preview.excess) return;
    const tokens = cleanTokens(selectedTokens);
    act(pendingTake ? { ...pendingTake, return_tokens: tokens } : { action: "return_tokens", tokens });
  } else if (button.matches(".bank-token[data-color]")) {
    selectedTokens = selectTakeToken(selectedTokens, color, consecutive && canTakePair(color));
    renderAction();
  } else if (button.id === "clear-selection") {
    selectedTokens = {};
    renderAction();
  } else if (button.id === "take-confirm") confirmTake();
  else if (button.matches("#market .deck[data-level]")) {
    openBlindDeck(Number(button.dataset.level));
  } else if (button.dataset.blindConfirm && !replay)
    act({
      action: "reserve",
      level: Number(button.dataset.blindConfirm),
    });
  else if (button.id === "card-reserve")
    act({ action: "reserve", card_id: focusedCard.id });
  else if (button.id === "card-buy") {
    if (pendingPurchase && pendingPurchase.card.id === focusedCard?.id) confirmPurchase();
    else beginPurchase();
  } else if (button.dataset.noble)
    act({ action: "choose_noble", noble_id: button.dataset.noble });
  else if (button.id === "pass-button") act({ action: "pass" });
  else if (button.dataset.collection !== undefined) {
    const player = state.players[Number(button.dataset.collection)];
    $("#collection-title").textContent =
      `${player.name}的发展卡 · ${player.card_count} 张`;
    $("#collection-cards").innerHTML = player.cards.length
      ? player.cards
          .map((card) => cardMarkup(card, { interactive: false }))
          .join("")
      : '<p class="collection-empty">产业从第一张发展卡开始。</p>';
    showDialog("#collection-dialog");
  }
});

$("#game-mode").addEventListener("change", updateModeFields);
$("#human-seat").addEventListener("change", updateModeFields);
$("#record-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) importRecord(file);
});
$("#replay-scores-toggle").addEventListener("change", (event) => {
  showReplayScores = event.target.checked;
  invalidateReplayAnalysis();
  scheduleReplayAnalysis();
  renderReplayAnalysis();
});
$("#replay-ai-level").addEventListener("change", (event) => {
  replayAILevel = event.target.value;
  saveAILevel("replay", replayAILevel);
  invalidateReplayAnalysis();
  scheduleReplayAnalysis();
  renderReplayAnalysis();
});
[0, 1].forEach((player) => {
  $(`#ai-level-${player}`).addEventListener("change", (event) =>
    setAILevel(player, event.target.value),
  );
});
$("#replay-range").addEventListener("change", (event) =>
  seekReplay(Number(event.target.value)),
);

$("#new-game-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (replay || busy || !state) return;
  const names = [$("#name-0").value.trim(), $("#name-1").value.trim()];
  if (names.some((name) => !name || name.length > 20)) {
    toast("请输入 1 至 20 个字符的玩家名称。", true);
    return;
  }
  busy = true;
  try {
    const mode = $("#game-mode").value;
    const humanSeat = Number($("#human-seat").value);
    const controllers =
      mode === "ai_ai"
        ? ["ai", "ai"]
        : mode === "human_ai"
          ? [0, 1].map((i) => (i === humanSeat ? "human" : "ai"))
          : ["human", "human"];
    const updated = await api("/api/new-game", {
      method: "POST",
      body: JSON.stringify({
        names,
        controllers,
        ai_levels: preferredAILevels(liveState),
        revision: state.revision,
        session_id: state.session_id,
      }),
    });
    closeDialogs();
    acceptState(updated, { handoff: false });
    toast("新对局已准备好，先手玩家开始行动。");
  } catch (error) {
    toast(error.message, true);
  } finally {
    busy = false;
    scheduleAI();
  }
});

$("#handoff-dialog").addEventListener("cancel", (event) =>
  event.preventDefault(),
);
document.querySelectorAll("dialog:not(#handoff-dialog)").forEach((dialog) => {
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) {
      const rect = dialog.getBoundingClientRect();
      if (
        event.clientX < rect.left ||
        event.clientX > rect.right ||
        event.clientY < rect.top ||
        event.clientY > rect.bottom
      )
        dialog.close();
    }
  });
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refresh();
});
window.addEventListener("online", refresh);
window.addEventListener("resize", sizeTable);
if (window.ResizeObserver) {
  new ResizeObserver(() => requestAnimationFrame(sizeTable)).observe($("#market"));
}
refresh();
setInterval(() => {
  if (!document.hidden) refresh();
}, 4000);
