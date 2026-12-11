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
const icon = (name = "gem") =>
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
let pendingAction = null;
let plannedReturns = {};
let focusedCard = null;
let payment = {};
let toastTimeout;
let fetching = false;
let aiTimer;
let aiInFlight = false;
let aiControlInFlight = false;
let aiRestart = null;
let bonusAnchor = null;
let bonusHideTimer;
const AI_LEVEL_NAMES = {
  standard: "标准思考",
  strong: "深度思考",
  extreme: "极限思考",
};
const AI_LEVEL_STORAGE = "gemulator.ai-level";

function savedAILevel(key) {
  try {
    const value = localStorage.getItem(`${AI_LEVEL_STORAGE}.${key}`);
    if (value === "fast") return "standard";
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
  $("#ai-step-button").disabled =
    state.phase === "finished" ||
    !isAITurn() ||
    aiInFlight ||
    state.ai_thinking ||
    aiControlInFlight ||
    state.ai_running;
  const recent = (state.last_ai || [])
    .map((decision, player) => ({ decision, player }))
    .filter((item) => item.decision)
    .sort((a, b) => b.decision.turn - a.decision.turn)[0];
  $("#ai-analysis").hidden = !recent;
  $("#ai-last-decision").textContent = recent
    ? `${state.players[recent.player].name}：${recent.decision.explanation}`
    : "";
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

function costChips(cost, all = false, bonus = false) {
  return TOKEN_COLORS.filter((c) => all || cost[c] > 0)
    .map(
      (c) =>
        `<span class="cost-chip" data-color="${c}" style="${gemStyle(c)}" title="${GEMS[c].name}${bonus ? "永久加成" : ""} ×${cost[c] || 0}" aria-label="${GEMS[c].name}${bonus ? "永久加成" : ""} ${cost[c] || 0} ${bonus ? "个" : "枚"}">${cost[c] || 0}</span>`,
    )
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
  return !item.forced_win && score === "+100.0" ? "≥99.9" : score;
}

function formatActionScore(item) {
  return [formatReplayScore(item), actionWinRate(item), formatAIVisits(item)].filter(Boolean).join(" · ");
}

function actionWinRate(item) {
  return Number.isFinite(item?.win_probability)
    ? `胜率 ${formatWinProbability(item.win_probability, item.forced_win)}`
    : "";
}

function replayRating(id, deck = false) {
  if (
    !replay ||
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

function ratingMarkup(id, deck = false) {
  const item = replayRating(id, deck);
  if (!item || item.score === null) return "";
  const label = deck
    ? "盲抽期望"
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
  const title = recommended ? "购买方案" : "永久加成抵扣后的费用";
  const contents = total(cost) ? costChips(cost) : '<span class="detail-caption">无需支付宝石</span>';
  return `<div class="detail-section-label">${title}</div><div class="detail-costs">${contents}</div>`;
}

function refreshRatingBadges() {
  document
    .querySelectorAll(".ai-card-rating")
    .forEach((element) => element.remove());
  document
    .querySelectorAll(".gem-card[data-card-id], .reservation-back[data-card-id]")
    .forEach((element) =>
      element.insertAdjacentHTML(
        "beforeend",
        ratingMarkup(element.dataset.cardId),
      ),
    );
  document
    .querySelectorAll(".deck[data-level]")
    .forEach((element) =>
      element.insertAdjacentHTML(
        "beforeend",
        ratingMarkup(element.dataset.level, true),
      ),
    );
  $("#card-ai-details")?.remove();
  const preview = $("#card-detail .gem-card[data-card-id]");
  const item = preview ? replayRating(preview.dataset.cardId) : null;
  const purchaseCost = $("#card-purchase-cost");
  if (purchaseCost) {
    const recommended = item?.alternatives?.buy?.action.payment;
    purchaseCost.innerHTML = purchaseCostMarkup(recommended ?? focusedCard?.discounted_cost, Boolean(recommended));
  }
  if (item) {
    const choices = cardRatingOptions(item)
      .map(
        ([action, value]) =>
          `<div class="card-ai-option"><span>${action === "buy" ? "购买评分" : "预留评分"}：${formatActionScore(value)}</span></div>`,
      )
      .join("");
    $("#card-detail").insertAdjacentHTML(
      "beforeend",
      `<div id="card-ai-details" class="card-ai-details"><strong>${AI_LEVEL_NAMES[replay.analysis.level]}评估</strong>${choices}</div>`,
    );
  }
}

function buyableMarker(cardId) {
  return state?.phase === "action" && state.legal_actions.buy.includes(cardId)
    ? '<span class="buyable-marker" title="可购买">可购买</span>'
    : "";
}

function cardMarkup(
  card,
  { interactive = true, publicView = false } = {},
) {
  const description = escapeHTML(card.description);
  const tag = interactive ? "button" : "div";
  const costRows = COLORS.filter((color) => card.cost[color] > 0).length > 2;
  return `<${tag} class="gem-card" data-card-id="${card.id}" data-bonus="${card.bonus}" style="${gemStyle(card.bonus)}" ${interactive ? `${publicView ? "data-public-card" : "data-card"}="${card.id}" aria-label="${description}"` : ""}>
    <span class="card-top"><span class="card-points"><strong>${card.points}</strong><small>声望</small></span><span class="card-bonus" title="${GEMS[card.bonus].name}永久加成">${gemIcon(card.bonus)}</span></span>
    <span class="card-center"><span class="card-level">LEVEL ${["", "Ⅰ", "Ⅱ", "Ⅲ"][card.level]}</span>${buyableMarker(card.id)}</span>
    <span class="card-cost${costRows ? " two-rows" : ""}">${costChips(card.cost)}</span>
    ${ratingMarkup(card.id)}
  </${tag}>`;
}

function nobleMarkup(noble, choice = false) {
  const player = state.players[state.viewer];
  const missing = COLORS.reduce(
    (sum, c) => sum + Math.max(0, noble.requirements[c] - player.bonuses[c]),
    0,
  );
  const tag = choice ? "button" : "div";
  const requirements = COLORS.filter((color) => noble.requirements[color])
    .map((color) => `${GEMS[color].name}永久加成 ×${noble.requirements[color]}`)
    .join("、");
  return `<${tag} class="noble${missing === 0 ? " eligible" : ""}${choice ? " noble-choice" : ""}" title="来访条件：${requirements}；获得 3 点声望。" ${choice ? `data-noble="${noble.id}"` : ""}>
    <div class="noble-header"><span class="noble-name">${icon("crown")}${escapeHTML(noble.name)}</span><span class="noble-points"><strong>3</strong><span>声望</span></span></div>
    <div class="noble-cost">${costChips(noble.requirements, false, true)}</div>
    <div class="noble-progress">${missing === 0 ? "已满足来访条件" : `还需 ${missing} 个永久加成`}</div>
  </${tag}>`;
}

function reservedMarkup(player) {
  const known = new Set(player.public_reserved.map((card) => card.id));
  const blind = player.reserved.filter((card) => !known.has(card.id));
  const own = player.id === state.viewer;
  const publicCards = player.public_reserved.map((card) =>
    cardMarkup(card, { publicView: !own }),
  );
  const backs = blind.map((card) => {
    const viewable = own && !card.hidden;
    const tag = viewable ? "button" : "div";
    return `<${tag} class="reserve-slot reservation-back" data-level="${card.level}" ${viewable ? `data-card="${card.id}" data-card-id="${card.id}"` : 'role="img"'} aria-label="${card.level} 级盲预留，${viewable ? "点击查看自己的卡牌" : "牌面保密"}">${viewable ? buyableMarker(card.id) : ""}<span class="reserve-back-mark" aria-hidden="true">${["", "Ⅰ", "Ⅱ", "Ⅲ"][card.level]}</span><span>${card.level} 级盲预留</span>${viewable ? '<small>点击查看</small>' : ""}${viewable ? ratingMarkup(card.id) : ""}</${tag}>`;
  });
  const empty = Array.from({ length: Math.max(0, 3 - player.reserved.length) },
    () => '<div class="reserve-slot reserve-empty" aria-label="空预留席"><span>空席</span></div>');
  return [...publicCards, ...backs, ...empty].join("");
}

function renderPlayers() {
  hideBonusCards();
  $("#players").innerHTML = state.players
    .map((player) => {
      const active =
        player.id === state.current_player && state.phase !== "finished";
      const winner = state.winners.includes(player.id);
      return `<section class="player-panel${active ? " active" : ""}" data-player="${player.id}" aria-label="${escapeHTML(player.name)}的信息">
      ${active ? '<span class="turn-tag">当前回合</span>' : winner ? '<span class="turn-tag">获胜者</span>' : ""}
      <div class="player-top"><span class="avatar">${player.id === 0 ? "Ⅰ" : "Ⅱ"}</span><div><div class="player-name">${escapeHTML(player.name)}</div><div class="player-position">${state.controllers?.[player.id] === "ai" ? "AI · " : ""}${player.id === 0 ? "先手商人" : "后手商人"}</div></div></div>
      <div class="player-score"><span class="score-value"><strong>${player.score}</strong><span class="score-denominator"> / 15</span><span class="prestige-label">声望</span></span><button class="text-button collection-button" data-collection="${player.id}">发展卡 ${player.card_count} 张 ↗</button></div><div class="score-track"><span style="width:${Math.min(100, (player.score / 15) * 100)}%"></span></div>
      <div class="player-resources"><div class="colored-resources"><div class="mini-label"><span>永久加成</span><span>悬停查看</span></div><div class="bonus-row">${COLORS.map((c) => `<button class="bonus-box" data-color="${c}" data-bonus-color="${c}" data-bonus-player="${player.id}" style="${gemStyle(c)}" aria-label="${escapeHTML(player.name)}的${GEMS[c].name}永久加成 ${player.bonuses[c]}，查看已购卡牌" aria-expanded="false" aria-controls="bonus-cards-popover"><span class="bonus-value">${player.bonuses[c]}</span></button>`).join("")}</div>
      <div class="mini-label"><span>持有宝石</span><span>${total(player.tokens)} / 10</span></div><div class="token-row">${COLORS.map((c) => `<span class="small-token" data-token-color="${c}" style="${gemStyle(c)}" title="${GEMS[c].name} ${player.tokens[c]} 枚"><span class="coin">${gemIcon(c)}</span><span>${player.tokens[c]}</span></span>`).join("")}</div></div><div class="player-gold small-token" data-token-color="gold" style="${gemStyle("gold")}" title="黄金 ${player.tokens.gold} 枚"><span class="gold-label">黄金</span><span class="coin">${gemIcon("gold")}</span><span>${player.tokens.gold}</span></div></div>
      <div class="player-reservations"><div class="mini-label"><span>预留卡牌</span><span>${player.reserved.length} / 3</span></div><div class="player-reserved-cards">${reservedMarkup(player)}</div></div>
      ${player.nobles.length ? `<div class="noble-owned">${icon("crown")}已获 ${player.nobles.length} 位贵族来访</div>` : ""}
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
  popover.innerHTML = `<div class="bonus-popover-heading"><strong id="bonus-cards-title">${escapeHTML(player.name)} · ${GEMS[color].name}加成 · ${cards.length} 张</strong><button class="text-button" data-close-bonus aria-label="关闭已购卡牌">×</button></div><div class="bonus-preview-cards">${cards.length ? cards.map((card) => cardMarkup(card, { interactive: false })).join("") : '<p class="collection-empty">尚未购买此颜色的发展卡。</p>'}</div>`;
  anchor.setAttribute("aria-expanded", "true");
  popover.hidden = false;
  positionBonusCards();
}

function scheduleBonusHide() {
  clearTimeout(bonusHideTimer);
  bonusHideTimer = setTimeout(hideBonusCards, 180);
}

function renderBoard() {
  $("#nobles").innerHTML = state.nobles.length
    ? state.nobles.map((n) => nobleMarkup(n)).join("")
    : '<div class="empty-slot">贵族均已来访</div>';
  $("#market").innerHTML = [3, 2, 1]
    .map((level) => {
      const cards = state.market[level];
      const canReserve =
        state.phase === "action" &&
        state.legal_actions.reserve_deck.includes(level);
      return `<div class="market-row" aria-label="${level}级发展卡"><button class="deck" data-level="${level}" ${canReserve ? "" : "disabled"} aria-label="从${level}级牌堆盲抽预留，剩余${state.deck_counts[level]}张" title="盲抽预留 ${level} 级卡牌">
      <span class="level-dots">${"●".repeat(level)}</span><span class="deck-icon">${icon()}</span><span class="deck-count">${state.deck_counts[level]}</span><small data-label="${level}级">${level} 级牌堆</small>${ratingMarkup(String(level), true)}</button>${cards.map((card) => cardMarkup(card)).join("")}${'<div class="empty-slot">已售罄</div>'.repeat(4 - cards.length)}</div>`;
    })
    .join("");
}

function renderTurnHeading() {
  const player = state.players[state.current_player];
  const finished = state.phase === "finished";
  $("#turn-heading").className =
    `turn-heading${finished ? " finished-heading" : ""}`;
  const round = finished ? "已结束" : `第 ${state.round} 轮`;
  const finalRound = state.final_round && !finished
    ? '<span class="final-round-banner">最后一轮</span>'
    : "";
  $("#turn-heading").innerHTML = `
    <h2><span class="turn-light"></span><span>${finished ? "对局结束" : `${escapeHTML(player.name)}的回合`}</span>${replay ? '<small>复盘</small>' : ""}</h2>
    <div class="game-meta">
      <span class="round-indicator" id="round-indicator">${round}</span>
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
  if (replay || busy || state?.phase !== "action" || isAITurn() || !isValidTake()) return;
  const tokens = cleanTokens(selectedTokens);
  const command = { action: "take", tokens };
  const held = { ...state.players[state.current_player].tokens };
  for (const [color, count] of Object.entries(tokens)) held[color] += count;
  const excess = total(held) - 10;
  if (excess <= 0) {
    act(command);
    return;
  }
  openReturnDialog(command, held, excess);
}

function openPendingReturn() {
  if (replay || state?.phase !== "return_tokens" || isAITurn()) return;
  openReturnDialog({ action: "return_tokens" }, state.players[state.current_player].tokens, state.tokens_to_return);
}

function openReturnDialog(command, held, excess) {
  $("#card-dialog").close();
  pendingAction = {
    command,
    held,
    excess,
    revision: state.revision,
    sessionId: state.session_id,
    gameId: state.id,
  };
  plannedReturns = {};
  renderTakeReturn();
  $("#take-return-dialog .dialog-feedback")?.remove();
  showDialog("#take-return-dialog");
}

function renderTakeReturn() {
  if (!pendingAction) return;
  const { command, held, excess } = pendingAction;
  const taking = command.action === "take";
  const last = state.log.at(-1)?.action;
  const reserved = !taking && last?.action === "reserve" && last.level
    ? state.players[state.current_player].reserved.at(-1)
    : null;
  const returned = total(plannedReturns);
  const title = taking ? "拿取并归还宝石" : "归还宝石";
  let caption = taking
    ? `选好归还 ${excess} 枚宝石后，拿取与归还一起执行。`
    : `请选择归还 ${excess} 枚宝石。`;
  if (reserved?.id) caption = `查看本次盲抽的卡牌，然后选择归还 ${excess} 枚宝石。`;
  else if (!taking && last?.card_id && last.action === "reserve") caption += "可先返回牌桌查看市场补牌。";
  const preview = taking
    ? `<div class="planned-take"><span>准备拿取</span>${costChips(command.tokens)}</div>`
    : reserved?.id
      ? `<div class="return-card-preview">${cardMarkup(reserved, { interactive: false })}</div>`
      : "";
  $("#take-return-title").textContent = title;
  $("#take-return-dialog [data-close]").setAttribute("aria-label", taking ? "取消拿取" : "返回牌桌");
  $("#take-return-detail").innerHTML =
    `<p class="modal-intro">${caption}</p>${preview}${TOKEN_COLORS.filter(
      (color) => held[color],
    )
      .map((color) => {
        const count = plannedReturns[color] || 0;
        return `<div class="return-control"><span class="return-color" style="${gemStyle(color)}">${gemIcon(color)}${GEMS[color].name}<span>（${taking ? "拿取后 " : "持有 "}${held[color]}）</span></span><span class="stepper"><button data-plan-return="${color}" data-delta="-1" ${count ? "" : "disabled"} aria-label="少还一枚${GEMS[color].name}">−</button><span>${count}</span><button data-plan-return="${color}" data-delta="1" ${count >= held[color] || returned >= excess ? "disabled" : ""} aria-label="多还一枚${GEMS[color].name}">+</button></span></div>`;
      })
      .join("")}<div class="selection-summary"><span>已选择归还</span><strong>${returned} / ${excess} 枚</strong></div><button id="take-return-confirm" class="button primary wide" ${returned === excess ? "" : "disabled"}>${taking ? "确认拿取并归还" : "确认归还"} ${icon("arrow")}</button>`;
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

function renderReplayTakeSelector(body) {
  body.className = "action-body replay-take-panel";
  const enabled =
    state.phase === "action" && !replay.loading && !replay.playing;
  const pairSelected = Object.values(replaySelectedTokens).includes(2);
  body.innerHTML = `<div class="bank-grid">${TOKEN_COLORS.map((color) => {
      const canPair = state.bank[color] >= 4;
      const switchesToDifferent = pairSelected && !replaySelectedTokens[color];
      const disabled = !enabled || color === "gold" || state.bank[color] === 0;
      const hint =
        color === "gold"
          ? "黄金只能通过预留卡牌获得"
          : switchesToDifferent
            ? "点击后切回异色各一枚"
            : canPair
              ? "连续点击两次可模拟拿取同色 2 枚"
              : "库存不足 4 枚，不能取同色 2 枚";
      return `<button class="bank-token${replaySelectedTokens[color] ? " is-selected" : ""}" data-replay-color="${color}" style="${gemStyle(color)}" ${disabled ? "disabled" : ""} title="${hint}" aria-label="模拟选择${GEMS[color].name}，库存${state.bank[color]}，已选${replaySelectedTokens[color] || 0}" aria-pressed="${Boolean(replaySelectedTokens[color])}"><span class="coin">${gemIcon(color)}</span>${replaySelectedTokens[color] ? `<span class="selected-number">${replaySelectedTokens[color]}</span>` : ""}<span class="bank-name">${GEMS[color].name}</span><span class="bank-quantity">${state.bank[color]}${color !== "gold" && canPair ? '<small class="double-take-hint">可取2</small>' : ""}</span></button>`;
    }).join(
      "",
    )}</div><div class="take-footer"><div class="selection-summary"><span>模拟选择 <strong>${total(replaySelectedTokens)}</strong> 枚</span><button id="replay-take-clear" class="clear-selection" ${enabled ? "" : "disabled"}>清空</button></div><span class="simulation-note">仅模拟，不落子</span></div><div id="replay-take-value" class="replay-take-value" role="status" aria-live="polite"></div>`;
  renderReplayTakeValue();
}

function renderReplayTakeValue() {
  const result = $("#replay-take-value");
  if (!replay || !result) return;
  let message;
  if (replay.loading) message = "等待历史局面加载…";
  else if (replay.playing) message = "暂停回放后可模拟拿取。";
  else if (state.phase !== "action")
    message =
      state.phase === "finished"
        ? "对局已结束，请查看较早的局面。"
        : "当前需先完成归还或贵族选择，无法拿取宝石。";
  else if (!differentTakeCount())
    message = "普通宝石已耗尽，没有合法拿取组合。";
  else if (!isValidReplayTake())
    message = `选满 ${differentTakeCount()} 种颜色后显示评分。库存至少 4 枚时，可连点同色两次。`;
  else if (!showReplayScores)
    message = "勾选“显示 AI 评分”可查看此组合的价值。";
  else if (replay.analysisStatus === "error")
    message = "评估失败，请在复盘面板中重新评估。";
  else if (replay.analysisStatus !== "ready")
    message = `${AI_LEVEL_NAMES[replayAILevel]}正在评估此组合…`;
  else {
    const option = replay.analysis.take_options.find((item) =>
      TOKEN_COLORS.every(
        (color) =>
          (item.action.tokens[color] || 0) ===
          (replaySelectedTokens[color] || 0),
      ),
    );
    if (option) {
      const returns = option.action.return_tokens;
      const details = [
        AI_LEVEL_NAMES[replay.analysis.level],
        `${escapeHTML(state.players[replay.analysis.actor].name)}的行动`,
        formatAIVisits(option),
      ]
        .filter(Boolean)
        .join(" · ");
      message = `<div class="replay-take-score-line"><span>组合评分</span><strong id="replay-take-score">${formatReplayScore(option)}</strong></div><p>${[actionWinRate(option), details].filter(Boolean).join(" · ")}</p>${returns ? `<div class="replay-take-returns"><span>建议归还</span>${costChips(returns)}</div>` : "<p>无需归还宝石</p>"}`;
    } else message = "此组合暂无评分，请重新评估。";
  }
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

function renderAction() {
  const body = $("#action-body");
  body.className = "action-body";
  if (replay) {
    renderReplayTakeSelector(body);
    return;
  }
  if (state.phase === "finished") {
    const winners = state.winners
      .map((i) => escapeHTML(state.players[i].name))
      .join("与");
    body.innerHTML = `<h3 class="pending-title">${winners}${state.winners.length > 1 ? "共享胜利" : "获胜"}</h3><div class="result-score">${state.players[0].score} : ${state.players[1].score}</div><p class="result-caption">${state.winners.length > 1 ? "声望与发展卡数量均相同，双方共享胜利。" : state.players[0].score === state.players[1].score ? "声望相同，购买发展卡更少的商人获胜。" : "双方已完成相同回合数，声望高者获胜。"}</p><button class="button primary wide" data-new-game>再来一局 ${icon("reset")}</button>`;
    return;
  }
  if (isAITurn()) {
    const thinking = aiInFlight || state.ai_thinking;
    body.innerHTML = `<p class="pending-caption ai-turn-title">${thinking ? '<span class="thinking-dot"></span>AI 正在思考…' : state.ai_running ? "AI 即将落子" : "AI 已暂停，可点击“AI 走一步”。"}</p><div class="bank-grid ai-bank">${TOKEN_COLORS.map((c) => `<span class="bank-token" style="${gemStyle(c)}"><span class="coin">${gemIcon(c)}</span><span class="bank-name">${GEMS[c].name}</span><span class="bank-quantity">${state.bank[c]}</span></span>`).join("")}</div>`;
    return;
  }
  if (state.phase === "return_tokens") {
    body.innerHTML = `<button id="open-return-dialog" class="button outline" aria-haspopup="dialog" aria-controls="take-return-dialog">归还 ${state.tokens_to_return} 枚宝石</button>`;
    return;
  }
  if (state.phase === "choose_noble") {
    body.innerHTML = `<h3 class="pending-title">选择一位贵族 · 获得 3 声望</h3>${state.nobles
      .filter((n) => state.eligible_nobles.includes(n.id))
      .map((n) => nobleMarkup(n, true))
      .join("")}`;
    return;
  }
  const chosen = total(selectedTokens);
  const pairSelected = Object.values(selectedTokens).includes(2);
  body.className = "action-body take-action";
  body.innerHTML = `<div class="bank-grid">${TOKEN_COLORS.map((c) => {
      const pairAvailable = canTakePair(c);
      const switchesToDifferent = pairSelected && !selectedTokens[c];
      const disabled = c === "gold" || state.bank[c] === 0;
      const hint =
        c === "gold"
          ? "黄金只能通过预留卡牌获得"
          : switchesToDifferent
            ? "点击后切回异色模式，两种颜色各选 1 枚"
            : pairAvailable
              ? "库存至少 4 枚，连续点击两次可选取同色 2 枚"
              : "库存不足 4 枚，不能取同色 2 枚";
      return `<button class="bank-token${selectedTokens[c] ? " is-selected" : ""}" data-color="${c}" style="${gemStyle(c)}" ${disabled ? "disabled" : ""} title="${hint}" aria-label="${GEMS[c].name}，库存${state.bank[c]}${pairAvailable ? "，可取同色两枚" : ""}${selectedTokens[c] ? `，已选${selectedTokens[c]}` : ""}" aria-pressed="${Boolean(selectedTokens[c])}"><span class="coin">${gemIcon(c)}</span>${selectedTokens[c] ? `<span class="selected-number">${selectedTokens[c]}</span>` : ""}<span class="bank-name">${GEMS[c].name}</span><span class="bank-quantity">${state.bank[c]}${pairAvailable ? '<small class="double-take-hint">可取2</small>' : ""}</span></button>`;
    }).join(
      "",
    )}</div><div class="take-footer"><div class="selection-summary"><span>已选 <strong>${chosen}</strong> 枚</span><button id="clear-selection" class="clear-selection">清空</button></div><button id="take-confirm" class="button primary take-button" ${isValidTake() ? "" : "disabled"}>${isValidTake() ? `拿取 ${chosen} 枚` : "确认拿取"}${icon("arrow")}</button></div>${state.legal_actions.pass ? '<button id="pass-button" class="button subtle">跳过回合</button>' : ""}`;
}

function renderLog() {
  const current = liveState || state;
  const canJump = current.phase === "finished";
  $("#activity-count").textContent = `${current.history_length} 次操作`;
  $(".activity-caption").textContent =
    `${canJump ? "点击序号复盘" : "对局结束后可点击序号复盘"} · 全部操作可滚动查看`;
  $("#activity").innerHTML = [...current.log]
    .reverse()
    .map(
      (entry) =>
        `<li class="${replay?.step === entry.step ? "selected-operation" : ""}"><button class="activity-number" data-replay-step="${entry.step}" aria-label="${canJump ? "复盘操作" : "操作"} ${entry.step}" ${canJump ? "" : 'disabled title="对局结束后可跳转复盘"'} ${replay?.step === entry.step ? 'aria-current="step"' : ""}>${String(entry.step).padStart(2, "0")}</button><span>${entry.player_id === null ? "" : `<span class="activity-name">${escapeHTML(current.players[entry.player_id].name)}</span> · `}${escapeHTML(entry.message)}</span></li>`,
    )
    .join("");
  requestAnimationFrame(resizeActivity);
}

function resizeActivity() {
  const activity = $("#activity");
  if (window.matchMedia("(max-width: 760px)").matches) {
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
  const last = liveState.history_length;
  $("#replay-position").textContent =
    `${replay.step === 0 ? "初始局面" : `操作 ${replay.step}`} / ${last}${replay.loading ? " · 加载中" : ""}`;
  $("#replay-range").max = last;
  $("#replay-range").value = replay.step;
  $("#replay-range").disabled = Boolean(replay.preparing);
  $("#replay-first").disabled = $("#replay-prev").disabled =
    replay.loading || replay.step === 0;
  $("#replay-next").disabled = $("#replay-last").disabled =
    replay.loading || replay.step >= last;
  $("#replay-play").disabled =
    !replay.playing && (replay.loading || replay.step >= last);
  $("#replay-play").textContent = replay.playing ? "暂停回放" : "自动回放";
  const entry = liveState.log[replay.step];
  $("#replay-operation").textContent = entry
    ? `${entry.player_id === null ? "" : `${liveState.players[entry.player_id].name} · `}${entry.message}`
    : "";
  renderReplayAnalysis();
}

function usesPublicAnalysis(analysis) {
  return (
    (analysis.information_scope ||
      (analysis.viewer === analysis.actor ? "actor" : "public")) === "public"
  );
}

function setReplayActualEvaluation(item) {
  const score = $("#replay-actual-score");
  const visits = $("#replay-actual-visits");
  const winRate = $("#replay-actual-win-rate");
  score.hidden = !Number.isFinite(item?.score);
  score.textContent = score.hidden ? "" : formatReplayScore(item);
  winRate.textContent = actionWinRate(item);
  winRate.hidden = !winRate.textContent;
  visits.textContent = item ? formatAIVisits(item) : "";
  visits.hidden = !visits.textContent;
}

function renderActualOperation() {
  renderWinRate();
  const box = $("#replay-actual");
  const entry = replay && liveState.log[replay.step + 1];
  box.hidden = !replay || !showReplayScores || replay.loading ||
    (!entry && (state.phase === "finished" || !replay.analysis?.win_rate));
  setReplayActualEvaluation();
  $("#replay-actual-note").textContent = "";
  $("#replay-decision-context").textContent = "";
  if (box.hidden) return;
  if (!entry) {
    $("#replay-actual-title").textContent = "当前局面";
    $("#replay-actual-description").textContent = "";
    $("#replay-actual-label").textContent = "复盘重算评分";
    setReplayActualEvaluation(replay.analysis?.recommendation);
    return;
  }
  $("#replay-actual-title").textContent = `实际下一步 · 操作 ${entry.step}`;
  $("#replay-actual-description").textContent =
    `${liveState.players[entry.player_id].name} · ${entry.message}`;
  const label = $("#replay-actual-label");
  if (replay.playing) {
    label.textContent = "暂停回放后评估实际操作。";
    return;
  }
  if (replay.analysisStatus === "error") {
    label.textContent = "评估失败，请重新评估。";
    return;
  }
  if (replay.analysisStatus !== "ready") {
    label.textContent = `${AI_LEVEL_NAMES[replayAILevel]}正在评估实际操作…`;
    return;
  }
  const actual = replay.analysis.actual_operation;
  if (!actual || actual.step !== entry.step) {
    label.textContent = "等待实际操作信息更新…";
    return;
  }
  const recorded = actual.decision;
  const context = [];
  if (recorded) {
    const parts = [AI_LEVEL_NAMES[recorded.level] || "旧版思考"];
    if (recorded.conditional_checkmate) parts.push("当时判断为乐观胜势（略过对手购买盲订牌的应手）");
    if (Number.isFinite(recorded.simulations))
      parts.push(`${recorded.simulations} 次模拟`);
    if (Number.isFinite(recorded.score))
      parts.push(`当时估值 ${formatAIScore(recorded.score)}`);
    if (recorded.private) parts.push("当时估值涉及未公开手牌，仅向行动方展示");
    context.push(`实战搜索记录：${parts.join(" · ")}`);
    if (
      recorded.level !== replay.analysis.level ||
      (Number.isFinite(recorded.simulations) &&
        recorded.simulations !== replay.analysis.stats.simulations)
    ) {
      context.push(
        `本次复盘：${AI_LEVEL_NAMES[replay.analysis.level]} · ${replay.analysis.stats.simulations} 次模拟`,
      );
    }
  } else if (liveState.controllers?.[entry.player_id] === "ai") {
    context.push("此操作未保存实战搜索明细，当前评分为复盘重新计算");
  }
  if (usesPublicAnalysis(replay.analysis))
    context.push("按双方公开信息重算，未使用行动方未公开的预留手牌");
  $("#replay-decision-context").textContent = context.join("；");
  if (actual.status === "hidden") {
    label.textContent =
      "涉及该局面尚未公开的预留牌，无法按已知信息给出具体操作评分。";
    return;
  }
  if (actual.status === "pending") {
    label.textContent = "等待本回合的归还或贵族选择完成后评分。";
    return;
  }
  if (actual.status === "unvisited") {
    label.textContent = "搜索尚未访问此操作";
    setReplayActualEvaluation(actual);
    return;
  }
  if (!Number.isFinite(actual.score)) {
    label.textContent = "当前无法评估此操作。";
    return;
  }
  label.textContent = actual.expected ? "复盘重算期望评分" : "复盘重算评分";
  setReplayActualEvaluation(actual);
  const notes = [];
  if (actual.checkmate?.status === "no_checkmate") {
    notes.push(`已优先验证实战操作：${actual.checkmate.depth} 手内无必胜策略`);
  } else if (actual.checkmate?.status === "unknown" && !actual.forced_win) {
    notes.push("实战操作的必胜检查未完成，评分为 MCTS 估值");
  }
  if (actual.expected)
    notes.push("盲抽按当时信息计算期望，不使用后来抽到的卡牌");
  const best = replay.analysis.recommendation?.score;
  if (Number.isFinite(best)) {
    const difference = best - actual.score;
    notes.push(
      Math.abs(difference) < 0.05
        ? "本次复盘中与 AI 建议评分一致"
        : `本次复盘中比 AI 建议${difference > 0 ? "低" : "高"} ${Math.abs(difference).toFixed(1)}`,
    );
  }
  $("#replay-actual-note").textContent = notes.join("；");
}

function checkmateStepText({ action, explanation, reveal }) {
  const draw = action.level ? "示例盲抽" : "示例补牌";
  const noble = action.followups?.find((choice) => choice.action === "choose_noble")?.noble_id;
  return [explanation,
    noble ? `贵族 ${noble}` : "", reveal ? `${draw} ${reveal}` : ""].filter(Boolean).join(" · ");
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
  renderActualOperation();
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
    status.textContent = "对局已结束，请查看较早的局面评估下一步选择。";
    return;
  }
  if (replay.analysisStatus === "error") {
    status.textContent = replay.analysisError;
    return;
  }
  if (replay.analysisStatus !== "ready") {
    status.textContent = `${$("#replay-ai-level").selectedOptions[0].textContent} · 正在评估卡牌、宝石与盲抽选项…`;
    return;
  }
  const analysis = replay.analysis;
  const visited = analysis.actions.filter((item) => item.visits > 0).length;
  const publicSearch = analysis.stats.public_simulations
    ? ` + ${analysis.stats.public_simulations} 次公开局面模拟`
    : "";
  status.textContent = `${AI_LEVEL_NAMES[analysis.level]} · ${state.players[analysis.actor].name}的选择 · ${usesPublicAnalysis(analysis) ? "双方公开信息" : "行动方已知信息"} · ${analysis.stats.simulations} 次模拟${publicSearch} · 已访问 ${visited}/${analysis.actions.length} 个候选 · ${analysis.stats.elapsed_ms} ms${analysis.cached ? " · 已缓存" : ""}`;
  $("#replay-score-result").hidden = false;
  $("#replay-score-best").textContent = analysis.recommendation
    ? `AI 建议：${analysis.recommendation.explanation} · 评分 ${formatActionScore(analysis.recommendation)}`
    : "当前没有可按公开信息比较的具体行动。";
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
  renderActualOperation();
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
    step = replay.step,
    level = replayAILevel,
    request = ++replayAnalysisRequest;
  replayAnalysisTimer = setTimeout(async () => {
    const position = {
      step,
      level,
      viewer: context.viewer,
      game_id: context.gameId,
      session_id: context.sessionId,
      request_id: `${Date.now()}-${request}-${Math.random().toString(36).slice(2)}`,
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
        replay.step !== step ||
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
  let rate = replay.analysis?.win_rate;
  if (state.phase === "finished") {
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
  const labels = { terminal: "终局结果", forced: "当前胜率（已证明必胜）", mcts: "当前胜率（MCTS 搜索估计）" };
  const [first, second, draw] = rate.probabilities;
  const drawResult = rate.method === "terminal" && draw === 1 ? " · 平局" : "";
  box.textContent = `${labels[rate.method]} · ${state.players[0].name}胜率 ${formatWinProbability(first, exact)} · ${state.players[1].name}胜率 ${formatWinProbability(second, exact)}${drawResult}`;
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
  lastTakeColor = null;
  closeDialogs();
  state = liveState;
  selectedTokens = {};
  render();
  openPendingReturn();
  scheduleAI();
}

async function seekReplay(step, { keepPlaying = false } = {}) {
  if (!replay) return;
  invalidateReplayAnalysis();
  if (!keepPlaying) pauseReplay();
  const context = replay;
  const request = ++replayRequest;
  const target = Math.max(0, Math.min(liveState.history_length, step));
  replay.loading = true;
  replaySelectedTokens = {};
  lastTakeColor = null;
  closeDialogs();
  renderAction();
  renderReplayControls();
  try {
    const query = new URLSearchParams({
      step: target,
      game_id: context.gameId,
      session_id: context.sessionId,
    });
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
    replay.step = result.step;
    replay.loading = false;
    if (replay.step >= liveState.history_length) pauseReplay();
    render();
    scheduleReplayAnalysis();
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
        () => seekReplay(replay.step + 1, { keepPlaying: true }),
        1000,
      );
  } catch (error) {
    if (replay !== context || replayRequest !== request) return;
    exitReplay();
    toast(error.message, true);
    await refresh();
  }
}

async function enterReplay(step = 0) {
  if (busy || !liveState) return;
  if (replay) {
    if (replay.preparing) replay.target = step;
    else await seekReplay(step);
    if (replay && !replay.loading)
      $("#replay-toolbar").scrollIntoView({ block: "start" });
    return;
  }
  clearTimeout(aiTimer);
  replay = {
    step: 0,
    target: step,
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
      await seekReplay(replay.target);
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
  state = updated;
  selectedTokens = {};
  lastTakeColor = null;
  render();
  const restarted = previous && previous.session_id !== state.session_id;
  const changed = !previous || restarted || previous.id !== state.id || previous.revision !== state.revision;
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
  } else if (changed || wasReplaying) {
    openPendingReturn();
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
  if (replay || busy || !state || isAITurn()) return;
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
        ignore_defender_blind: true,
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
  payment = {};
  $("#card-dialog .dialog-feedback")?.remove();
  $("#card-detail").innerHTML =
    `<p class="eyebrow">RESERVED CARD</p><h2 id="card-modal-title">发展卡 ${card.id}</h2><p class="detail-caption">${escapeHTML(card.description)}</p><div class="detail-card-preview">${cardMarkup(card, { interactive: false })}</div><div id="card-purchase-cost"></div><p class="detail-caption">由${escapeHTML(owner.name)}公开预留，仅预留者可以购买。</p>`;
  showDialog("#card-dialog");
}

function openCard(cardId) {
  const card = findCard(cardId);
  if (!card) return;
  focusedCard = card;
  $("#card-dialog .dialog-feedback")?.remove();
  payment = { ...card.suggested_payment };
  const canBuy =
    state.phase === "action" && state.legal_actions.buy.includes(card.id);
  const canReserve =
    state.phase === "action" && state.legal_actions.reserve.includes(card.id);
  const player = state.players[state.viewer];
  const isReserved = player.reserved.some((item) => item.id === card.id);
  const hasGold = player.tokens.gold > 0;
  $("#card-detail").innerHTML =
    `<p class="eyebrow">${isReserved ? "YOUR RESERVED CARD" : "A NEW OPPORTUNITY"}</p><h2 id="card-modal-title">发展卡 ${card.id}</h2><p class="detail-caption">${escapeHTML(card.description)}</p><div class="detail-card-preview">${cardMarkup(card, { interactive: false })}</div><div id="card-purchase-cost"></div>
    ${canBuy ? `<div class="detail-section-label">本次支付${hasGold ? " · 可调整黄金的使用方式" : ""}</div><div class="payment-grid">${TOKEN_COLORS.map((c) => `<label class="payment-control" style="${gemStyle(c)}"><span class="coin">${gemIcon(c)}</span><span>${GEMS[c].name}</span><input type="number" data-payment="${c}" aria-label="支付${GEMS[c].name}数量" min="0" max="${c === "gold" ? player.tokens.gold : Math.min(card.discounted_cost[c], player.tokens[c])}" value="${payment[c]}" ${c === "gold" || !hasGold ? "readonly" : ""}></label>`).join("")}</div><p id="payment-note" class="payment-note">${hasGold ? "减少某色支付数量，系统会用等量黄金补足。" : "费用已自动扣除永久加成。"}</p>` : '<p class="detail-caption">目前宝石不足。先收集宝石，或预留这张卡牌。</p>'}
    <div class="detail-actions"><button id="card-reserve" class="button outline" ${canReserve ? "" : "disabled"}>${isReserved ? "已经预留" : player.reserved.length >= 3 ? "预留已满" : "预留卡牌"}</button><button id="card-buy" class="button primary" ${canBuy ? "" : "disabled"}>${canBuy ? "确认购买" : "暂不可购买"}${icon("arrow")}</button></div>`;
  if (replay) {
    $("#card-detail .detail-actions").remove();
    $("#card-detail > .detail-caption:last-of-type").textContent =
      "复盘模式仅供查看，返回当前牌桌后可继续对局。";
  }
  showDialog("#card-dialog");
}

function updatePayment(input) {
  if (!focusedCard) return;
  const color = input.dataset.payment;
  const value = Number(input.value);
  payment[color] = value;
  payment.gold = COLORS.reduce(
    (sum, c) => sum + focusedCard.discounted_cost[c] - payment[c],
    0,
  );
  const goldInput = $('[data-payment="gold"]');
  if (goldInput) goldInput.value = payment.gold;
  const valid =
    COLORS.every(
      (c) =>
        Number.isInteger(payment[c]) &&
        payment[c] >= 0 &&
        payment[c] <=
          Math.min(
            focusedCard.discounted_cost[c],
            state.players[state.current_player].tokens[c],
          ),
    ) &&
    payment.gold >= 0 &&
    payment.gold <= state.players[state.current_player].tokens.gold;
  $("#card-buy").disabled = !valid;
  $("#payment-note").textContent = valid
    ? `本次将使用 ${payment.gold} 枚黄金，其余支付普通宝石。`
    : "黄金或普通宝石不足，请调整支付数量。";
  $("#payment-note").className = `payment-note${valid ? "" : " invalid"}`;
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
    const incremental = record?.schema === 3 && record.initial && !Array.isArray(record.initial)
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
    focusedCard = pendingAction = null;
    payment = plannedReturns = {};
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
    openPendingReturn();
    return;
  }
  if (!state) return;
  if (button.id === "replay-button") {
    enterReplay();
    return;
  }
  if (button.dataset.replayStep !== undefined) {
    if (liveState?.phase === "finished")
      enterReplay(Number(button.dataset.replayStep));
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
    seekReplay(replay.step - 1);
    return;
  }
  if (button.id === "replay-next") {
    seekReplay(replay.step + 1);
    return;
  }
  if (button.id === "replay-last") {
    seekReplay(liveState.history_length);
    return;
  }
  if (button.id === "replay-play") {
    if (replay.playing) {
      pauseReplay();
      scheduleReplayAnalysis();
    } else {
      replay.playing = true;
      seekReplay(replay.step + 1, { keepPlaying: true });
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
  if (button.id === "ai-step-button") {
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
  if (button.matches(".bank-token[data-color]")) {
    selectedTokens = selectTakeToken(selectedTokens, color, consecutive && canTakePair(color));
    renderAction();
  } else if (button.id === "clear-selection") {
    selectedTokens = {};
    renderAction();
  } else if (button.id === "take-confirm") confirmTake();
  else if (button.id === "open-return-dialog") openPendingReturn();
  else if (button.dataset.planReturn) {
    if (!pendingAction) return;
    const color = button.dataset.planReturn;
    plannedReturns[color] = Math.max(
      0,
      Math.min(
        pendingAction.held[color],
        (plannedReturns[color] || 0) + Number(button.dataset.delta),
      ),
    );
    renderTakeReturn();
  } else if (button.id === "take-return-confirm") {
    if (!pendingAction || total(plannedReturns) !== pendingAction.excess)
      return;
    if (
      state.revision !== pendingAction.revision ||
      state.session_id !== pendingAction.sessionId ||
      state.id !== pendingAction.gameId
    ) {
      $("#take-return-dialog").close();
      toast("局面已更新，请重新选择行动。", true);
      return;
    }
    const command = pendingAction.command;
    const tokens = cleanTokens(plannedReturns);
    act(command.action === "take" ? { ...command, return_tokens: tokens } : { ...command, tokens });
  } else if (button.dataset.level) {
    $("#card-detail").innerHTML =
      `<p class="eyebrow">A LITTLE LEAP OF FAITH</p><h2 id="card-modal-title">盲抽 ${button.dataset.level} 级发展卡</h2><p class="modal-intro">从牌堆顶部预留一张卡牌，只有你能查看它。${state.bank.gold > 0 ? "同时获得一枚黄金。" : "黄金库存已空，仍可预留。"}</p><button class="button primary wide" data-blind-confirm="${button.dataset.level}">确认盲抽预留 ${icon("arrow")}</button>`;
    showDialog("#card-dialog");
  } else if (button.dataset.blindConfirm)
    act({
      action: "reserve",
      level: Number(button.dataset.blindConfirm),
    });
  else if (button.id === "card-reserve")
    act({ action: "reserve", card_id: focusedCard.id });
  else if (button.id === "card-buy")
    act({ action: "buy", card_id: focusedCard.id, payment });
  else if (button.dataset.noble)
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

document.addEventListener("input", (event) => {
  if (event.target.matches("[data-payment]")) updatePayment(event.target);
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
$("#take-return-dialog").addEventListener("close", () => {
  if (!$("#take-return-dialog").open) {
    pendingAction = null;
    plannedReturns = {};
    $("#take-return-detail").replaceChildren();
  }
});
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
window.addEventListener("resize", resizeActivity);
if (window.ResizeObserver) new ResizeObserver(resizeActivity).observe($(".board"));
refresh();
setInterval(() => {
  if (!document.hidden) refresh();
}, 4000);
