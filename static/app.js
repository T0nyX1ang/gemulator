"use strict";

const COLORS = ["white", "blue", "green", "red", "black"];
const TOKEN_COLORS = [...COLORS, "gold"];
const GEMS = {
  white: { name: "钻石", short: "白", color: "#b7b4a1" },
  blue: { name: "蓝宝石", short: "蓝", color: "#5885b0" },
  green: { name: "祖母绿", short: "绿", color: "#5e9175" },
  red: { name: "红宝石", short: "红", color: "#bd716b" },
  black: { name: "缟玛瑙", short: "黑", color: "#576267" },
  gold: { name: "黄金", short: "金", color: "#bda05c" },
};
const $ = (selector) => document.querySelector(selector);
const icon = (name = "gem") =>
  `<svg aria-hidden="true"><use href="#i-${name}"/></svg>`;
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
let replayAILevel = "extreme";
let replayTakeMode = "different";
let replaySelectedTokens = {};
let busy = false;
let recordInFlight = false;
let takeMode = "different";
let selectedTokens = {};
let returnTokens = {};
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
const AI_LEVEL_NAMES = {
  fast: "快速思考",
  standard: "标准思考",
  strong: "深度思考",
  extreme: "极限思考",
};

function isAITurn() {
  return state?.controllers?.[state.current_player] === "ai";
}

function aiLevel(player) {
  return state.ai_levels?.[player] || state.ai_level || "strong";
}

function renderAIControls() {
  const controllers = state.controllers || ["human", "human"];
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
  if (recent)
    $("#ai-last-decision").textContent =
      `${state.players[recent.player].name}：${recent.decision.explanation}`;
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

function costChips(cost, all = false) {
  return TOKEN_COLORS.filter((c) => all || cost[c] > 0)
    .map(
      (c) =>
        `<span class="cost-chip" data-color="${c}" style="${gemStyle(c)}" title="${GEMS[c].name} ×${cost[c] || 0}" aria-label="${GEMS[c].name} ${cost[c] || 0} 枚">${cost[c] || 0}</span>`,
    )
    .join("");
}

function formatAIScore(value) {
  if (value >= 90000) return "胜势";
  if (value <= -90000) return "败势";
  return `${value > 0 ? "+" : ""}${value.toFixed(1)}`;
}

function returnedTokensText(action) {
  return TOKEN_COLORS.filter((color) => action?.return_tokens?.[color] > 0)
    .map((color) => `${GEMS[color].name} ×${action.return_tokens[color]}`)
    .join("、");
}

function reserveReturnMarkup(action) {
  return action?.action === "reserve" && total(action.return_tokens || {}) > 0
    ? `<div class="reserve-return-plan"><span>建议归还</span>${costChips(action.return_tokens)}</div>`
    : "";
}

function ratingMarkup(id, deck = false) {
  if (
    !replay ||
    replay.loading ||
    replay.playing ||
    !showReplayScores ||
    replay.analysisStatus !== "ready"
  )
    return "";
  const item = (deck ? replay.analysis.decks : replay.analysis.cards)?.[id];
  if (!item || item.score === null) return "";
  const label = deck
    ? item.available
      ? "盲抽期望"
      : "盲抽潜力"
    : item.kind === "action"
      ? `AI · ${item.best_action === "buy" ? "购入" : "预留"}`
      : "目标潜力";
  const choices = Object.entries(item.alternatives || {})
    .map(
      ([action, alternative]) =>
        `${action === "buy" ? "购买" : "预留"} ${formatAIScore(alternative.score)}${returnedTokensText(alternative.action) ? `，建议归还 ${returnedTokensText(alternative.action)}` : ""}`,
    )
    .join("；");
  const description =
    choices ||
    (deck
      ? "按未知牌抽样计算，不使用真实牌堆顺序。"
      : "当前不能操作该卡，按颜色收益、贵族需求与收集距离估算潜力。");
  const displayScore =
    deck && Math.abs(item.score) >= 10 && Math.abs(item.score) < 90000
      ? `${item.score > 0 ? "+" : ""}${Math.round(item.score)}`
      : formatAIScore(item.score);
  return `<span class="ai-card-rating${item.kind === "potential" ? " potential-rating" : ""}" title="${escapeHTML(`${label} ${formatAIScore(item.score)}；${description}`)}" aria-label="${label} ${formatAIScore(item.score)}"><span>${label}</span><strong>${displayScore}</strong></span>`;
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
    .querySelectorAll(".deck[data-level]")
    .forEach((element) =>
      element.insertAdjacentHTML(
        "beforeend",
        ratingMarkup(element.dataset.level, true),
      ),
    );
  $("#card-ai-details")?.remove();
  const preview = $("#card-detail .gem-card[data-card-id]");
  const item =
    replay?.analysisStatus === "ready" && showReplayScores && preview
      ? replay.analysis.cards[preview.dataset.cardId]
      : null;
  if (item) {
    const choices = Object.entries(item.alternatives)
      .map(
        ([action, value]) =>
          `<div class="card-ai-option"><span>${action === "buy" ? "购买" : "预留"}评分：${formatAIScore(value.score)}</span>${reserveReturnMarkup(value.action)}</div>`,
      )
      .join("");
    $("#card-detail").insertAdjacentHTML(
      "beforeend",
      `<div id="card-ai-details" class="card-ai-details"><strong>${AI_LEVEL_NAMES[replay.analysis.level]}评估</strong>${choices}<span>${escapeHTML(state.players[item.owner].name)}的目标潜力：${formatAIScore(item.potential)}</span></div>`,
    );
  }
}

function cardMarkup(
  card,
  { compact = false, interactive = true, publicView = false } = {},
) {
  const canBuy =
    state?.legal_actions.buy.includes(card.id) && state.phase === "action";
  const description = `${card.level}级${GEMS[card.bonus].name}卡牌，${card.points}声望；费用：${COLORS.filter(
    (c) => card.cost[c],
  )
    .map((c) => `${GEMS[c].name}${card.cost[c]}`)
    .join("、")}`;
  const tag = interactive ? "button" : "div";
  return `<${tag} class="gem-card${compact ? " compact" : ""}" data-card-id="${card.id}" style="${gemStyle(card.bonus)}" ${interactive ? `${publicView ? "data-public-card" : "data-card"}="${card.id}" aria-label="${description}"` : ""}>
    <span class="card-top"><span class="card-points"><strong>${card.points}</strong><small>声望</small></span><span class="card-bonus">${icon()}<span>+1</span></span></span>
    <span class="card-center">${canBuy ? '<span class="buyable-marker">可购买</span>' : `LEVEL ${["", "Ⅰ", "Ⅱ", "Ⅲ"][card.level]}`}</span>
    <span class="card-cost">${costChips(card.cost)}</span>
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
  return `<${tag} class="noble${missing === 0 ? " eligible" : ""}${choice ? " noble-choice" : ""}" ${choice ? `data-noble="${noble.id}"` : ""}>
    <div class="noble-header"><span class="noble-name">${icon("crown")}${escapeHTML(noble.name)}</span><span class="noble-points"><strong>3</strong><span>声望</span></span></div>
    <div class="noble-cost">${costChips(noble.requirements)}</div>
    <div class="noble-progress">${missing === 0 ? "已满足来访条件" : `还需 ${missing} 个永久加成`}</div>
  </${tag}>`;
}

function renderPlayers() {
  $("#players").innerHTML = state.players
    .map((player) => {
      const active =
        player.id === state.current_player && state.phase !== "finished";
      const winner = state.winners.includes(player.id);
      return `<section class="player-panel${active ? " active" : ""}" data-player="${player.id}" aria-label="${escapeHTML(player.name)}的信息">
      ${active ? '<span class="turn-tag">当前回合</span>' : winner ? '<span class="turn-tag">获胜者</span>' : ""}
      <div class="player-top"><span class="avatar">${player.id === 0 ? "Ⅰ" : "Ⅱ"}</span><div><div class="player-name">${escapeHTML(player.name)}</div><div class="player-position">${state.controllers?.[player.id] === "ai" ? "AI · " : ""}${player.id === 0 ? "先手商人" : "后手商人"}</div></div></div>
      <div class="player-score"><strong>${player.score}</strong><span> / 15</span><span>声望</span></div><div class="score-track"><span style="width:${Math.min(100, (player.score / 15) * 100)}%"></span></div>
      <div class="player-resources"><div><div class="mini-label"><span>永久加成</span><span>购买时抵扣</span></div><div class="bonus-row">${COLORS.map((c) => `<span class="bonus-box" data-color="${c}" style="${gemStyle(c)}" title="${GEMS[c].name}永久加成 ${player.bonuses[c]}" aria-label="${GEMS[c].name}永久加成 ${player.bonuses[c]}"><span class="bonus-value">${player.bonuses[c]}</span></span>`).join("")}</div></div>
      <div><div class="mini-label"><span>持有宝石</span><span>${total(player.tokens)} / 10</span></div><div class="token-row">${TOKEN_COLORS.map((c) => `<span class="small-token" style="${gemStyle(c)}" title="${GEMS[c].name} ${player.tokens[c]} 枚"><span class="coin">${icon()}</span><br>${player.tokens[c]}</span>`).join("")}</div></div></div>
      <div class="player-bottom"><button class="text-button" data-collection="${player.id}">发展卡 ${player.card_count} 张 ↗</button><span>预留 ${player.reserved.length} / 3</span></div>
      <button class="text-button public-reserved-button" data-public-reserved="${player.id}" aria-haspopup="dialog" aria-controls="public-reserved-dialog"><span>公开预留</span><span>${player.public_reserved.length} 张 ↗</span></button>
      ${player.nobles.length ? `<div class="noble-owned">${icon("crown")}已获 ${player.nobles.length} 位贵族来访</div>` : ""}
    </section>`;
    })
    .join("");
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
  $("#turn-heading").innerHTML =
    `<p class="eyebrow">${finished ? "A SPLENDID FINISH" : "MAKE YOUR MOVE"}</p><h2><span class="turn-light"></span>${finished ? "这场对弈，圆满落幕" : `${escapeHTML(player.name)}的回合`}</h2><p class="${state.final_round && !finished ? "final-round-banner" : ""}">${finished ? "声望已结算，感谢每一次精彩选择" : state.final_round ? "最后一轮 · 完成此回合后结算胜负" : "每回合执行一个行动"}</p>`;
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
  if (!isValidTake() || replay || busy || isAITurn()) return;
  confirmWithReturns({ action: "take", tokens: cleanTokens(selectedTokens) });
}

function confirmWithReturns(command) {
  if (replay || busy || !state || state.phase !== "action" || isAITurn())
    return;
  const tokens =
    command.action === "reserve"
      ? state.bank.gold > 0
        ? { gold: 1 }
        : {}
      : command.tokens;
  const held = { ...state.players[state.current_player].tokens };
  for (const [color, count] of Object.entries(tokens)) held[color] += count;
  const excess = total(held) - 10;
  if (excess <= 0) {
    act(command);
    return;
  }
  $("#card-dialog").close();
  pendingAction = {
    command,
    tokens,
    held,
    excess,
    revision: state.revision,
    sessionId: state.session_id,
    gameId: state.id,
  };
  plannedReturns = {};
  renderTakeReturn();
  showDialog("#take-return-dialog");
}

function renderTakeReturn() {
  if (!pendingAction) return;
  const { command, tokens, held, excess } = pendingAction;
  const reserving = command.action === "reserve";
  const actionName = reserving ? "预留" : "拿取";
  const target = reserving
    ? command.card_id
      ? `预留卡牌 ${command.card_id}`
      : `盲抽预留 ${command.level} 级卡牌`
    : "准备拿取";
  $("#take-return-title").textContent = `${actionName}并归还宝石`;
  $("#take-return-dialog [data-close]").setAttribute(
    "aria-label",
    `取消${actionName}`,
  );
  $("#take-return-detail").innerHTML =
    `<p class="modal-intro">选好归还 ${excess} 枚宝石后，${actionName}与归还会一起执行。${reserving ? "可以归还刚领取的黄金。" : ""}</p><div class="planned-take"><span>${escapeHTML(target)}${reserving ? " · 领取" : ""}</span>${costChips(tokens)}</div>${TOKEN_COLORS.filter(
      (color) => held[color],
    )
      .map(
        (color) =>
          `<div class="return-control"><span class="return-color" style="${gemStyle(color)}">${icon()}${GEMS[color].name}<span>（${reserving ? "领取" : "拿取"}后 ${held[color]}）</span></span><span class="stepper"><button data-plan-return="${color}" data-delta="-1" ${!(plannedReturns[color] > 0) ? "disabled" : ""} aria-label="少还一枚${GEMS[color].name}">−</button><span>${plannedReturns[color] || 0}</span><button data-plan-return="${color}" data-delta="1" ${(plannedReturns[color] || 0) >= held[color] || total(plannedReturns) >= excess ? "disabled" : ""} aria-label="多还一枚${GEMS[color].name}">+</button></span></div>`,
      )
      .join(
        "",
      )}<div class="selection-summary"><span>已选择归还</span><strong>${total(plannedReturns)} / ${excess} 枚</strong></div><button id="take-return-confirm" class="button primary wide" ${total(plannedReturns) === excess ? "" : "disabled"}>确认${actionName}并归还 ${icon("arrow")}</button>`;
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
  const differentCount = differentTakeCount();
  const pairAvailable = COLORS.some((color) => state.bank[color] >= 4);
  const enabled =
    state.phase === "action" && !replay.loading && !replay.playing;
  const differentLabel =
    differentCount === 1
      ? "单色取 1 枚"
      : differentCount === 2
        ? "异色共 2 枚"
        : "异色各 1 枚";
  body.innerHTML = `<h3 class="pending-title">模拟拿取宝石</h3><p class="pending-caption">${replay.step === 0 ? "初始局面" : `操作 ${replay.step} 后的局面`} · 点选仅用于复盘，不会执行拿取。</p><div class="mode-toggle" role="group" aria-label="模拟拿取方式"><button data-replay-mode="different" class="${replayTakeMode === "different" ? "selected" : ""}" aria-pressed="${replayTakeMode === "different"}" ${enabled && differentCount ? "" : "disabled"}>${differentLabel}</button><button data-replay-mode="same" class="${replayTakeMode === "same" ? "selected" : ""}" aria-pressed="${replayTakeMode === "same"}" ${enabled && pairAvailable ? "" : "disabled"}>同色共 2 枚</button></div>
    <div class="bank-grid">${TOKEN_COLORS.map((color) => {
      const canPair = state.bank[color] >= 4;
      const switchesToDifferent =
        replayTakeMode === "same" &&
        total(replaySelectedTokens) === 2 &&
        !replaySelectedTokens[color];
      const disabled =
        !enabled ||
        color === "gold" ||
        state.bank[color] === 0 ||
        (replayTakeMode === "same" && !canPair && !switchesToDifferent);
      const hint =
        color === "gold"
          ? "黄金只能通过预留卡牌获得"
          : switchesToDifferent
            ? "点击后切回异色各一枚"
            : canPair
              ? "连续点击两次可模拟拿取同色 2 枚"
              : "库存不足 4 枚，不能取同色 2 枚";
      return `<button class="bank-token${replaySelectedTokens[color] ? " is-selected" : ""}" data-replay-color="${color}" style="${gemStyle(color)}" ${disabled ? "disabled" : ""} title="${hint}" aria-label="模拟选择${GEMS[color].name}，库存${state.bank[color]}，已选${replaySelectedTokens[color] || 0}" aria-pressed="${Boolean(replaySelectedTokens[color])}"><span class="coin">${icon()}</span>${replaySelectedTokens[color] ? `<span class="selected-number">${replaySelectedTokens[color]}</span>` : ""}<span class="bank-name">${GEMS[color].name}</span><span class="bank-quantity">${state.bank[color]}${color !== "gold" && canPair ? '<small class="double-take-hint">可取2</small>' : ""}</span></button>`;
    }).join(
      "",
    )}</div><div class="selection-summary"><span>已选择 <strong>${total(replaySelectedTokens)}</strong> 枚${replayTakeMode === "same" ? " · 同色" : differentCount ? ` · 需要 ${differentCount} 种颜色` : ""}</span><button id="replay-take-clear" class="clear-selection" ${enabled ? "" : "disabled"}>清空</button></div><div id="replay-take-value" class="replay-take-value" role="status" aria-live="polite"></div><p class="action-hint">连续点击同色可选 2 枚（库存须 ≥4）；再点另一颜色会切回异色各 1 枚。评分按归还后的整体局面计算。</p>`;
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
    message =
      replayTakeMode === "same"
        ? "请选择库存至少 4 枚的一种颜色。"
        : `选满 ${differentTakeCount()} 种颜色后显示组合评分，也可选同色 2 枚。`;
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
      message = `<div class="replay-take-score-line"><span>组合评分</span><strong id="replay-take-score">${formatAIScore(option.score)}</strong></div><p>${AI_LEVEL_NAMES[replay.analysis.level]} · ${escapeHTML(state.players[replay.analysis.actor].name)}的行动</p>${returns ? `<div class="replay-take-returns"><span>建议归还</span>${costChips(returns)}</div>` : "<p>无需归还宝石</p>"}`;
    } else message = "此组合暂无评分，请重新评估。";
  }
  if (result.innerHTML !== message) result.innerHTML = message;
}

function selectReplayToken(color) {
  if (
    !replay ||
    replay.loading ||
    replay.playing ||
    state.phase !== "action" ||
    !COLORS.includes(color) ||
    !state.bank[color]
  )
    return;
  if (replayTakeMode === "same") {
    const previous = Object.keys(replaySelectedTokens)[0];
    if (previous && previous !== color) {
      replayTakeMode = "different";
      replaySelectedTokens = { [previous]: 1, [color]: 1 };
    } else
      replaySelectedTokens = replaySelectedTokens[color] ? {} : { [color]: 2 };
  } else if (replaySelectedTokens[color]) {
    if (
      Object.keys(replaySelectedTokens).length === 1 &&
      state.bank[color] >= 4
    ) {
      replayTakeMode = "same";
      replaySelectedTokens = { [color]: 2 };
    } else delete replaySelectedTokens[color];
  } else if (total(replaySelectedTokens) < differentTakeCount())
    replaySelectedTokens[color] = 1;
  else {
    toast(`最多选择 ${differentTakeCount()} 种颜色，请先取消一种。`);
    return;
  }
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
    const last = state.last_ai?.[state.current_player];
    body.innerHTML = `<h3 class="pending-title ai-turn-title">${thinking ? '<span class="thinking-dot"></span>AI 正在思考' : state.ai_running ? "AI 即将行动" : "AI 等待行动"}</h3><p class="pending-caption">${thinking ? "正在比较发展路线、贵族机会与对手的威胁。" : state.ai_running ? "稍后自动执行下一步，你可以暂停并逐步观战。" : "点击上方“AI 走一步”或“开始自动对局”。"}</p><div class="bank-grid ai-bank">${TOKEN_COLORS.map((c) => `<span class="bank-token" style="${gemStyle(c)}"><span class="coin">${icon()}</span><span class="bank-name">${GEMS[c].name}</span><span class="bank-quantity">${state.bank[c]}</span></span>`).join("")}</div>${last ? `<div class="ai-reason"><span>上一手思路</span><p>${escapeHTML(last.explanation)}</p><small>推演 ${last.stats.nodes} 个局面 · ${last.stats.elapsed_ms} ms</small></div>` : ""}`;
    return;
  }
  if (state.phase === "return_tokens") {
    const player = state.players[state.current_player];
    body.innerHTML = `<h3 class="pending-title">归还 ${state.tokens_to_return} 枚宝石</h3><p class="pending-caption">持有宝石超过 10 枚，请选择要归还的颜色。黄金也计入持有上限。</p>${TOKEN_COLORS.filter(
      (c) => player.tokens[c],
    )
      .map(
        (c) =>
          `<div class="return-control"><span class="return-color" style="${gemStyle(c)}">${icon()}${GEMS[c].name}<span>（${player.tokens[c]}）</span></span><span class="stepper"><button data-return="${c}" data-delta="-1" ${(returnTokens[c] || 0) === 0 ? "disabled" : ""} aria-label="少还一枚${GEMS[c].name}">−</button><span>${returnTokens[c] || 0}</span><button data-return="${c}" data-delta="1" ${(returnTokens[c] || 0) >= player.tokens[c] || total(returnTokens) >= state.tokens_to_return ? "disabled" : ""} aria-label="多还一枚${GEMS[c].name}">+</button></span></div>`,
      )
      .join(
        "",
      )}<div class="selection-summary"><span>已选择</span><strong>${total(returnTokens)} / ${state.tokens_to_return} 枚</strong></div><button id="return-confirm" class="button primary wide take-button" ${total(returnTokens) === state.tokens_to_return ? "" : "disabled"}>确认归还 ${icon("arrow")}</button>`;
    return;
  }
  if (state.phase === "choose_noble") {
    body.innerHTML = `<h3 class="pending-title">一份来自贵族的邀约</h3><p class="pending-caption">你满足了多位贵族的来访条件。本回合请选择其中一位，获得 3 点声望。</p>${state.nobles
      .filter((n) => state.eligible_nobles.includes(n.id))
      .map((n) => nobleMarkup(n, true))
      .join("")}`;
    return;
  }
  const differentCount = differentTakeCount();
  const pairAvailable = COLORS.some(canTakePair);
  if (takeMode === "same" && !pairAvailable) {
    takeMode = "different";
    selectedTokens = {};
  }
  const chosen = total(selectedTokens);
  const instruction =
    differentCount === 3
      ? "三色各取 1 枚，或库存 ≥4 时取同色 2 枚。"
      : differentCount
        ? `只剩 ${differentCount} 种普通颜色，可各取 1 枚，共 ${differentCount} 枚。${pairAvailable ? "库存 ≥4 的颜色也可取同色 2 枚。" : ""}`
        : "普通宝石已耗尽，请选择购买或预留卡牌。";
  const differentLabel =
    differentCount === 1
      ? "单色取 1 枚"
      : differentCount === 2
        ? "异色共 2 枚"
        : "异色各 1 枚";
  const hint =
    takeMode === "same"
      ? chosen === 2 && differentCount > 1
        ? "点击另一种颜色，自动切回异色各 1 枚"
        : "每次仅取同色 2 枚；该色库存须 ≥4"
      : differentCount < 3
        ? differentCount
          ? `选择剩余 ${differentCount} 种颜色即可确认，无需凑满 3 枚。`
          : "黄金只能通过预留卡牌获得。"
        : "连续点击同一种宝石两次，可选取同色 2 枚（库存须 ≥4）";
  body.innerHTML = `<p class="action-instruction">${instruction}</p><div class="mode-toggle" role="group" aria-label="拿取方式"><button data-mode="different" class="${takeMode === "different" ? "selected" : ""}" aria-pressed="${takeMode === "different"}" ${differentCount ? "" : "disabled"}>${differentLabel}</button><button data-mode="same" class="${takeMode === "same" ? "selected" : ""}" aria-pressed="${takeMode === "same"}" ${pairAvailable ? "" : "disabled"}>同色共 2 枚</button></div>
    <div class="bank-grid">${TOKEN_COLORS.map((c) => {
      const pairAvailable = canTakePair(c);
      const switchesToDifferent =
        takeMode === "same" &&
        total(selectedTokens) === 2 &&
        !selectedTokens[c];
      const disabled =
        c === "gold" ||
        state.bank[c] === 0 ||
        (takeMode === "same" && !pairAvailable && !switchesToDifferent);
      const hint =
        c === "gold"
          ? "黄金只能通过预留卡牌获得"
          : switchesToDifferent
            ? "点击后切回异色模式，两种颜色各选 1 枚"
            : pairAvailable
              ? "库存至少 4 枚，连续点击两次可选取同色 2 枚"
              : "库存不足 4 枚，不能取同色 2 枚";
      return `<button class="bank-token${selectedTokens[c] ? " is-selected" : ""}" data-color="${c}" style="${gemStyle(c)}" ${disabled ? "disabled" : ""} title="${hint}" aria-label="${GEMS[c].name}，库存${state.bank[c]}${pairAvailable ? "，可取同色两枚" : ""}${selectedTokens[c] ? `，已选${selectedTokens[c]}` : ""}" aria-pressed="${Boolean(selectedTokens[c])}"><span class="coin">${icon()}</span>${selectedTokens[c] ? `<span class="selected-number">${selectedTokens[c]}</span>` : ""}<span class="bank-name">${GEMS[c].name}</span><span class="bank-quantity">${state.bank[c]}${pairAvailable ? '<small class="double-take-hint">可取2</small>' : ""}</span></button>`;
    }).join(
      "",
    )}</div><div class="selection-summary"><span>已选择 <strong>${chosen}</strong> 枚${takeMode === "same" ? " · 同色" : differentCount ? ` · 需要 ${differentCount} 种颜色` : " · 无普通宝石可取"}</span><button id="clear-selection" class="clear-selection">清空</button></div><button id="take-confirm" class="button primary wide take-button" ${isValidTake() ? "" : "disabled"}>${isValidTake() ? `拿取 ${chosen} 枚宝石` : takeMode === "same" ? "选择一种宝石" : "选择宝石后确认"}${icon("arrow")}</button><p class="action-hint">${hint}</p>${state.legal_actions.pass ? '<button id="pass-button" class="button subtle wide">无可用行动，跳过回合</button>' : ""}`;
}

function renderReserved() {
  if (replay?.loading) {
    $("#reserve-title").textContent = "预留卡牌";
    $("#reserve-count").textContent = "加载中";
    $("#reserved-cards").innerHTML =
      '<p class="panel-caption">正在加载历史玩家的预留…</p>';
    return;
  }
  const player = state.players[state.viewer];
  const reserved = player.reserved;
  $("#reserve-title").textContent = replay
    ? `${player.name}的预留${state.controllers?.[player.id] === "ai" ? " · AI" : ""}`
    : state.controllers?.every((c) => c === "ai")
      ? "当前 AI 预留"
      : "我的预留";
  $("#reserve-count").textContent = `${reserved.length} / 3`;
  $("#reserved-cards").innerHTML =
    reserved
      .map((card) =>
        card.hidden
          ? `<div class="reserve-slot hidden-reserved">${icon()}<span>${card.level} 级预留</span></div>`
          : cardMarkup(card, { compact: true }),
      )
      .join("") +
    Array.from(
      { length: 3 - reserved.length },
      (_, i) =>
        `<div class="reserve-slot">${icon()}<span>预留席 ${reserved.length + i + 1}</span></div>`,
    ).join("");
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

function renderActualOperation() {
  const box = $("#replay-actual");
  const entry = replay && liveState.log[replay.step + 1];
  box.hidden = !replay || !entry || !showReplayScores || replay.loading;
  const score = $("#replay-actual-score");
  score.hidden = true;
  score.textContent = "";
  $("#replay-actual-note").textContent = "";
  $("#replay-decision-context").textContent = "";
  if (box.hidden) return;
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
    const parts = [AI_LEVEL_NAMES[recorded.level] || recorded.level];
    if (Number.isFinite(recorded.depth))
      parts.push(`完成 ${recorded.depth} 层`);
    if (Number.isFinite(recorded.score))
      parts.push(`当时估值 ${formatAIScore(recorded.score)}`);
    if (recorded.private) parts.push("当时估值涉及未公开手牌，仅向行动方展示");
    context.push(`实战搜索记录：${parts.join(" · ")}`);
    if (
      recorded.level !== replay.analysis.level ||
      (Number.isFinite(recorded.depth) &&
        recorded.depth !== replay.analysis.stats.depth)
    ) {
      context.push(
        `本次复盘：${AI_LEVEL_NAMES[replay.analysis.level]} · 完成 ${replay.analysis.stats.depth} 层，评分条件与实战不同`,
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
  if (!Number.isFinite(actual.score)) {
    label.textContent = "当前无法评估此操作。";
    return;
  }
  label.textContent = actual.expected ? "复盘重算期望评分" : "复盘重算评分";
  score.textContent = formatAIScore(actual.score);
  score.hidden = false;
  const notes = [];
  if (actual.action?.action === "reserve" && returnedTokensText(actual.action))
    notes.push(`实际归还：${returnedTokensText(actual.action)}`);
  if (actual.through_step > actual.step)
    notes.push(`计入后续归还或贵族选择，至操作 ${actual.through_step}`);
  if (actual.expected)
    notes.push("盲抽按当时信息计算期望，不使用后来抽到的卡牌");
  const best = replay.analysis.recommendation?.score;
  if (
    Number.isFinite(best) &&
    Math.abs(best) < 90000 &&
    Math.abs(actual.score) < 90000
  ) {
    const difference = Math.max(0, best - actual.score);
    notes.push(
      difference < 0.05
        ? "本次复盘中与 AI 建议评分一致"
        : `本次复盘中比 AI 建议低 ${difference.toFixed(1)}`,
    );
  }
  $("#replay-actual-note").textContent = notes.join("；");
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
  status.textContent = `${AI_LEVEL_NAMES[analysis.level]} · ${state.players[analysis.actor].name}的选择 · ${usesPublicAnalysis(analysis) ? "双方公开信息" : "行动方已知信息"} · 完成 ${analysis.stats.depth} 层 / 上限 ${analysis.depth_limit} 层 · ${analysis.stats.samples} 个抽样局面 · ${analysis.stats.elapsed_ms} ms${analysis.cached ? " · 已缓存" : ""}`;
  $("#replay-score-result").hidden = false;
  $("#replay-score-best").textContent = analysis.recommendation
    ? `AI 建议：${analysis.recommendation.explanation} 评分 ${formatAIScore(analysis.recommendation.score)}`
    : "当前没有可按公开信息比较的具体行动。";
  $("#replay-blind-scores").textContent = Object.entries(analysis.decks)
    .map(
      ([level, item]) =>
        `${level} 级盲抽${item.available ? "期望" : "潜力"}：${item.score === null ? "牌堆已空" : formatAIScore(item.score)}${returnedTokensText(item.action) ? `（建议归还 ${returnedTokensText(item.action)}）` : ""}`,
    )
    .join("；");
  $("#replay-hidden-scores").textContent = analysis.hidden_reserved
    .map(
      (item) =>
        `${state.players[item.player_id].name}的 ${item.level} 级盲抽预留（${item.count} 张）：期望潜力 ${formatAIScore(item.score)}`,
    )
    .join("；");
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
    }
  }, 250);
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
  replayTakeMode = "different";
  closeDialogs();
  state = liveState;
  selectedTokens = {};
  returnTokens = {};
  takeMode = "different";
  render();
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
  replayTakeMode = "different";
  closeDialogs();
  renderAction();
  renderReserved();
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
  renderReserved();
  renderLog();
  renderAIControls();
  renderReplayControls();
  $("#round-indicator").textContent =
    state.phase === "finished" ? "已结束" : `第 ${state.round} 轮`;
  $("#legend-colors").innerHTML = COLORS.map(
    (c) =>
      `<span class="legend-color" style="${gemStyle(c)}">${icon()}${GEMS[c].name}</span>`,
  ).join("");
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
      if (previous.history_length !== updated.history_length) {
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
  takeMode = "different";
  selectedTokens = {};
  returnTokens = {};
  render();
  const restarted = previous && previous.session_id !== state.session_id;
  if (previous && (restarted || previous.revision !== state.revision))
    closeDialogs();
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
    const updated = await api("/api/state");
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
        break;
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

function setAILevel(player, level) {
  return updateAIControl((current) => ({
    ai_levels: current.ai_levels.map((value, seat) => seat === player ? level : value),
  }), true);
}

function findCard(cardId) {
  return [
    ...Object.values(state.market).flat(),
    ...state.players[state.viewer].reserved,
  ].find((card) => card.id === cardId);
}

function openPublicReserved(playerId) {
  const player = state.players[playerId];
  const cards = player.public_reserved;
  const blindCount = player.reserved.length - cards.length;
  $("#public-reserved-title").textContent =
    `${player.name}的公开预留 · ${cards.length} 张`;
  $("#public-reserved-cards").innerHTML = cards.length
    ? cards.map((card) => cardMarkup(card, { publicView: true })).join("")
    : '<p class="collection-empty">暂无公开预留卡牌。</p>';
  $("#public-reserved-private").hidden = blindCount === 0;
  $("#public-reserved-private").textContent = blindCount
    ? `盲抽预留 ${blindCount} 张 · 牌面保密`
    : "";
  showDialog("#public-reserved-dialog");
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
    `<p class="eyebrow">PUBLIC RESERVED CARD</p><h2 id="card-modal-title">${card.level} 级 · ${GEMS[card.bonus].name}</h2><p class="detail-caption">${escapeHTML(owner.name)}的公开预留。购入后获得 1 个${GEMS[card.bonus].name}永久加成，以及 ${card.points} 点声望。</p><div class="detail-card-preview">${cardMarkup(card, { interactive: false })}</div><p class="detail-caption">从市场预留的卡牌对双方公开，仅预留者可以购买。</p>`;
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
    `<p class="eyebrow">${isReserved ? "YOUR RESERVED CARD" : "A NEW OPPORTUNITY"}</p><h2 id="card-modal-title">${card.level} 级 · ${GEMS[card.bonus].name}</h2><p class="detail-caption">购入后获得 1 个${GEMS[card.bonus].name}永久加成，以及 ${card.points} 点声望。</p><div class="detail-card-preview">${cardMarkup(card, { interactive: false })}</div><div class="detail-section-label">永久加成抵扣后的费用</div><div class="detail-costs">${total(card.discounted_cost) ? costChips(card.discounted_cost) : '<span class="detail-caption">已有足够加成，可免费购入</span>'}</div>
    ${canBuy ? `<div class="detail-section-label">本次支付${hasGold ? " · 可调整黄金的使用方式" : ""}</div><div class="payment-grid">${TOKEN_COLORS.map((c) => `<label class="payment-control" style="${gemStyle(c)}"><span class="coin">${icon()}</span><span>${GEMS[c].name}</span><input type="number" data-payment="${c}" aria-label="支付${GEMS[c].name}数量" min="0" max="${c === "gold" ? player.tokens.gold : Math.min(card.discounted_cost[c], player.tokens[c])}" value="${payment[c]}" ${c === "gold" || !hasGold ? "readonly" : ""}></label>`).join("")}</div><p id="payment-note" class="payment-note">${hasGold ? "减少某色支付数量，系统会用等量黄金补足。" : "费用已自动扣除永久加成。"}</p>` : '<p class="detail-caption">目前宝石不足。先收集宝石，或预留这张卡牌。</p>'}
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
    const incremental = record?.schema === 2 && record.initial && !Array.isArray(record.initial)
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

document.addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (!button || button.disabled || busy) return;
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
    selectReplayToken(button.dataset.replayColor);
    return;
  }
  if (button.dataset.replayMode || button.id === "replay-take-clear") {
    if (!replay || replay.loading || replay.playing || state.phase !== "action")
      return;
    if (button.dataset.replayMode) replayTakeMode = button.dataset.replayMode;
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
  if (button.dataset.publicReserved !== undefined) {
    openPublicReserved(Number(button.dataset.publicReserved));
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
  if (button.dataset.mode) {
    takeMode = button.dataset.mode;
    selectedTokens = {};
    renderAction();
  } else if (button.dataset.color) {
    const color = button.dataset.color;
    if (takeMode === "same") {
      const previousColor = Object.keys(cleanTokens(selectedTokens))[0];
      if (previousColor && previousColor !== color) {
        takeMode = "different";
        selectedTokens = { [previousColor]: 1, [color]: 1 };
      } else selectedTokens = selectedTokens[color] ? {} : { [color]: 2 };
    } else if (selectedTokens[color]) {
      if (
        Object.keys(cleanTokens(selectedTokens)).length === 1 &&
        canTakePair(color)
      ) {
        takeMode = "same";
        selectedTokens = { [color]: 2 };
      } else delete selectedTokens[color];
    } else if (total(selectedTokens) < differentTakeCount())
      selectedTokens[color] = 1;
    else {
      toast("最多选择三种颜色。先取消一种，再选择新的颜色。");
      return;
    }
    renderAction();
  } else if (button.id === "clear-selection") {
    selectedTokens = {};
    renderAction();
  } else if (button.id === "take-confirm") confirmTake();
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
    act({
      ...pendingAction.command,
      return_tokens: cleanTokens(plannedReturns),
    });
  } else if (button.dataset.level) {
    $("#card-detail").innerHTML =
      `<p class="eyebrow">A LITTLE LEAP OF FAITH</p><h2 id="card-modal-title">盲抽 ${button.dataset.level} 级发展卡</h2><p class="modal-intro">从牌堆顶部预留一张卡牌，只有你能查看它。${state.bank.gold > 0 ? "同时获得一枚黄金。" : "黄金库存已空，仍可预留。"}</p><button class="button primary wide" data-blind-confirm="${button.dataset.level}">确认盲抽预留 ${icon("arrow")}</button>`;
    showDialog("#card-dialog");
  } else if (button.dataset.blindConfirm)
    confirmWithReturns({
      action: "reserve",
      level: Number(button.dataset.blindConfirm),
    });
  else if (button.id === "card-reserve")
    confirmWithReturns({ action: "reserve", card_id: focusedCard.id });
  else if (button.id === "card-buy")
    act({ action: "buy", card_id: focusedCard.id, payment });
  else if (button.dataset.return) {
    const color = button.dataset.return;
    returnTokens[color] = Math.max(
      0,
      (returnTokens[color] || 0) + Number(button.dataset.delta),
    );
    renderAction();
  } else if (button.id === "return-confirm")
    act({ action: "return_tokens", tokens: cleanTokens(returnTokens) });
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
refresh();
setInterval(() => {
  if (!document.hidden) refresh();
}, 4000);
