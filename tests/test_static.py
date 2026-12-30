"""Browser integration test for the generated static site."""

import json
import os
import unittest
from contextlib import ExitStack
from functools import partial
from http.server import SimpleHTTPRequestHandler
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urlsplit

from build_static import ROOT, build
from gemulator.ai.backend.browser import _entity_request, _feature_tables, _policy_request
from gemulator.ai.mcts.action_ids import action_indices, noble_slots
from gemulator.ai.mcts.board import encode_entity_board, entity_inputs, noble_entities
from gemulator.ai.mcts.features import _layout, target_entity, variant_entity
from gemulator.catalog import COLORS
from gemulator.engine import new_game
from gemulator.rules import legal_moves
from serve_static import StaticHandler, StaticServer
from tests.scenarios import crowded_game, give_tokens, grant, mixed_reservation_position, two_turn_game


class Handler(StaticHandler):
    def end_headers(self):
        SimpleHTTPRequestHandler.end_headers(self)

    def log_message(self, *args):
        pass


def browser_executable():
    for candidate in (
        Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _check_bank(page, stock, selected):
    assert page.evaluate("state.bank") == stock
    counts = page.locator("button.bank-token").evaluate_all("""buttons => Object.fromEntries(
        buttons.map(button => [
            button.dataset.color || button.dataset.replayColor,
            [Number(button.querySelector('.bank-quantity').firstChild.textContent),
             Number(button.querySelector('.selected-number')?.textContent || 0)],
        ])
    )""")
    assert counts == {color: [count - selected.get(color, 0), selected.get(color, 0)] for color, count in stock.items()}


def _check_return(page, stock, players, selected, taken=None):
    taken = taken or {}
    assert page.evaluate("state.bank") == stock
    assert page.evaluate("state.players.map(player => player.tokens)") == players
    counts = page.locator("#action-body [data-return-color]").evaluate_all("""buttons => Object.fromEntries(
        buttons.map(button => [
            button.dataset.returnColor,
            [Number(button.querySelector('.bank-quantity').firstChild.textContent),
             button.querySelector('.bank-count-hint').textContent,
             Number(button.querySelector('.selected-number')?.textContent || 0)],
        ])
    )""")
    held = {color: count + taken.get(color, 0) - selected.get(color, 0) for color, count in players[0].items()}
    assert counts == {
        color: [count - taken.get(color, 0) + selected.get(color, 0), f"持有{held[color]}", selected.get(color, 0)]
        for color, count in stock.items()
    }
    seats = page.locator(".player-panel").evaluate_all("""panels => panels.map(panel => {
        const chips = [...panel.querySelectorAll('[data-token-color]')];
        return [Object.fromEntries(chips.map(chip => [chip.dataset.tokenColor, Number(chip.lastElementChild.textContent)])),
            Number(panel.querySelector('.token-total strong').textContent)];
    })""")
    assert seats == [[held, sum(held.values())], [players[1], sum(players[1].values())]]


def _full_policy(actions, nobles):
    groups, variants = _layout(actions)
    targets = [(kind, target, target_entity(target)) for kind, group in groups for target, _ in group]
    options = [
        (kind, target, [(leaf, variant_entity(actions[leaf], nobles)) for leaf in leaves]) for kind, target, leaves in variants
    ]
    return json.dumps((len(actions), groups, options, targets))


def _check_batched_predictions(page):
    returning = crowded_game(1, nobles=False)
    give_tokens(returning, 1, {"gold": 1})
    returning["phase"] = "return_tokens"
    choosing = crowded_game(0)
    choosing["phase"] = "choose_noble"
    depleted = new_game(seed=8)
    depleted["players"][0]["cards"].extend(depleted["decks"]["3"])
    depleted["decks"]["3"].clear()
    games = [new_game(seed=i) for i in range(3)] + [
        returning,
        choosing,
        depleted,
        mixed_reservation_position(),
        crowded_game(0),
    ]
    inputs = []
    for game in games:
        slots = noble_slots(game)
        actions = action_indices(game, legal_moves(game), slots)
        nobles = noble_entities(game, slots)
        state = encode_entity_board(game)
        entities = json.dumps(entity_inputs(state))
        compact = _entity_request(game)
        inputs.append((_policy_request(actions, nobles), entities, compact, _full_policy(actions, nobles)))
    # Same board, different legal actions.
    inputs.append((_policy_request(actions[:1], nobles), entities, compact, _full_policy(actions[:1], nobles)))
    assert page.evaluate(
        """async ([inputs, table]) => {
        const {createPredictor, loadSimd} = await import('./inference.mjs');
        const {createFeatures} = await import('./features.mjs');
        const encoder = createFeatures(table);
        const identical = (a, b) => Array.isArray(a)
            ? a.length === b.length && a.every((x, i) => identical(x, b[i]))
            : Object.is(a, b);
        for (const [request, full, compact, policy] of inputs) {
            if (!identical(JSON.parse(full), encoder.board(JSON.parse(compact)))) {
                throw Error('Compact input changed a feature');
            }
            if (!identical(JSON.parse(policy), encoder.policy(request))) throw Error('Policy layout mismatch');
        }
        const weights = await fetch('./model.bin.gz');
        const buffer = await new Response(weights.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
        const single = createPredictor(buffer);
        const expected = inputs.map(([, entities, , policy]) => single(policy, entities));
        const simd = await loadSimd();
        if (!simd) throw Error('Missing SIMD kernel in generated site');
        const exports = new Set(WebAssembly.Module.exports(simd).map(item => item.name));
        for (const name of ['s96_96', 's96_32', 'scores', 'values', 'norm96', 'gelu']) {
            if (!exports.has(name)) throw Error('Missing SIMD export ' + name);
        }
        const kernel = new WebAssembly.Instance(simd).exports;
        // Include both saturated tails and verify that adjacent rows are untouched.
        const activation = new Float64Array(kernel.memory.buffer, 0, 3 * 288 + 4);
        activation.fill(123);
        const batch = activation.subarray(2, -2);
        for (let i = 0; i < batch.length; i++) batch[i] = (i - batch.length / 2) / 24;
        const expectedGelu = batch.map(x => 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))));
        kernel.gelu(batch.byteOffset, batch.length, 0);
        if (!batch.every((x, i) => Math.abs(x - expectedGelu[i]) <= 1e-13) ||
            activation[1] !== 123 || activation[activation.length - 2] !== 123) {
            throw Error('Incorrect in-place FP64 GELU');
        }
        // Four rows exercise one full tile and one partial tile. Independently
        // round every multiply and add to detect FMA or a bias-first kernel.
        const heap = new Float32Array(kernel.memory.buffer);
        for (const [width, outputs] of [[96,96], [96,288], [288,96]]) {
            const weights = 6 * width;
            const out = weights + (width + 1) * outputs;
            for (let i = 0; i < out; i++) heap[i] = Math.sin(i + 1);
            kernel['f32_' + width + '_' + outputs](weights * 4, 4, out * 4);
            for (let row = 0; row < 4; row++) {
                for (let col = 0; col < outputs; col++) {
                    const bias = weights + Math.floor(col / 12) * (width + 1) * 12 + col % 12;
                    let sum = 0;
                    for (let k = 0; k < width; k++) {
                        sum = Math.fround(sum + Math.fround(heap[row * width + k] * heap[bias + (k + 1) * 12]));
                    }
                    if (heap[out + row * outputs + col] !== Math.fround(sum + heap[bias])) {
                        throw Error('Incorrect FP32 projection');
                    }
                }
            }
        }
        const mixed = createPredictor(buffer, simd);
        const reference = inputs.map(([, entities, , policy]) => mixed(policy, entities));
        const close = (a, b) => Array.isArray(a)
            ? a.length === b.length && a.every((x, i) => close(x, b[i]))
            : Number.isFinite(a) && Math.abs(a - b) <= 5e-6;
        if (!reference.every((row, i) => close(JSON.parse(row), JSON.parse(expected[i])))) {
            throw Error('Mixed precision prediction outside FP64 tolerance');
        }
        if (reference.every((row, i) => row === expected[i])) throw Error('FP32 projections were not used');
        const check = module => {
            const batched = createPredictor(buffer, module);
            const rows = module ? reference : expected;
            // Vary board boundaries and order, then exercise duplicate and cached inputs.
            return [[0,1,2,3,4,5,6,7], [7,8,8,0], [6], [7,6,0,8,1]].every((indices, batch) => {
                const suffix = batch === 3 ? ' ' : '';
                const results = batched.batch(indices.map(i => inputs[i][0]), indices.map(i => inputs[i][2] + suffix), encoder);
                return results.length === indices.length && results.every((result, i) => result === rows[indices[i]]);
            });
        };
        if (!check(simd)) throw Error('Batch composition changed a mixed precision prediction');
        const originalFetch = globalThis.fetch;
        try {
            for (const response of [new Response(null, {status: 404}), new Response('invalid wasm')]) {
                globalThis.fetch = async () => response;
                const fallback = await loadSimd();
                if (fallback !== null || !check(fallback)) throw Error('FP64 fallback failed');
            }
        } finally {
            globalThis.fetch = originalFetch;
        }
        return true;
    }""",
        [inputs, _feature_tables()],
    )


def _check_table_layout(page):
    original = page.viewport_size
    for width, height in (
        (2560, 1440),
        (1920, 1080),
        (1536, 811),
        (1366, 650),
        (1180, 746),
        (1024, 568),
        (820, 1060),
        (899, 750),
        (540, 681),
        (390, 568),
        (390, 700),
        (375, 620),
        (320, 568),
        (390, 900),
    ):
        page.set_viewport_size({"width": width, "height": height})
        page.evaluate("""() => {
            const original = state;
            const card = {...state.market[1][0], cost: {white: 1, blue: 2, black: 3, red: 4}};
            const players = [
                {...state.players[0], reserved: [card, state.market[2][0]], public_reserved: [card],
                    cards: [...state.players[0].cards, card], card_count: 10},
                {...state.players[1], card_count: 20, score: 15, name: '长昵称'.repeat(6),
                    tokens: {white: 2, blue: 2, red: 2, green: 2, black: 2, gold: 1}},
            ];
            const renderSeats = (nobles) => {
                state = {...original, players: players.map((player, i) => ({...player, nobles: nobles[i]}))};
                renderPlayers();
                return [...document.querySelectorAll('.player-panel')].map(panel => {
                    const {width, height, top} = panel.getBoundingClientRect();
                    const identity = panel.querySelector('.player-top').getBoundingClientRect();
                    const counters = panel.querySelector('.player-score');
                    const score = counters.getBoundingClientRect();
                    const resources = panel.querySelector('.player-resources').getBoundingClientRect();
                    if (Math.abs(score.right - resources.right) > 0.5 || counters.scrollWidth > counters.clientWidth + 1 ||
                        identity.right > score.left || Math.abs(identity.top + identity.height / 2 - score.top - score.height / 2) > 0.5)
                        throw Error(`Player counters do not fit at ${innerWidth}×${innerHeight}`);
                    const sameRow = (a, b) => {
                        const left = a.getBoundingClientRect(), right = b.getBoundingClientRect();
                        return Math.abs(left.top + left.height / 2 - right.top - right.height / 2) < 1;
                    };
                    const [prestige, gems] = panel.querySelectorAll('.score-value');
                    const name = panel.querySelector('.player-name').getBoundingClientRect();
                    const seat = panel.querySelector('.player-position');
                    const position = seat.getBoundingClientRect();
                    const gold = panel.querySelector('.gold-label');
                    const columnsMatch = [...prestige.children].every((item, i) => {
                        const other = gems.children[i];
                        return Math.abs(item.getBoundingClientRect().right - other.getBoundingClientRect().right) < 1 &&
                            getComputedStyle(item).fontSize === getComputedStyle(other).fontSize;
                    });
                    if (Math.abs(position.left - name.left) > 0.5 || Math.abs(position.top - name.bottom - 3) > 0.5 ||
                        !sameRow(panel.querySelector('.avatar'), seat.parentElement) ||
                        seat.scrollWidth > seat.clientWidth + 1 || !sameRow(gold.previousElementSibling, gold) ||
                        prestige.getBoundingClientRect().bottom > gems.getBoundingClientRect().top || !columnsMatch)
                        throw Error(`Misaligned player information at ${innerWidth}×${innerHeight}`);
                    const contentTop = Math.min(identity.top, score.top);
                    const tag = panel.querySelector('.turn-tag')?.getBoundingClientRect();
                    if (contentTop - top < 12 || (tag && contentTop - tag.bottom < 1))
                        throw Error(`Insufficient space above player information at ${innerWidth}×${innerHeight}`);
                    const footer = panel.querySelector('.player-footer').getBoundingClientRect();
                    const noble = panel.querySelector('.noble-owned').getBoundingClientRect();
                    const button = panel.querySelector('.collection-button').getBoundingClientRect();
                    if (footer.height < 13 || Math.abs(button.right - footer.right) > 0.1 || noble.right > button.left)
                        throw Error(`Player footer does not fit at ${innerWidth}×${innerHeight}: ` +
                            JSON.stringify({footer, noble, button}));
                    return [width, height, top, footer.height, button.top];
                });
            };
            try {
                const empty = JSON.stringify(renderSeats([[], []]));
                if ([...document.querySelectorAll('.noble-owned')].some(row => row.textContent.trim()))
                    throw Error('Noble line should be blank before a visit');
                const first = state.nobles.slice(0, 1), second = state.nobles.slice(1);
                for (const counts of [[first, []], [first, second]]) {
                    if (JSON.stringify(renderSeats(counts)) !== empty)
                        throw Error('Receiving a noble changed the player layout');
                }
                showBonusCards(document.querySelector(`[data-bonus-player="0"][data-bonus-color="${card.bonus}"]`));
            } finally {
                state = original;
            }
        }""")
        page.wait_for_function(
            """() => {
            const rect = selector => document.querySelector(selector).getBoundingClientRect();
            const market = rect('.market .gem-card');
            const log = rect('.action-column');
            const panel = rect('.action-panel');
            const players = rect('.players-column');
            const heading = rect('.players-column > .section-label');
            const titleSize = selector => getComputedStyle(document.querySelector(selector + ' > span:first-child')).fontSize;
            if (titleSize('.players-column > .section-label') !== titleSize('.market-heading')) return false;
            const first = rect('#players > .player-panel:first-child');
            const second = rect('#players > .player-panel:last-child');
            const stacked = innerWidth < 900 || (innerWidth < 1100 && innerWidth <= innerHeight);
            if (stacked !== (log.top >= rect('#nobles').bottom)) return false;
            if (!heading.height || heading.bottom > rect('.turn-tag').top) return false;
            if (stacked) {
                if (panel.bottom > heading.top || players.bottom > rect('.market-heading').top ||
                    first.right > second.left || Math.abs(first.top - second.top) > 0.5 ||
                    Math.abs(first.width - second.width) > 0.5 || second.right > players.right + 0.5) return false;
            } else if (players.right > panel.left || Math.abs(panel.top - players.top) > 0.5) return false;
            const bottom = Math.max(players.bottom, rect('#nobles').bottom, stacked ? 0 : log.bottom);
            if (bottom - rect('#game').top > innerHeight || market.height < 43.9) return false;
            const nobles = rect('#nobles');
            if (nobles.height > 51 || ![...document.querySelectorAll('#nobles .noble')].every(tile => {
                const box = selector => tile.querySelector(selector).getBoundingClientRect();
                const name = box('.noble-name'), points = box('.noble-points'), cost = box('.noble-cost');
                if (!box('.noble-name svg').width || tile.scrollHeight > tile.clientHeight + 1 ||
                    tile.scrollWidth > tile.clientWidth + 1) return false;
                const card = tile.getBoundingClientRect();
                const centerY = rect => (rect.top + rect.bottom) / 2;
                const label = box('.noble-points span');
                const digit = document.createRange();
                digit.selectNodeContents(tile.querySelector('.noble-points strong'));
                const number = digit.getBoundingClientRect();
                if (!label.width || Math.abs(centerY(name) - centerY(label)) >= 1 ||
                    number.top < card.top || centerY(number) >= centerY(label)) return false;
                if (nobles.width > 559) return name.right <= cost.left && cost.right <= points.left;
                const leftGap = box('.cost-chip:first-child').left - card.left;
                const rightGap = card.right - box('.cost-chip:last-child').right;
                return name.right <= points.left && cost.top >= Math.max(name.bottom, points.bottom)
                    && Math.abs(leftGap - rightGap) < 1;
            })) return false;
            const owned = document.querySelectorAll('.player-footer > .noble-owned');
            if (owned.length !== 2 || ![...owned].every((row, i) => {
                const box = row.getBoundingClientRect();
                const seat = row.closest('.player-panel');
                return row.textContent.trim() === `已获 ${i + 1} 位贵族来访` && row.querySelector('svg') &&
                    box.top >= seat.querySelector('.player-reserved-cards').getBoundingClientRect().bottom &&
                    box.bottom <= seat.getBoundingClientRect().bottom && row.scrollWidth <= row.clientWidth;
            })) return false;
            const decks = document.querySelectorAll('.market-row > .deck');
            if (decks.length !== 3 || ![...decks].every(deck => {
                const {width, height} = deck.getBoundingClientRect();
                const level = deck.dataset.level;
                if (deck.querySelector('.deck-level').textContent !== 'LEVEL ' + 'I'.repeat(level) ||
                    deck.querySelector('.deck-count').textContent !== `剩 ${state.deck_counts[level]} 张` ||
                    deck.querySelector('svg')) return false;
                return Math.abs(width - market.width) < 0.5 && Math.abs(height - market.height) < 0.5;
            })) return false;
            const slots = document.querySelectorAll('.gem-card, .reserve-slot');
            return slots.length === 19 && [...slots].every(slot => {
                const {width, height} = slot.getBoundingClientRect();
                return width > 0 && Math.abs(height - width * 9 / 8) < 0.5;
            });
        }""",
            timeout=3000,
        )
        page.evaluate("""() => {
            const layout = () => ['.players-column', '.action-panel', '.market', '.market .gem-card', '#nobles']
                .map(s => {
                    const box = document.querySelector(s).getBoundingClientRect();
                    return [box.width, box.height, box.top - document.querySelector('#game').getBoundingClientRect().top];
                });
            const checkBank = () => {
                const heading = document.querySelector('.turn-heading').getBoundingClientRect();
                const bank = document.querySelector('.bank-grid').getBoundingClientRect();
                const controls = document.querySelector('.take-footer').getBoundingClientRect();
                if (heading.bottom >= bank.top || bank.bottom >= controls.top)
                    throw Error('Expected separate turn, bank and action rows');
                const undo = document.querySelector('#undo-action');
                if (undo && (!undo.disabled || undo.getBoundingClientRect().right > controls.right))
                    throw Error('Idle undo should be disabled and fit in the turn controls');
                const tokens = document.querySelectorAll('.bank-token');
                if (tokens.length !== 6) throw Error('Expected six bank slots');
                for (const token of tokens) {
                    const rect = selector => token.querySelector(selector).getBoundingClientRect();
                    const icon = rect('.coin'), name = rect('.bank-name'), count = rect('.bank-quantity');
                    if (icon.right > name.left || icon.right > count.left || name.bottom > count.top ||
                        token.scrollWidth > token.clientWidth + 1) throw Error('Misaligned bank token');
                }
            };
            checkBank();
            const cardTextPositions = () => Array.from(
                document.querySelectorAll('.market :is(.deck-level, .deck-count, .card-level, .card-points, .card-cost)'),
                el => [el.offsetLeft, el.offsetTop],
            );
            const positions = JSON.stringify(cardTextPositions());
            const live = JSON.stringify(layout());
            const original = state;
            const detail = document.querySelector('#card-detail');
            const dialog = detail.closest('dialog');
            detail.innerHTML = `<div class="detail-card-preview">${cardMarkup(original.market[1][0], {interactive:false})}
                <div class="deck" data-level="3">${deckFaceMarkup(3)}</div></div>`;
            dialog.showModal();
            const checkScale = (element, reference, dimensions) => {
                const box = element.parentElement.getBoundingClientRect();
                const base = reference.parentElement.getBoundingClientRect();
                const ratio = box.width / base.width;
                const actual = dimensions(element, box), expected = dimensions(reference, base);
                // Allow for subpixel rounding on both faces before comparing their scaled geometry.
                if (actual.some((value, i) => Math.abs(value - expected[i] * ratio) > 0.1 * (1 + ratio)))
                    throw Error('Card proportions differ: ' + element.className + ' ' + JSON.stringify({actual, expected, ratio}));
            };
            const faces = document.querySelectorAll(
                '.market .gem-card, .player-reserved-cards .gem-card, .bonus-preview-cards .gem-card, .detail-card-preview .gem-card',
            );
            const checkFaces = () => {
                for (const face of faces) {
                    const {width, height} = face.getBoundingClientRect();
                    if (Math.abs(height - width * 9 / 8) > 0.2) throw Error('Wrong card aspect ratio');
                    const cost = face.querySelector('.card-cost');
                    checkScale(cost, faces[0].querySelector('.card-cost'), (el, box) => {
                        const costs = el.getBoundingClientRect();
                        const chip = el.firstElementChild;
                        return [costs.left - box.left, box.bottom - costs.bottom, chip.getBoundingClientRect().width,
                            parseFloat(getComputedStyle(chip).fontSize)];
                    });
                    for (const selector of ['.card-top', '.card-center']) {
                        checkScale(face.querySelector(selector), faces[0].querySelector(selector), (el, box) => {
                            const {left, top} = el.getBoundingClientRect();
                            return [left - box.left, top - box.top,
                                parseFloat(getComputedStyle(el.querySelector('strong, .card-level')).fontSize)];
                        });
                    }
                }
            };
            try {
                checkFaces();
                const item = {kind:'action', best_action:'buy', score:100, forced_win:true, visits:3200};
                const cards = Object.fromEntries([...document.querySelectorAll('[data-card-id]')]
                    .map(el => [el.dataset.cardId, item]));
                const loss = {...item, score:-100, forced_win:false, forced_loss:true};
                replay = {analysisStatus:'ready', analysis:{cards, decks:{1:loss, 2:item, 3:item}}};
                renderTurnHeading();
                renderAction();
                refreshRatingBadges();
                checkBank();
                checkFaces();
                if (live !== JSON.stringify(layout())) throw Error('Replay resized the table');
                if (positions !== JSON.stringify(cardTextPositions())) throw Error('Ratings moved card text');
                for (const deck of document.querySelectorAll('.market-row > .deck')) {
                    const rating = deck.querySelector('.ai-card-rating').getBoundingClientRect();
                    const face = deck.nextElementSibling;
                    const level = getComputedStyle(deck.querySelector('.deck-level'));
                    const other = getComputedStyle(face.querySelector('.card-level'));
                    if (level.fontFamily !== other.fontFamily || level.fontWeight !== other.fontWeight ||
                        Math.abs(parseFloat(level.fontSize) - parseFloat(other.fontSize)) > 0.01)
                        throw Error('Deck level should match the card font');
                    if (deck.querySelector('.ai-card-rating > span').textContent !== '盲抽')
                        throw Error('Unexpected deck rating label');
                    const reference = face.querySelector('.ai-card-rating').getBoundingClientRect();
                    const box = deck.getBoundingClientRect(), card = face.getBoundingClientRect();
                    const info = deck.querySelector('.deck-info').getBoundingClientRect();
                    if (Math.abs(info.left + info.width / 2 - box.left - box.width / 2) > 0.5 ||
                        Math.abs(info.top + info.height / 2 - box.top - box.height / 2) > 0.5)
                        throw Error('Deck text must stay centered');
                    if (deck.querySelector('.deck-count').getBoundingClientRect().bottom > rating.top ||
                        Math.abs((box.right - rating.right) - (card.right - reference.right)) > 0.5 ||
                        Math.abs((box.bottom - rating.bottom) - (card.bottom - reference.bottom)) > 0.5)
                        throw Error('Deck rating must align with the card rating');
                }
                const marketRating = document.querySelector('.market .gem-card .ai-card-rating');
                const reserves = document.querySelectorAll('.player-reserved-cards .gem-card .ai-card-rating');
                if (reserves.length !== 2) throw Error('Expected face-up and blind reserve ratings');
                for (const badge of reserves) {
                    const style = getComputedStyle(badge), marketStyle = getComputedStyle(marketRating);
                    if (style.backgroundColor !== marketStyle.backgroundColor || style.color !== marketStyle.color)
                        throw Error('Reserve rating colors differ from market');
                    for (const selector of ['span', 'strong', '.ai-card-visits']) {
                        const expected = getComputedStyle(marketRating.querySelector(selector));
                        const actual = getComputedStyle(badge.querySelector(selector));
                        if (actual.fontFamily !== expected.fontFamily || actual.fontWeight !== expected.fontWeight)
                            throw Error('Reserve rating font differs from market: ' + selector);
                    }
                }
                for (const badge of document.querySelectorAll('.ai-card-rating')) {
                    const outer = badge.getBoundingClientRect();
                    const cost = badge.parentElement.querySelector('.card-cost');
                    if (cost && cost.getBoundingClientRect().right > outer.left)
                        throw Error('Rating overlaps the purchase cost');
                    const score = badge.querySelector('strong');
                    if (!getComputedStyle(score).fontFamily.startsWith('Georgia')) throw Error('Wrong score font');
                    checkScale(badge, marketRating, (el, box) => {
                        const rating = el.getBoundingClientRect();
                        return [box.right - rating.right, box.bottom - rating.bottom, rating.width, rating.height,
                            parseFloat(getComputedStyle(el.querySelector('strong')).fontSize)];
                    });
                    for (const field of badge.children) {
                        const box = field.getBoundingClientRect();
                        if (!box.width || field.scrollWidth > field.clientWidth + 1 ||
                            box.left < outer.left - 0.1 || box.right > outer.right + 0.1 ||
                            box.bottom > outer.bottom + 0.1 || box.top < outer.top - 0.1)
                            throw Error('Clipped rating: ' + field.outerHTML);
                    }
                }
                const chips = [...document.querySelector('.player-reserved-cards .card-cost').children];
                if (new Set(chips.map(chip => chip.offsetTop)).size !== 2) throw Error('Expected two cost rows');
                state = {...original, phase:'finished', winners:[0]};
                for (const mode of [replay, null]) {
                    replay = mode && {...mode, step: state.history_length + 1};
                    renderTurnHeading();
                    renderAction();
                    const panel = document.querySelector('.action-panel');
                    if (panel.querySelector('.bank-grid, .take-footer, .replay-take-panel'))
                        throw Error('Token selection still present at game end');
                    const heading = panel.querySelector('.turn-heading');
                    const restart = heading.querySelector('[data-new-game]');
                    if (!heading.textContent.includes('对局结束') || heading.querySelector('.round-indicator') ||
                        Boolean(restart) !== !replay || panel.querySelector('.result-summary button'))
                        throw Error('Incorrect game result controls');
                    const title = heading.getBoundingClientRect();
                    const winner = panel.querySelector('.result-summary h3').getBoundingClientRect();
                    const score = panel.querySelector('.result-score').getBoundingClientRect();
                    const caption = panel.querySelector('.result-caption').getBoundingClientRect();
                    if ((restart && Math.abs(restart.getBoundingClientRect().right - title.right) > 0.5) ||
                        title.bottom > winner.top || Math.abs(winner.left + winner.right - score.left - score.right) > 1 ||
                        winner.bottom > score.top || score.bottom > caption.top ||
                        caption.bottom > panel.getBoundingClientRect().bottom)
                        throw Error('Misaligned game result');
                    if (live !== JSON.stringify(layout())) throw Error('Game result resized the table');
                }
                state = {...original, market: {...original.market, 1: original.market[1].slice(0, 1)},
                    deck_counts: {...original.deck_counts, 1: 0}};
                renderBoard();
                const row = document.querySelector('.market-row:last-child');
                const card = row.querySelector('.gem-card').getBoundingClientRect();
                if (row.scrollWidth > row.clientWidth + 1 || row.querySelectorAll('.empty-slot').length !== 3 ||
                    ![...row.children].every(slot => {
                        const box = slot.getBoundingClientRect();
                        return Math.abs(box.width - card.width) < 0.5 && Math.abs(box.height - card.height) < 0.5;
                    })) throw Error('Sold-out slots changed market card sizes');
            } finally {
                dialog.close();
                detail.innerHTML = '';
                state = original;
                replay = null;
                renderTurnHeading();
                renderAction();
                renderBoard();
                refreshRatingBadges();
            }
        }""")
    page.evaluate("renderPlayers()")
    if original:
        page.set_viewport_size(original)


def _check_purchase(page):
    def load_position(tokens, *, reserved=False):
        game = new_game(seed=42)
        give_tokens(game, 0, tokens)
        if reserved:
            game["market"]["1"].remove("c17")
            game["players"][0]["reserved"].append("c17")
        game.pop("log")
        page.evaluate(
            """async initial => {
            const record = {schema:'gemulator-record-3', initial, actions:[], controllers:['human','ai'], ai_levels:['fast','fast']};
            const updated = await api('/test/position', {method:'POST', body:JSON.stringify({revision:state.revision, record})});
            acceptState(updated, {handoff:false});
        }""",
            game,
        )

    def begin_purchase(card):
        card.click()
        assert not page.locator("#card-dialog input").count()
        page.locator("#card-dialog").get_by_role("button", name="选择支付宝石", exact=True).click()
        assert not page.locator("#card-dialog").is_visible()
        assert card.evaluate("el => el.classList.contains('is-purchase-selected')")
        assert card.evaluate(
            "el => getComputedStyle(el, '::before').borderRightColor === getComputedStyle(el, '::before').borderTopColor"
        )

    def check_payment(**paid):
        amounts = page.locator("#action-body [data-payment-color]").evaluate_all("""buttons => Object.fromEntries(
            buttons.map(button => {
                const color = button.dataset.paymentColor, count = Number(button.querySelector('.selected-number')?.textContent || 0);
                const stock = Number(button.querySelector('.bank-quantity').firstChild.textContent);
                const seat = document.querySelector(`.player-panel.active [data-token-color="${color}"]`);
                if (stock !== state.bank[color] + count || Number(seat.lastElementChild.textContent) !== state.players[state.current_player].tokens[color] - count)
                    throw Error('Payment preview does not conserve tokens');
                return [color, count];
            })
        )""")
        assert {color: count for color, count in amounts.items() if count} == paid
        assert page.locator("#action-body .selection-summary > span").inner_text() == f"消耗 {sum(paid.values())} 枚"
        assert not page.locator("#players .selected-number").count()

    load_position({"green": 2, "red": 1, "gold": 2})
    stock = page.evaluate("state.bank")
    page.locator('#action-body [data-color="blue"]').click()
    card = page.locator('#market [data-card="c17"]')
    begin_purchase(card)
    check_payment(green=2, red=1)
    green = page.locator('#action-body [data-payment-color="green"]')
    red = page.locator('#action-body [data-payment-color="red"]')
    gold = page.locator('#action-body [data-payment-color="gold"]')
    reset = page.get_by_role("button", name="恢复默认")
    assert gold.is_disabled() and reset.is_disabled()
    green.click()
    page.evaluate("setAILevel(1, 'standard')")
    check_payment(green=1, red=1, gold=1)
    green.click()
    check_payment(red=1, gold=2)
    assert red.is_disabled()
    green.click()
    check_payment(green=2, red=1)
    red.click()
    page.locator('#players [data-payment-color="green"]').click()
    check_payment(green=1, gold=2)
    reset.click()
    check_payment(green=2, red=1)
    red.click()
    page.get_by_role("button", name="撤回动作").click()
    assert not page.locator(".is-purchase-selected, [data-payment-color]").count()
    assert page.evaluate("state.history_length") == 0
    _check_bank(page, stock, {"blue": 1})

    begin_purchase(card)
    red.click()
    card.click()
    page.locator("#card-dialog").get_by_role("button", name="确认购买", exact=True).click()
    page.wait_for_function("!busy && state.history_length === 1 && state.current_player === 1")
    assert not page.locator("#card-dialog").is_visible()
    assert page.evaluate("state.players[0].cards.some(card => card.id === 'c17')")
    assert page.evaluate("state.log[1].action.payment") == dict.fromkeys(COLORS, 0) | {"green": 2, "gold": 1}
    assert not page.locator(".is-purchase-selected, [data-payment-color]").count()

    load_position({"green": 2, "gold": 1}, reserved=True)
    page.set_viewport_size({"width": 320, "height": 568})
    begin_purchase(page.locator('.player-reserved-cards [data-card="c17"]'))
    check_payment(green=2, gold=1)
    assert page.locator("#action-body [data-payment-color]:disabled").count() == 6
    assert not page.locator("#players [data-payment-color]").count()
    assert page.locator("#purchase-confirm").is_enabled()
    assert page.locator(".take-footer").evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    page.locator("#purchase-confirm").click()
    page.wait_for_function("!busy && state.history_length === 1 && state.current_player === 1")
    assert page.evaluate("state.log[1].action.payment") == dict.fromkeys(COLORS, 0) | {"green": 2, "gold": 1}


def _check_shared_analysis(page):
    result = page.evaluate("""async () => {
        const results = [];
        for (const viewer of [0, 1]) {
            const controllers = [new AbortController(), new AbortController()];
            const url = '/api/replay-analysis?step=0&level=fast&viewer=' + viewer;
            const requests = controllers.map(({signal}, i) =>
                Gemulator.request(viewer ? url : url + '&request_id=shared-' + i, {signal})
                    .then(report => report.stats.simulations, error => error.status));
            await Gemulator.getState();
            controllers[viewer].abort();
            results.push(await Promise.all(requests));
            if (!(await Gemulator.request(url)).cached) throw Error('Missing shared analysis');
        }
        return results;
    }""")
    assert result == [[409, 400], [400, 409]]


def _check_game(page, address):
    page.goto(address)
    page.wait_for_function("Gemulator.engine === 'micropython' && typeof state !== 'undefined' && state !== null")
    _check_batched_predictions(page)
    _check_shared_analysis(page)
    assert page.evaluate("""() => [
        formatReplayScore({score: -100}), formatReplayScore({score: -100, forced_loss: true}),
        formatReplayScore({score: -99.95}), formatReplayScore({score: -99.94}),
        formatReplayScore({score: 100}), formatReplayScore({score: 100, forced_win: true})
    ]""") == ["≤-99.9", "-100.0", "≤-99.9", "-99.9", "≥99.9", "+100.0"]
    assert page.locator(".gem-card").count() == 12
    assert page.locator("#nobles .noble-name").all_text_contents() == page.evaluate(
        "state.nobles.map(({id}) => '贵族 ' + id.slice(1))"
    )
    assert page.locator(".player-resources .mini-label:first-child").all_inner_texts() == [
        "已购卡牌",
        "已购卡牌",
    ]
    page.evaluate(r"""() => {
        const root = document.documentElement, theme = root.dataset.theme;
        const player = state.players[0], tokens = player.tokens;
        try {
            for (const mode of ['light', 'dark']) {
                root.dataset.theme = mode;
                const colors = [7, 8, 10, 11].map(count => {
                    player.tokens = {white: 2, blue: 2, green: 1, red: 1, black: 1, gold: count - 7};
                    renderPlayers();
                    const total = document.querySelector('.token-total');
                    if (total.innerText.replace(/\s/g, '') !== count + '/10宝石')
                        throw Error('Missing token count or limit');
                    return getComputedStyle(total.querySelector('strong')).color;
                });
                if (colors[1] !== colors[2] || new Set(colors).size !== 3)
                    throw Error('Incorrect token warning colors in ' + mode);
            }
        } finally {
            if (theme === undefined) delete root.dataset.theme;
            else root.dataset.theme = theme;
            player.tokens = tokens;
            renderPlayers();
        }
    }""")
    page.evaluate("""() => {
        const noble = {name: '贵族 07', requirements: {white: 3, blue: 3, green: 3}};
        const player = state.players[state.viewer];
        const original = player.bonuses;
        const tile = document.createElement('div');
        try {
            player.bonuses = {...original, white: 4, blue: 1, green: 2};
            tile.innerHTML = nobleMarkup(noble);
            if (!tile.firstChild.title.includes('钻石卡牌 x3、蓝宝石卡牌 x3、祖母绿卡牌 x3') ||
                !tile.firstChild.title.includes('还需 蓝宝石卡牌 x2、祖母绿卡牌 x1') ||
                tile.querySelector('.cost-chip[title]') || tile.textContent.includes('还需'))
                throw Error('Incorrect noble requirements or remaining card counts');
            player.bonuses = {...original, white: 4, blue: 3, green: 3};
            tile.innerHTML = nobleMarkup(noble);
            if (!tile.querySelector('.eligible')?.title.includes('已满足来访条件') ||
                tile.textContent.includes('已满足来访条件'))
                throw Error('Expected a fully satisfied noble');
        } finally {
            player.bonuses = original;
        }
    }""")
    names = ["快速思考", "标准思考", "深度思考", "极限思考"]
    for select in ("#ai-level-0", "#ai-level-1", "#replay-ai-level"):
        assert [s.strip() for s in page.locator(f"{select} option").all_text_contents()] == names
    assert page.locator("#ai-toggle-button").inner_text() == "开始自动对局"

    page.locator("#new-game-button").click()
    submit = page.locator("#new-game-form button[type=submit]")
    page.locator("#name-0").fill("💎" * 21)
    submit.click()
    page.locator("#new-game-dialog .dialog-feedback").wait_for()
    page.locator("#name-0").fill("　" + "💎" * 20 + " ")
    page.locator("#name-1").fill(" 甲 乙　")
    submit.click()
    page.locator("#new-game-dialog").wait_for(state="hidden", timeout=5000)
    assert page.evaluate("state.players.map(p => p.name)") == ["💎" * 20, "甲 乙"]

    page.evaluate("""async () => {
        globalThis.postGame = (path, body) => Gemulator.request(path, {
            method: 'POST', body: JSON.stringify(body),
        });
        const s = await Gemulator.getState();
        acceptState(await postGame('/api/new-game', {revision:s.revision, seed:42,
            controllers:['human','ai'], ai_levels:['standard','standard']}), {handoff:false});
    }""")
    _check_table_layout(page)
    start = page.locator('#activity button[data-replay-step="0"]')
    assert start.inner_text() == "S" and start.is_disabled()
    page.get_by_role("button", name="发展卡 0 张").first.click()
    collection = page.locator("#collection-dialog")
    assert collection.locator("#collection-title").inner_text() == "玩家一的发展卡 · 0 张"
    collection.get_by_role("button", name="关闭").click()
    assert not collection.is_visible()
    stock = page.evaluate("state.bank")
    blue = page.locator('.bank-token[data-color="blue"]')
    undo = page.get_by_role("button", name="撤回动作")
    assert undo.is_visible() and undo.is_disabled()
    blue.click()
    page.locator("#ai-level-1").select_option("strong")
    page.wait_for_function("state.ai_levels[1] === 'strong' && !aiControlInFlight")
    _check_bank(page, stock, {"blue": 1})
    assert undo.is_enabled()
    undo.click()
    _check_bank(page, stock, {})
    assert undo.is_visible() and undo.is_disabled()
    assert page.evaluate("state.history_length") == 0
    blue.click()
    _check_bank(page, stock, {"blue": 1})
    blue.click()
    _check_bank(page, stock, {"blue": 2})
    assert page.evaluate("selectedTokens") == {"blue": 2}
    page.locator('.bank-token[data-color="white"]').click()
    _check_bank(page, stock, {"blue": 1, "white": 1})
    page.locator('.bank-token[data-color="green"]').click()
    page.locator("#take-confirm").click()
    page.wait_for_function("state.history_length === 1 && !busy")
    assert page.evaluate("state.bank.blue") == stock["blue"] - 1
    assert not undo.count()
    assert not page.evaluate("state.ai_running || state.ai_thinking")
    assert page.locator("#market .deck:disabled").count() == 3
    page.locator("#market .gem-card").first.click()
    ai_dialog = page.locator("#card-dialog")
    assert ai_dialog.get_by_role("button", name="预留卡牌").is_disabled()
    assert ai_dialog.get_by_role("button", name="选择支付宝石").is_disabled()
    ai_dialog.get_by_role("button", name="关闭").click()
    page.locator("#ai-level-1").select_option("fast")
    page.wait_for_function("state.ai_levels[1] === 'fast' && savedAILevel(1) === 'fast'")
    page.wait_for_selector("#ai-step-button:enabled")
    assert page.locator("#board-ai-step").evaluate("""button => {
        button.click();
        document.querySelector('#market .gem-card').click();
        return aiInFlight && !document.querySelector('#undo-action') &&
            document.querySelector('#card-reserve').disabled && document.querySelector('#card-buy').disabled;
    }""")
    page.wait_for_function("!aiInFlight && state.history_length === 2")
    assert not ai_dialog.is_visible()
    assert undo.is_visible() and undo.is_disabled()
    stats = page.evaluate("state.last_ai[1].stats")
    assert (stats["method"], stats["backend"], stats["simulations"]) == ("mcts", "browser", 400)
    assert stats["nodes"] == 400
    page.locator("#ai-analysis summary").click()
    live = page.locator("#ai-analysis").inner_text()
    assert "备选" not in live and "依据" not in live
    assert "访问" not in live and "估计胜率" not in live
    assert f"推演 {stats['nodes']} 个局面 · 耗时" in live
    effects = page.evaluate("state.last_ai[1].effects")
    assert 1 <= len(effects) <= 3
    assert page.locator("#ai-last-effects li").all_text_contents() == [text.replace(" · ", "") for text in effects]
    parts = ["预留 c17，获得黄金 ×1", "归还 蓝宝石 x1"]
    decision_text = page.evaluate(
        """parts => {
        const decision = state.last_ai[1];
        state.last_ai[1] = { ...decision, parts };
        renderAIControls();
        const text = document.querySelector("#ai-last-decision").textContent;
        state.last_ai[1] = decision;
        renderAIControls();
        return text;
    }""",
        parts,
    )
    ai_name = page.evaluate("state.players[1].name")
    assert decision_text.splitlines() == [f"{ai_name}：{action}" for action in parts]
    page.locator("#ai-analysis summary").click()

    page.locator("#replay-button").click()
    page.locator("#replay-ai-level").select_option("standard")
    page.wait_for_function("replay?.analysisStatus === 'ready'")
    result = page.locator("#replay-take-value")
    assert result.is_hidden()
    assert page.evaluate("""() => {
        const top = selector => document.querySelector(selector).getBoundingClientRect().top;
        return Math.abs(top('.replay-take-panel .selection-summary span') - top('.simulation-note')) < 1;
    }""")

    def selection_position():
        return page.evaluate("""() => {
            const rect = selector => document.querySelector(selector).getBoundingClientRect();
            const panel = rect('.action-panel');
            return ['.replay-take-panel .selection-summary span', '#replay-take-clear'].map(selector => {
                const box = rect(selector);
                return [box.left - panel.left, box.top - panel.top];
            });
        }""")

    initial_position = selection_position()
    blue = page.locator('.bank-token[data-replay-color="blue"]')
    blue.click()
    assert result.is_hidden()
    assert selection_position() == initial_position
    blue.click()
    assert result.locator("#replay-take-score").is_visible()
    assert selection_position() == initial_position
    _check_bank(page, stock, {"blue": 2})
    page.locator("#replay-take-clear").click()
    assert result.is_hidden()
    assert selection_position() == initial_position
    _check_bank(page, stock, {})
    actual = page.evaluate("replay.analysis")
    assert actual["stats"]["simulations"] == 800
    assert actual["actual_operation"]["status"] == "scored"
    assert actual["actual_operation"]["visits"] >= actual["stats"]["played_visit_floor"] == 100
    assert actual["win_rate"]["method"] == "mcts"
    player_row = page.locator("#replay-actual")
    best_row = page.locator("#replay-score-best")
    assert player_row.inner_text().startswith(page.evaluate("state.players[0].name") + "：")
    assert best_row.inner_text().startswith("AI 建议：")
    assert best_row.locator("xpath=preceding-sibling::*[1]").get_attribute("id") == "replay-actual"
    alternatives = page.locator("#replay-moves .replay-alternative:visible")
    minimum = round(actual["recommendation"]["score"] - 2.0, 2)
    eligible = [item for item in actual["actions"][1:] if item["visits"] and item["score"] >= minimum]
    assert alternatives.count() == len(actual["alternatives"]) == min(2, len(eligible))
    for index, item in enumerate(actual["alternatives"]):
        assert item["action"] == eligible[index]["action"]
        assert alternatives.nth(index).inner_text().startswith(f"AI 备选方案 {index + 1}：{item['explanation']}")
    for row in (player_row, best_row, *alternatives.all()):
        assert row.locator(".replay-move-score").inner_text().startswith("评分 ")
        assert row.locator(".replay-move-win-rate").inner_text().startswith("胜率 ")
        assert row.locator(".replay-move-visits").inner_text().startswith("访问 ")
        assert row.evaluate("""element => {
            const body = getComputedStyle(element);
            return Array.from(element.querySelectorAll('.replay-move-metric')).every(metric => {
                const style = getComputedStyle(metric);
                const weightMatches = metric.classList.contains('replay-move-visits')
                    ? style.fontWeight === body.fontWeight
                    : Number(style.fontWeight) > Number(body.fontWeight);
                return style.fontFamily === body.fontFamily && style.fontSize === body.fontSize && weightMatches;
            });
        }""")
    assert len(actual["decks"]) == 3 and len(actual["cards"]) == 12 and actual["take_options"]
    assert abs(sum(actual["win_rate"]["probabilities"]) - 1.0) < 1e-12
    assert "当前胜率" in page.locator("#win-rate-result").inner_text()
    page.locator("#replay-exit").click()

    with page.expect_download() as downloaded:
        page.locator("#record-export-button").click()
    record = json.loads(downloaded.value.path().read_text(encoding="utf-8"))
    assert record["schema"] == "gemulator-record-3"
    invalid = dict(record, initial=dict(record["initial"], turn=3), strict=False)
    before = page.evaluate("liveState.id")
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("#record-file").set_input_files(
        {"name": "invalid.json", "mimeType": "application/json", "buffer": json.dumps(invalid).encode()}
    )
    page.wait_for_function("!recordInFlight && document.querySelector('#toast').textContent.startsWith('游玩记录无效')")
    assert page.evaluate("!replay && liveState.id") == before
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("#record-file").set_input_files(downloaded.value.path())
    page.wait_for_function("replay?.step === 0 && liveState.history_length === 2")
    page.reload()
    page.wait_for_function("typeof state !== 'undefined' && state?.history_length === 2")

    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("#record-file").set_input_files(
        {
            "name": "legacy.json",
            "mimeType": "application/json",
            "buffer": json.dumps(dict(record, schema=3)).encode(),
        }
    )
    page.wait_for_function("replay?.step === 0 && liveState.history_length === 2")
    page.evaluate("""() => {
        const key = Object.keys(sessionStorage).find(key => key.startsWith("gemulator:"));
        const session = JSON.parse(sessionStorage.getItem(key));
        sessionStorage.setItem(key, JSON.stringify({...session, schema: 3}));
    }""")
    page.reload()
    page.wait_for_function("typeof state !== 'undefined' && state?.history_length === 2")
    assert page.evaluate("async () => (await Gemulator.exportSession()).schema") == "gemulator-record-3"

    checkmate_board = two_turn_game()
    checkmate_board.pop("log")
    page.evaluate(
        """async (initial) => {
        const s = await Gemulator.getState();
        const actions = [{action:'take',tokens:{white:1,blue:1,green:1}}, {action:'take',tokens:{black:2}}];
        const record = {schema:'gemulator-record-3', initial, actions, controllers:['human','ai'], ai_levels:['strong','strong']};
        const prepared = await Gemulator.request('/test/position', {method:'POST', body:JSON.stringify({revision:s.revision, record})});
        acceptState(prepared, {handoff:false});
    }""",
        checkmate_board,
    )
    blind_face = page.locator('.player-reserved-cards .gem-card[data-card="c23"]')
    blind_back = page.locator(".player-reserved-cards .reservation-back")
    assert blind_back.is_visible() and not blind_face.count()
    assert not blind_back.locator(".card-cost, .ai-card-rating").count()
    page.locator("#replay-button").click()
    page.wait_for_function("replay?.analysisStatus === 'ready'")
    assert blind_face.locator(".card-cost").is_visible() and not blind_back.count()
    analysis = page.evaluate("replay.analysis")
    proof = analysis["checkmate"]["attack"]
    assert (proof["status"], proof["depth"], proof["jobs"]) == ("checkmate", 2, 5), proof
    assert analysis["win_rate"] == {"method": "forced", "probabilities": [0, 1, 0]}
    win_rate = page.locator("#win-rate-result").inner_text()
    assert "当前胜率（已证明必胜）" in win_rate and "玩家二 100.0%" in win_rate
    scored = [item for item in analysis["actions"] if item.get("forced_win")]
    assert len(scored) == len(proof["proven_actions"])
    assert all(item["score"] == 100 for item in scored)
    assert alternatives.count() == min(2, len(scored) - 1)
    assert all(item.get("forced_win") for item in analysis["alternatives"])
    evidence = page.locator("#replay-checkmate-evidence")
    assert evidence.is_visible() and evidence.get_attribute("open") is None
    assert page.locator("#replay-checkmate-summary").is_hidden()
    assert evidence.locator("summary").inner_text() == "玩家二 · 两手必胜实例路线"
    assert "+100.0" in page.locator("#replay-score-best").inner_text()
    evidence.locator("summary").click()
    assert evidence.locator("li").first.is_visible()
    if len(scored) > 1:
        assert evidence.locator("#replay-checkmate-first-actions li").count() == len(scored)
    assert page.evaluate("""getComputedStyle(document.querySelector('#replay-checkmate-line li')).fontSize ===
                            getComputedStyle(document.querySelector('#replay-score-best')).fontSize""")
    page.evaluate("""() => {
        const line = [1, 0].map(player_id => ({
            action: {action: "reserve", player_id, level: 3},
            parts: ["盲抽预留", "归还 祖母绿 x1"],
        }));
        renderCheckmateAnalysis({attack: {...replay.analysis.checkmate.attack, line}});
    }""")
    for name, text in zip(
        ("玩家二", "玩家一"), evidence.locator("#replay-checkmate-line li").all_text_contents(), strict=True
    ):
        assert text == f"{name} 盲抽预留\n{name} 归还 祖母绿 x1"
    page.evaluate("""() => {
        const attack = {...replay.analysis.checkmate.attack, status:'unknown', complete:false, reason:'time', line:[]};
        renderCheckmateAnalysis({attack});
    }""")
    assert page.locator("#replay-checkmate-summary").inner_text() == "存在必胜路线（因达到限时而未搜索完全）"
    assert evidence.is_visible()
    assert evidence.locator("#replay-checkmate-first-actions li").count() == len(scored)
    page.locator("#replay-ai-level").select_option("strong")
    page.wait_for_function("replay?.analysisStatus === 'ready' && replay.analysis.level === 'strong'")
    assert page.evaluate("replay.analysis.stats.simulations") == 1600
    assert evidence.get_attribute("open") is None
    public_report = page.evaluate("""async () => {
        const query = new URLSearchParams({step: 0, viewer: 0, game_id: state.id,
            session_id: state.session_id, level: 'standard'});
        return Gemulator.request('/api/replay-analysis?' + query);
    }""")
    assert list(public_report["checkmate"]) == ["attack"]
    assert public_report["checkmate"]["attack"]["reason"] == "actor_view_required"
    assert public_report["win_rate"]["method"] == "mcts"
    assert all(item["action"].get("card_id") != "c23" and not item.get("forced_win") for item in public_report["actions"])
    page.locator("#replay-next").click()
    page.wait_for_function("replay?.step === 1 && replay.analysisStatus === 'ready'")
    assert page.evaluate("replay.analysis.win_rate") == analysis["win_rate"]
    win_rate = page.locator("#win-rate-result").inner_text()
    assert "当前胜率（已证明必败）" in win_rate and "玩家一 0.0%" in win_rate
    assert alternatives.count() == 0
    for row in (player_row, best_row):
        assert row.is_visible() and "评分 -100.0" in row.inner_text()
        assert row.locator(".replay-move-win-rate").inner_text() == "胜率 0.0%"
    assert "AI 建议" in best_row.inner_text()
    assert page.locator("#replay-move-note").inner_text() in (
        "本次行动与 AI 建议一致",
        "本次行动与 AI 建议评分相同",
    )
    assert not evidence.is_visible()
    page.locator("#replay-exit").click()
    assert blind_back.is_visible() and not blind_face.count()

    full = new_game(seed=15)
    for color in COLORS:
        full["players"][0]["tokens"][color] = 2
        full["bank"][color] = 2
    full["players"][1]["reserved"].append(full["decks"]["2"].pop())
    full.pop("log")
    import_full = """async ({initial, actions = []}) => {
        const s = await Gemulator.getState();
        const record = {schema:'gemulator-record-3', initial, actions, controllers:['human','ai'], ai_levels:['standard','standard']};
        const next = await Gemulator.request('/test/position', {method:'POST', body:JSON.stringify({revision:s.revision, record})});
        acceptState(next, {handoff:false});
    }"""
    page.evaluate(import_full, {"initial": full})
    taken = {"white": 1, "green": 1, "red": 1}
    stock, players = page.evaluate("[state.bank, state.players.map(player => player.tokens)]")
    return_gold = page.locator('#action-body [data-return-color="gold"]')
    return_blue = page.locator('#action-body [data-return-color="blue"]')
    held_gold = page.locator('#players [data-return-color="gold"]')
    held_blue = page.locator('#players [data-return-color="blue"]')
    return_confirm = page.locator("#return-confirm")
    for cancel in (True, False):
        for color in taken:
            page.locator(f'.bank-token[data-color="{color}"]').click()
        page.locator("#take-confirm").click()
        assert not page.locator("dialog[open]").count()
        assert undo.is_enabled() and return_confirm.is_disabled()
        assert page.evaluate("state.phase === 'action' && state.history_length === 0")
        _check_return(page, stock, players, {}, taken)
        held_blue.click()
        return_blue.click()
        page.evaluate("setAILevel(1, 'fast')")
        _check_return(page, stock, players, {"blue": 2}, taken)
        if cancel:
            undo.click()
            assert undo.is_visible() and undo.is_disabled()
            _check_bank(page, stock, {})
            assert page.evaluate("state.history_length === 0 && state.players[0].tokens") == players[0]
            continue
        held_blue.click()
        _check_return(page, stock, players, {}, taken)
        held_blue.click()
        held_blue.click()
        page.locator('#players [data-return-color="white"]').click()
        returned = {"blue": 2, "white": 1}
        _check_return(page, stock, players, returned, taken)
        assert not page.locator("#players .selected-number").count()
        return_confirm.click()
        page.wait_for_function("!busy && state.current_player === 1 && state.history_length === 1")
        assert page.evaluate("state.log[1].action") == {
            "action": "take",
            "player_id": 0,
            "tokens": taken,
            "return_tokens": returned,
        }
        assert page.evaluate("state.bank") == {
            color: count - taken.get(color, 0) + returned.get(color, 0) for color, count in stock.items()
        }
    page.evaluate(import_full, {"initial": full})

    deck_button = page.locator('#market .deck[data-level="3"]')
    card_dialog = page.locator("#card-dialog")
    deck_button.click()
    assert card_dialog.locator(".eyebrow").inner_text() == "A LEAP OF FAITH"
    assert card_dialog.locator(".detail-card-preview .deck-level").inner_text() == "LEVEL III"
    page.locator('[data-blind-confirm="3"]').click()
    blind_card = page.locator(f'.player-reserved-cards .gem-card[data-card="{full["decks"]["3"][-1]}"]')
    page.wait_for_function("state.phase === 'return_tokens' && state.current_player === 0 && state.turn === 1")
    assert not page.locator("dialog[open]").count()
    assert blind_card.is_visible()
    assert undo.is_visible() and undo.is_disabled()
    return_stock, players = page.evaluate("[state.bank, state.players.map(player => player.tokens)]")
    _check_return(page, return_stock, players, {})
    assert return_confirm.is_disabled()
    assert not page.locator(".player-panel:not(.active) [data-return-color]").count()
    return_blue.click()
    page.evaluate("setAILevel(1, 'fast')")
    _check_return(page, return_stock, players, {"blue": 1})
    assert held_blue.get_attribute("aria-pressed") == "true"
    held_blue.click()
    _check_return(page, return_stock, players, {})
    held_blue.click()
    _check_return(page, return_stock, players, {"blue": 1})
    held_gold.press("Space")
    _check_return(page, return_stock, players, {"gold": 1})
    assert undo.is_disabled()
    assert held_gold.evaluate("el => el === document.activeElement")
    assert not page.locator("#players .selected-number").count()
    return_gold.click()
    _check_return(page, return_stock, players, {})
    assert return_confirm.is_disabled()
    held_blue.click()
    return_confirm.click()
    page.wait_for_function("state.current_player === 1 && state.history_length === 1")
    assert not page.locator("dialog[open]").count()
    assert blind_card.is_visible()
    assert not page.locator("#players [data-return-color]").count()
    assert page.evaluate("state.bank.blue") == return_stock["blue"] + 1
    assert page.evaluate("state.players[0].tokens.blue") == players[0]["blue"] - 1
    (entry,) = page.evaluate("state.log.slice(1)")
    assert entry["action"] == {"action": "reserve", "player_id": 0, "level": 3, "return_tokens": {"blue": 1}}
    assert entry["message"] == "从 3 级牌堆盲抽并预留一张卡牌，获得黄金 ×1，归还 蓝宝石 x1"
    log_entry = page.locator("#activity li").filter(has=page.locator('[data-replay-step="1"]'))
    assert log_entry.locator(".activity-number").all_inner_texts() == ["01", "01"]
    name = page.evaluate("state.players[0].name")
    assert log_entry.locator(".activity-line > span").first.inner_text() == f"{name} · 归还 蓝宝石 x1"
    assert "获得黄金 ×1" in log_entry.locator(".activity-line").nth(1).inner_text()
    page.locator("#replay-button").click()
    page.wait_for_function("replay?.step === 0 && replay.analysisStatus === 'ready'")
    analysis = page.evaluate("replay.analysis")
    assert analysis["actual_operation"]["action"] == entry["action"]
    assert analysis["actual_operation"]["followups"] == []
    assert analysis["actual_operation"]["after_draw"]
    assert analysis["stats"]["return_simulations"] == analysis["stats"]["simulations"]
    assert "独立退币模拟" in page.locator("#replay-score-status").inner_text()
    assert "获得黄金 ×1" in player_row.inner_text()
    assert "归还" not in player_row.inner_text()
    assert "归还" not in best_row.inner_text()
    deck = analysis["decks"]["3"]
    (opening,) = [item for item in analysis["actions"] if item["action"].get("level") == 3]
    assert "return_tokens" not in opening["action"]
    assert (deck["q"], deck["visits"]) == (opening["q"], opening["visits"])
    returned = analysis["return_decision"]
    assert returned["revealed_card"] == full["decks"]["3"][-1]
    assert returned["actual"]["action"]["tokens"] == {"blue": 1}
    assert not page.get_by_role("button", name="查看退币阶段").count()
    assert not blind_card.count()
    assert "建议归还" not in (deck_button.locator(".ai-card-rating").get_attribute("title") or "")
    note = page.locator("#replay-move-note").inner_text()
    assert note.startswith("本次行动") and " · " not in note
    deck_button.click()
    assert card_dialog.locator(".eyebrow").inner_text() == "A LEAP OF FAITH"
    assert card_dialog.locator(".detail-card-preview .deck-level").inner_text() == "LEVEL III"
    assert card_dialog.locator(".detail-card-preview .gem-card").count() == 0
    assert card_dialog.locator(".detail-card-preview .ai-card-rating > span").inner_text() == "盲抽"
    assert card_dialog.locator("[data-blind-confirm]").count() == 0
    assert "盲抽评分" in card_dialog.locator("#card-ai-details").inner_text()
    assert page.evaluate(
        'document.querySelector("#card-ai-details .card-ai-option").textContent === '
        '"盲抽评分：" + formatActionScore(replay.analysis.decks[3])'
    )
    card_dialog.get_by_role("button", name="关闭").click()
    page.evaluate("globalThis.openingAnalysis = replay.analysis")
    page.locator("#replay-next").click()
    page.wait_for_function("replay.stage === 'return' && replay.step === 1 && !replay.loading")
    assert page.evaluate("replay.analysis === globalThis.openingAnalysis")
    assert page.locator("#replay-position").inner_text() == "操作 1 / 1"
    opening_summary = f"{name} · 从 3 级牌堆盲抽并预留一张卡牌，获得黄金 ×1"
    return_summary = f"{name} · 归还 蓝宝石 x1"
    assert page.locator("#replay-operation").inner_text() == opening_summary
    assert log_entry.locator('[aria-current="step"]').get_attribute("data-replay-part") == "opening"
    assert player_row.inner_text().startswith(f"{name}：归还 蓝宝石 x1")
    assert "预留" not in player_row.inner_text()
    assert returned["recommendation"]["explanation"] in page.locator(".replay-ai-panel #replay-score-best").inner_text()
    assert alternatives.count() == len(returned["alternatives"])
    for index, item in enumerate(returned["alternatives"]):
        assert item["score"] >= round(returned["recommendation"]["score"] - 2.0, 2)
        assert item["action"]["action"] == "return_tokens"
        assert item["explanation"] in alternatives.nth(index).inner_text()
        assert "预留" not in alternatives.nth(index).inner_text()
    assert page.locator("#action-body .bank-token").count() == 6
    assert not page.locator("#action-body .replay-move").count()
    assert "当前胜率" in page.locator("#win-rate-result").inner_text()
    assert blind_card.is_visible()
    assert page.evaluate("state.current_player === 0 && state.phase === 'return_tokens' && state.players[0].tokens.blue === 2")
    masked = page.evaluate("Gemulator.request('/api/replay?step=1&stage=return&viewer=1')")
    assert masked["state"]["players"][0]["reserved"][-1] == {"hidden": True, "level": 3}
    page.locator("#replay-next").click()
    page.wait_for_function("!replay.stage && replay.step === 1 && !replay.loading")
    assert page.evaluate("state.current_player === 1 && state.players[0].tokens.blue === 1")
    assert page.locator("#replay-operation").inner_text() == return_summary
    assert log_entry.locator('[aria-current="step"]').get_attribute("data-replay-part") == "return"
    page.locator("#replay-prev").click()
    page.wait_for_function("replay.stage === 'return' && replay.step === 1 && !replay.loading")
    assert page.locator("#replay-operation").inner_text() == opening_summary
    page.locator("#replay-prev").click()
    page.wait_for_function("!replay.stage && replay.step === 0 && !replay.loading")
    page.locator("#replay-exit").click()

    # Only finished games allow log jumps. Both links use 01, but the next decision differs.
    finished = new_game(seed=15)
    finished.pop("log")
    give_tokens(finished, 0, dict.fromkeys(COLORS, 2))
    give_tokens(finished, 1, {"red": 2, "gold": 2})
    for cid in ("c73", "c80", "c85"):
        grant(finished, 1, cid)
    finished["decks"]["1"].remove("c07")
    finished["players"][1]["reserved"].append("c07")
    actions = [
        {"action": "reserve", "level": 3},
        {"action": "return_tokens", "tokens": {"blue": 1}},
        {"action": "buy", "card_id": "c07"},
    ]
    page.evaluate(import_full, {"initial": finished, "actions": actions})
    opening_link = log_entry.locator('[data-replay-part="opening"]')
    return_link = log_entry.locator('[data-replay-part="return"]')
    opening_link.click()
    page.wait_for_function("replay?.stage === 'return' && replay.step === 1 && replay.analysisStatus === 'ready'")
    assert opening_link.get_attribute("aria-current") == "step"
    assert page.locator("#replay-operation").inner_text() == opening_summary
    assert page.evaluate("state.phase === 'return_tokens' && state.players[0].tokens.blue === 2")
    assert player_row.inner_text().startswith(f"{name}：归还 蓝宝石 x1")
    assert best_row.inner_text().startswith("AI 建议：归还 ")
    assert player_row.locator(".replay-move-score").is_visible()
    return_link.click()
    page.wait_for_function("!replay.stage && replay.step === 1 && !replay.loading && replay.analysisStatus === 'ready'")
    assert return_link.get_attribute("aria-current") == "step"
    assert page.locator("#replay-operation").inner_text() == return_summary
    assert page.evaluate("state.players[0].tokens.blue === 1 && state.current_player === 1 && replay.analysis.actor === 1")
    assert player_row.inner_text().startswith("玩家二：购买 c07")
    assert player_row.locator(".replay-move-score").is_visible()
    opening_link.click()
    page.wait_for_function("replay.stage === 'return' && !replay.loading")
    assert page.locator("#replay-operation").inner_text() == opening_summary
    page.locator("#replay-exit").click()

    report = page.evaluate(
        """async (initial) => {
        const post = (path, body) => Gemulator.request(path, {method:'POST', body:JSON.stringify(body)});
        let s = await Gemulator.getState();
        const record = {schema:'gemulator-record-3', initial, actions:[], controllers:['ai','ai'], ai_levels:['extreme','standard']};
        s = await post('/test/position', {revision:s.revision, record});
        s = await post('/api/ai-step', {revision:s.revision});
        const hardest = s.last_ai[0].stats;
        let selfPlay = await post('/api/new-game', {revision:s.revision, seed:42,
            controllers:['ai','ai'], ai_levels:['fast','fast']});
        let turns = 0;
        while (selfPlay.phase !== 'finished' && turns++ < 180) {
            selfPlay = await post('/api/ai-step', {revision:selfPlay.revision});
        }
        acceptState(selfPlay, {handoff:false});
        return {hardest, phase:selfPlay.phase, turns, winners:selfPlay.winners,
            scores:selfPlay.players.map(player => player.score)};
    }""",
        full,
    )
    assert report["hardest"]["simulations"] == 3200 and report["hardest"]["root_candidates"] == 119
    assert report["phase"] == "finished" and report["winners"], report

    last_action = page.evaluate("liveState.history_length")
    result = page.evaluate("liveState.result_message")
    entries = page.locator("#activity li")
    final_row, action_row = entries.nth(0), entries.nth(1)
    finish = final_row.locator(".activity-number")
    assert finish.inner_text() == "F"
    assert result in final_row.inner_text()
    assert action_row.locator(".activity-number").first.inner_text() == f"{last_action:02d}"
    assert "对局结束" not in action_row.inner_text()
    assert start.inner_text() == "S" and start.is_enabled()
    assert page.locator(".result-summary").is_visible()

    finish.click()
    page.wait_for_function("replay && !replay.loading && replay.step === liveState.history_length + 1")
    assert page.locator("#replay-position").inner_text() == "最终局面"
    assert page.locator("#replay-operation").inner_text() == result
    assert page.locator("#replay-range").get_attribute("max") == str(last_action + 1)
    assert page.locator("#replay-next").is_disabled()
    assert page.locator(".result-summary").is_visible()
    terminal = page.locator("#win-rate-result").inner_text()
    assert terminal.startswith("终局结果")

    page.locator("#replay-prev").click()
    page.wait_for_function("!replay.loading && replay.step === liveState.history_length")
    assert f"操作 {last_action}" in page.locator("#replay-position").inner_text()
    assert "对局结束" not in page.locator("#replay-operation").inner_text()
    assert page.locator("#action-body .bank-token").count() == 6
    assert not page.locator(".result-summary, .player-panel .turn-tag").count()
    assert page.locator("#win-rate-result").is_visible()
    assert page.locator("#win-rate-result").inner_text() == terminal

    page.locator("#replay-play").click()
    page.wait_for_function("!replay.loading && !replay.playing && replay.step === liveState.history_length + 1")
    assert finish.get_attribute("aria-current") == "step"
    start.click()
    page.wait_for_function("!replay.loading && replay.step === 0")
    assert page.locator("#replay-position").inner_text() == f"初始局面 / {last_action}"
    assert start.get_attribute("aria-current") == "step"
    page.locator("#replay-last").click()
    page.wait_for_function("!replay.loading && replay.step === liveState.history_length + 1")
    assert finish.get_attribute("aria-current") == "step"
    page.locator("#replay-exit").click()
    _check_purchase(page)


def _check_session_recovery(page):
    key, record = page.evaluate("""async () => {
        const current = await Gemulator.getState();
        const start = await Gemulator.request('/api/new-game', {
            method:'POST', body:JSON.stringify({revision:current.revision, seed:42})
        });
        await Gemulator.request('/api/actions', {
            method:'POST', body:JSON.stringify({revision:start.revision, player_id:0, action:'reserve', level:2})
        });
        const key = Object.keys(sessionStorage).find(k => k.startsWith('gemulator:'));
        return [key, JSON.parse(sessionStorage.getItem(key))];
    }""")
    invalid = dict(record, initial=dict(record["initial"], turn=3))
    banner = page.locator("#connection-banner")

    def reload_with(raw):
        page.evaluate("([key, raw]) => sessionStorage.setItem(key, raw)", [key, raw])
        page.reload()
        page.wait_for_function("typeof state !== 'undefined' && state && !fetching")

    limit = 2**31 - 1
    for start, current in (
        (record["initial"]["revision"], limit),
        (limit, limit + 1),
        (limit + 1, limit + 2),
        (limit + 1, record["resume"]["revision"]),
    ):
        saved = dict(record, initial=dict(record["initial"], revision=start), resume=dict(record["resume"], revision=current))
        reload_with(json.dumps(saved))
        assert banner.is_hidden()
        if max(start, current) > limit:
            saved["initial"]["revision"] = 2
            saved["resume"]["revision"] = 2 + len(saved["actions"])
        assert page.evaluate("Gemulator.exportSession()") == saved
        assert page.evaluate("key => JSON.parse(sessionStorage.getItem(key))", key) == saved

    page.evaluate("""async () => {
        const s = await Gemulator.getState();
        await Gemulator.request('/api/ai-control', {method:'POST',
            body:JSON.stringify({revision:s.revision, ai_levels:['fast','standard']})});
    }""")
    page.reload()
    page.wait_for_function("typeof state !== 'undefined' && state && !fetching")
    assert page.evaluate("[state.revision, state.history_length, state.ai_levels]") == [4, 1, ["fast", "standard"]]

    for broken in (
        dict(record, resume=dict(record["resume"], revision=0)),
        dict(record, resume=dict(record["resume"], revision=limit + 1, ai_running=1)),
        dict(record, initial=dict(record["initial"], id=""), resume=None),
        dict(record, actions=[], ai_levels=["fast", "extreme"], resume={"session_id": "", "ai_running": True}),
    ):
        reload_with(json.dumps(broken))
        assert banner.is_hidden()
        assert page.evaluate("!replay && !state.ai_running")
        expected = {k: v for k, v in broken.items() if k != "resume"}
        expected["initial"] = {k: v for k, v in record["initial"].items() if k not in ("id", "revision")}
        assert page.evaluate("Gemulator.request('/api/record/export')") == expected
        repaired = page.evaluate("Gemulator.exportSession()")
        assert page.evaluate("state.history_length") == len(repaired["actions"])
        assert page.evaluate("key => JSON.parse(sessionStorage.getItem(key))", key) == repaired
        page.reload()
        page.wait_for_function("typeof state !== 'undefined' && state && !fetching")
        assert page.evaluate("Gemulator.exportSession()") == repaired

    for raw, path in (
        (json.dumps(dict(invalid, resume=dict(record["resume"], revision=limit + 1))), "new-game"),
        (
            json.dumps(dict(record, actions=[{"action": "buy", "card_id": "invalid"}], resume={"revision": limit + 1})),
            "new-game",
        ),
        ('{"schema":', "record/import"),
        (json.dumps(dict(record, schema="future")), "new-game"),
    ):
        reload_with(raw)
        assert page.evaluate("key => sessionStorage.getItem(key)", key) == raw
        assert banner.inner_text() == "上次对局未能自动恢复，点击此处以下载原存档。"
        assert banner.get_by_role("link").all_text_contents() == ["此处"]
        with page.expect_download() as download:
            banner.get_by_role("link", name="此处").click()
        assert download.value.suggested_filename == "gemulator-original.json"
        assert download.value.path().read_bytes() == raw.encode("utf-8")
        page.evaluate(
            """async invalid => {
            const post = async (path, body) => Gemulator.request('/api/' + path, {
                method:'POST', body:JSON.stringify({...body, revision:(await Gemulator.getState()).revision})
            });
            await post('ai-control', {ai_levels:['fast','fast']});
            await post('actions', {player_id:0, action:'take', tokens:{white:2}});
            try {
                await post('record/import', {record:invalid});
                throw Error('Invalid record accepted');
            } catch (e) {
                if (e.status !== 422) throw e;
            }
        }""",
            invalid,
        )
        assert page.evaluate("key => sessionStorage.getItem(key)", key) == raw
        game_id = page.evaluate(
            """async ([path, record]) => {
            const revision = (await Gemulator.getState()).revision;
            const body = path === 'new-game' ? {revision} : {revision, record};
            return (await Gemulator.request('/api/' + path, {method:'POST', body:JSON.stringify(body)})).id;
        }""",
            [path, record],
        )
        assert banner.is_hidden()
        page.reload()
        page.wait_for_function("typeof state !== 'undefined' && state !== null")
        assert page.evaluate("state.id") == game_id


class StaticSiteTests(unittest.TestCase):
    def test_packet_hides_multiple_blind_reservations_and_deck_order(self):
        game = mixed_reservation_position()
        deck = game["decks"]["1"]
        reserved = game["players"][1]["reserved"]
        reserved.append(deck.pop())
        before = _entity_request(game)
        reserved[1:], deck[:2] = deck[:2], reserved[1:]
        deck.reverse()
        self.assertEqual(_entity_request(game), before)
        game["current_player"] = 1
        own = _entity_request(game)
        reserved[1:], deck[:2] = deck[:2], reserved[1:]
        self.assertNotEqual(_entity_request(game), own)

    @unittest.skipUnless(find_spec("playwright"), "Playwright is not installed.")
    def test_generated_site_in_chromium(self):
        from playwright.sync_api import sync_playwright

        if not (ROOT / "static/web/vendor/manifest.json").is_file():
            self.skipTest("Prepare the browser runtime with scripts/vendor_runtime.py.")
        with ExitStack() as stack:
            playwright = stack.enter_context(sync_playwright())
            executable = browser_executable()
            if executable is None and not Path(playwright.chromium.executable_path).is_file():
                self.skipTest("Install Chromium with uv run playwright install chromium.")

            temp = stack.enter_context(TemporaryDirectory(prefix="gemulator-static-test-"))
            directory, _ = build(Path(temp) / "site")
            package = directory / "python" / "gemulator"
            self.assertFalse((package / "ai" / "training").exists())
            search_source = (package / "ai" / "mcts" / "search.py").read_text(encoding="utf-8")
            for offline_name in (
                "selfplay",
                "forced_playouts",
                "full_probability",
                "full_ratio",
                "policy_target",
                "max_turns",
                "chance_alpha",
                "_Chance",
                "_chance_rng",
                "_chance_choices",
                "_sample_outcome",
                "prior_temperature",
                "dirichlet_alpha",
                "dirichlet_epsilon",
                "_root_noise_rng",
                "_root_priors",
                "opening_seed",
                "apply_root_prior",
                "temperature",
                "gammavariate",
            ):
                self.assertNotIn(offline_name, search_source)
            # Serve from a nested URL to catch absolute asset references.
            server = stack.enter_context(StaticServer(("127.0.0.1", 0), partial(Handler, directory=str(directory.parent))))
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            stack.callback(thread.join, 5)
            stack.callback(server.shutdown)
            browser = playwright.chromium.launch(executable_path=executable)
            stack.callback(browser.close)
            context = browser.new_context(viewport={"width": 1440, "height": 1050})
            context.add_init_script("Object.defineProperty(navigator, 'hardwareConcurrency', {value: 7})")
            external = []

            def route(request):
                url = urlsplit(request.request.url)
                if url.hostname == "127.0.0.1" and url.path.endswith("/worker.py"):
                    # Only the browser test harness can inject a constructed midgame.
                    # Keep the normal import and autosave routes on the production code path.
                    worker = (directory / "worker.py").read_text(encoding="utf-8")
                    request.fulfill(
                        content_type="text/plain",
                        body=worker
                        + """
class FixtureApplication(Application):
    def request(self, path, method="GET", query=None, body=None):
        if path == "/test/position":
            return self.restore_session(body["record"], revision=body["revision"], strict=False)
        return super().request(path, method, query, body)

Application = FixtureApplication
""",
                    )
                    return
                if url.hostname == "127.0.0.1" and not url.path.startswith("/api/"):
                    request.continue_()
                else:
                    external.append(request.request.url)
                    request.abort()

            context.route("http**/*", route)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("console", lambda message: print(message.text[:350], flush=True) if message.type == "error" else None)
            _check_game(page, f"http://127.0.0.1:{server.server_port}/{directory.name}/")
            _check_session_recovery(page)
            self.assertEqual(external, [])
            self.assertEqual(errors, [])
