// 已定稿的三张动物贴纸与原有教练状态共用挂载。
const COACH_CSS = `
.coach-slot { display: inline-flex; align-items: center; vertical-align: middle; flex: 0 0 auto; }
.coach-slot .coach-root { display: grid; width: var(--coach-size, 48px); aspect-ratio: 1; pointer-events: none; }
.coach-art, .coach-mark { grid-area: 1 / 1; }
.coach-art { display: block; width: 100%; height: auto; }
.coach-mark { align-self: start; justify-self: end; width: 26%; min-width: 12px; opacity: 0; color: var(--chalk-dim, #534e47); background: var(--bg-card, #fff); border-radius: 50%; }
.coach-slot.coach-hero .coach-root { width: 120px; }
.coach-signature { margin-inline: 6px 0; max-width: 4.5em; font: 600 12px/1.45 var(--font-body, sans-serif); color: var(--chalk-dim, #534e47); }
.coach-title-row, .coach-feedback-row, .qa-answer-row { display: flex; align-items: center; gap: 10px; }
.coach-title-row h3 { margin: 0; }
.coach-feedback-row { margin: 8px 0 0; }
.coach-feedback-row .status-panel, .coach-feedback-row .error-panel { margin: 0; flex: 1 1 auto; min-width: 0; }
.coach-feedback-row [data-coach]:empty, .coach-feedback-row:has(.status-panel[hidden]):has(.error-panel[hidden]):has(.coach-root[data-state="idle"]) { display: none; }
.qa-answer-row { align-items: flex-start; }
.qa-answer-row .chat-ai-bubble { flex: 1 1 auto; min-width: 0; }
.chat-turn.has-coach > .live-stage, .chat-turn.has-coach > .stage-detail, .chat-turn.has-coach > .qa-answer-meta, .chat-turn.has-coach > .chat-sources { margin-left: 54px; }
.diet-stats-head { align-items: center; }
.diet-stats-head > .btn-secondary, .coach-corner { margin-left: auto; }
.coach-root:not([data-state="idle"]) .coach-mark { opacity: 1; }
@media (prefers-reduced-motion: no-preference) {
  .coach-hero .coach-root[data-state="celebrate"], .coach-root[data-state="wave"] { animation: coach-salute .45s ease-out; transform-origin: 50% 95%; }
  @keyframes coach-salute { 40% { transform: rotate(-2deg) translateY(-1px); } }
}
@media (max-width: 768px) {
  .coach-slot .coach-root { width: var(--coach-small, var(--coach-size, 36px)); }
  .coach-slot.coach-hero .coach-root { width: 80px; }
}
`;
(function () { const st = document.createElement('style'); st.textContent = COACH_CSS; document.head.appendChild(st); })();

const COACHES = {
  tie: { name: '小熊阿铁', role: '训练教练' },
  man: { name: '橘猫小满', role: '营养教练' },
  zhi: { name: '金毛小知', role: '问答教练' },
};
const COACH_STATES = {idle:'待机', thinking:'思考中', talking:'讲解中', happy:'开心', concerned:'关注', celebrate:'庆祝', wave:'打招呼'};
// 状态符号是辅助反馈，训练风险仍由页面文字说明。
const COACH_MARKS = {thinking:'M6 12h1m4 0h1m4 0h1', talking:'M7 14v-4m5 7V7m5 7v-4', happy:'M7 11q5 7 10 0', concerned:'M12 6v7m0 4v.5', celebrate:'M6 12l4 4 8-9', wave:'M6 15q6-2 8-9m-3 13q6-2 8-9'};
function coachSvgNode(tag, attrs) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const key in attrs) el.setAttribute(key, attrs[key]);
  return el;
}
var coachHandles = [];
const coachAtSlot = new WeakMap();
function mountCoach(slot, coachId, size) {
  if (!slot || !Object.hasOwn(COACHES, coachId)) return null;
  const old = coachAtSlot.get(slot);
  if (old && slot.contains(old.root)) return null;
  if (old) unmountCoach(old);
  const hero = slot.closest('#coach-trio, .coach-trio');
  if (hero && coachId !== 'tie') return null;
  const cfg = COACHES[coachId], root = document.createElement('span');
  root.className = 'coach-root'; root.setAttribute('role', 'img');
  const art = document.createElement('img'); art.className = 'coach-art';
  art.setAttribute('alt', ''); art.setAttribute('width', '240'); art.setAttribute('height', '240');
  art.setAttribute('loading', 'lazy'); art.setAttribute('decoding', 'async');
  art.addEventListener('error', () => { art.style.visibility = 'hidden'; });
  art.setAttribute('src', '/static/coaches/' + coachId + '.webp');
  const badge = coachSvgNode('svg', {class:'coach-mark', viewBox:'0 0 24 24', 'aria-hidden':'true', focusable:'false'});
  const mark = coachSvgNode('path', {fill:'none', stroke:'currentColor', 'stroke-width':2.4, 'stroke-linecap':'round', 'stroke-linejoin':'round', d:''});
  badge.appendChild(mark); root.append(art, badge);
  slot.classList.add('coach-slot');
  if (hero) slot.classList.add('coach-hero');
  slot.style.setProperty('--coach-size', (Number(slot.dataset.coachSize) || size || 48) + 'px');
  slot.style.setProperty('--coach-small', (Number(slot.dataset.coachM) || size || 36) + 'px');
  slot.appendChild(root);
  let signature = null;
  if (!hero && (slot.closest('.coach-title-row') || slot.dataset.coachSignature === 'true')) {
    signature = document.createElement('span'); signature.className = 'coach-signature';
    signature.textContent = cfg.name + ' · ' + cfg.role;
    signature.setAttribute('aria-hidden', 'true'); slot.appendChild(signature);
  }
  const h = {slot, root, mark, signature, coachId, cfg, state:'idle', prev:'idle', hold:0};
  coachAtSlot.set(slot, h); coachHandles.push(h); setCoachState(h, 'idle');
  return h;
}
function unmountCoach(h) {
  clearTimeout(h.hold); coachAtSlot.delete(h.slot);
  h.root.remove(); if (h.signature) h.signature.remove();
  coachHandles.splice(coachHandles.indexOf(h), 1);
}
function setCoachState(h, state, opts) {
  if (!h || coachAtSlot.get(h.slot) !== h || !Object.hasOwn(COACH_STATES, state)) return;
  clearTimeout(h.hold); h.hold = 0;
  if (state === 'wave' && h.state !== 'wave') h.prev = h.state;
  h.state = state; h.root.setAttribute('data-state', state);
  h.root.setAttribute('aria-label', h.cfg.name + '（' + h.cfg.role + '）：' + COACH_STATES[state]);
  h.mark.setAttribute('d', COACH_MARKS[state] || '');
  const hold = opts?.holdMs || (state === 'concerned' && h.slot.closest('.coach-feedback-row') ? 6000 : 0);
  if (hold > 0) h.hold = setTimeout(() => setCoachState(h, state === 'wave' ? h.prev : 'idle'), hold);
}
function coachTalk(h) { if (h && h.state !== 'talking') setCoachState(h, 'talking'); }
function coachReact(coachId, state, lineKey, opts) {
  for (const h of coachHandles) if (h.coachId === coachId) setCoachState(h, state, opts);
}
function injectCoaches() {
  const hero = document.getElementById('coach-trio') || document.body.querySelector('.coach-trio');
  if (hero) {
    const target = hero.querySelector('[data-coach="tie"]') || hero;
    mountCoach(target, 'tie', 120);
    // Older shells reserved three inline placeholders. Do not leave empty hit areas.
    for (const slot of hero.querySelectorAll('[data-coach]')) if (slot !== target) slot.hidden = true;
  }
  for (const slot of document.querySelectorAll('[data-coach]')) {
    if (!hero || !hero.contains(slot)) mountCoach(slot, slot.dataset.coach, Number(slot.dataset.coachSize));
  }
}
// QA and workout construct their slots off-DOM, then attach synchronously. Only
// sweep after removals, at the microtask boundary: reparenting must survive.
new MutationObserver(records => {
  if (!records.some(r => r.removedNodes.length)) return;
  for (let i = coachHandles.length - 1; i >= 0; i--) {
    const h = coachHandles[i];
    if (!h.root.isConnected || !h.slot.contains(h.root)) unmountCoach(h);
  }
}).observe(document.body, {childList:true, subtree:true});
injectCoaches();
