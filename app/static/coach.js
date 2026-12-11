// ═══ COACH CHARACTERS ═══
const COACH_CSS = `/* ═══ COACH CHARACTERS ═══ */
.coach-slot { display: inline-flex; align-items: flex-end; position: relative; }
.coach-slot svg { width: var(--coach-size, 64px); height: auto; display: block; overflow: visible; }
.coach-root { --c-ink: #1d1d1f; --c-skin: #ffc9a3; transform-origin: 50% 90%; }
.coach-root .c-lids rect { transform: scaleY(0); transform-box: fill-box; transform-origin: top center; }
.coach-root.is-blink .c-lids rect { transform: scaleY(1); }
.coach-root .c-mouth-open { opacity: 0; }
.coach-root.is-talk .c-mouth-open { opacity: 1; }
.coach-root.is-talk .c-mouth-closed { opacity: 0; }
.coach-root .c-symbol > * { opacity: 0; transition: opacity .18s; }
.coach-root[data-state="idle"] .c-body, .coach-root[data-state="idle"] .c-head { animation: coach-breathe 3s ease-in-out infinite; }
.coach-root[data-state="thinking"] .c-arm-r { transform: rotate(-38deg); transform-box: fill-box; transform-origin: 20% 90%; }
.coach-root[data-state="thinking"] .c-sym-question { opacity: 1; }
.coach-root[data-state="thinking"] .c-brows { transform: translateY(1.5px); }
.coach-root[data-state="talking"] .c-arm-r { transform: rotate(-14deg); transform-box: fill-box; transform-origin: 20% 90%; }
.coach-root[data-state="happy"] .c-lids rect { transform: scaleY(.55); }
.coach-root[data-state="concerned"] .c-brows { transform: rotate(8deg); transform-box: fill-box; transform-origin: center; }
.coach-root[data-state="concerned"] .c-sym-sweat { opacity: 1; }
.coach-root[data-state="celebrate"] .c-arm-r { transform: rotate(-70deg); transform-box: fill-box; transform-origin: 20% 90%; }
.coach-root[data-state="celebrate"] .c-arm-l { transform: rotate(30deg); transform-box: fill-box; transform-origin: 80% 90%; }
.coach-root[data-state="celebrate"] .c-sym-stars { opacity: 1; }
.coach-root[data-state="wave"] .c-arm-r { animation: coach-wave .9s ease-in-out; transform-box: fill-box; transform-origin: 20% 90%; }
.coach-root[data-state="wave"] { animation: coach-hop .9s ease-in-out; }
.coach-root[data-state="idle"]:hover { transform: rotate(-2deg); }
.coach-slot button.coach-hit { background: none; border: 0; padding: 0; min-width: 44px; min-height: 44px; cursor: pointer; }
.coach-bubble { position: absolute; bottom: calc(100% + 6px); left: 50%; transform: translateX(-50%); background: var(--bg-panel, #fff); border: 1px solid var(--steel, #d2d2d7); border-radius: 12px; padding: 6px 10px; font: 12px/1.45 var(--font-body, -apple-system, "PingFang SC", sans-serif); color: var(--chalk, #1d1d1f); white-space: nowrap; box-shadow: 0 2px 8px rgba(0,0,0,.10); z-index: 60; }
@keyframes coach-breathe { 0%,100% { transform: translateY(0); } 50% { transform: translateY(1.6px); } }
@keyframes coach-wave { 0%,100% { transform: rotate(0); } 30% { transform: rotate(-64deg); } 60% { transform: rotate(-40deg); } }
@keyframes coach-hop { 0%,100% { transform: translateY(0); } 35% { transform: translateY(-6px); } }
@keyframes coach-enter { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
.coach-slot.is-enter { animation: coach-enter .5s ease-out; }
.coach-trio { display: flex; gap: 12px; justify-content: center; margin: 0; }
.welcome-area .empty-state { padding-top: 24px; }
.coach-title-row { display: flex; align-items: center; gap: 10px; }
.coach-title-row h3 { margin: 0; }
.coach-feedback-row { display: flex; align-items: center; gap: 12px; margin: 8px 0 0; }
.coach-feedback-row .status-panel, .coach-feedback-row .error-panel { margin: 0; flex: 1 1 auto; min-width: 0; }
.coach-feedback-row [data-coach]:empty { display: none; }
.coach-feedback-row:has(.status-panel[hidden]):has(.error-panel[hidden]):has(.coach-root[data-state="idle"]) { display: none; }
.qa-answer-row { display: flex; align-items: flex-start; gap: 10px; }
.qa-answer-row .coach-slot { flex: 0 0 auto; }
.qa-answer-row .chat-ai-bubble { flex: 1 1 auto; min-width: 0; }
.qa-answer-row .coach-bubble, .coach-title-row .coach-bubble { left: 0; transform: none; }
.chat-turn.has-coach > .live-stage, .chat-turn.has-coach > .stage-detail, .chat-turn.has-coach > .qa-answer-meta, .chat-turn.has-coach > .chat-sources { margin-left: 54px; }
.diet-stats-head { align-items: center; }
.diet-stats-head > .btn-secondary { margin-left: auto; }
.coach-corner { margin-left: auto; }
.coach-corner .coach-bubble { bottom: auto; top: calc(100% + 6px); }
@media (prefers-reduced-motion: reduce) {
  .coach-root[data-state="idle"] .c-body, .coach-root[data-state="idle"] .c-head,
  .coach-root[data-state="wave"], .coach-root[data-state="wave"] .c-arm-r,
  .coach-slot.is-enter { animation: none; }
}
@media (max-width: 768px) {
  .coach-root .c-symbol > * { transition: none; }
  .coach-bubble { white-space: normal; max-width: 180px; }
}
`;
(function () { const st = document.createElement('style'); st.textContent = COACH_CSS; document.head.appendChild(st); })();
const COACH_SVG_NS = 'http://www.w3.org/2000/svg';
function svgNode(spec) {
  const n = document.createElementNS(COACH_SVG_NS, spec[0]);
  const attrs = spec[1] || {};
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  for (let i = 2; i < spec.length; i++) {
    n.appendChild(typeof spec[i] === 'string' ? document.createTextNode(spec[i]) : svgNode(spec[i]));
  }
  return n;
}
const COACH_SHARED = [
  ['g', { class: 'c-body' }, ['path', { d: 'M42 96 Q60 88 78 96 L82 132 Q60 140 38 132 Z', fill: 'var(--c-shirt)', stroke: 'var(--c-ink)', 'stroke-width': 3 }]],
  ['g', { class: 'c-arm-l' }, ['path', { d: 'M44 100 Q32 112 36 126', fill: 'none', stroke: 'var(--c-ink)', 'stroke-width': 9, 'stroke-linecap': 'round' }], ['path', { d: 'M44 100 Q32 112 36 126', fill: 'none', stroke: 'var(--c-skin)', 'stroke-width': 5, 'stroke-linecap': 'round' }]],
  ['g', { class: 'c-arm-r' }, ['path', { d: 'M76 100 Q88 92 92 78', fill: 'none', stroke: 'var(--c-ink)', 'stroke-width': 9, 'stroke-linecap': 'round' }], ['path', { d: 'M76 100 Q88 92 92 78', fill: 'none', stroke: 'var(--c-skin)', 'stroke-width': 5, 'stroke-linecap': 'round' }]],
  ['g', { class: 'c-head' }, ['circle', { cx: 26, cy: 54, r: 6, fill: 'var(--c-skin)', stroke: 'var(--c-ink)', 'stroke-width': 2 }], ['circle', { cx: 94, cy: 54, r: 6, fill: 'var(--c-skin)', stroke: 'var(--c-ink)', 'stroke-width': 2 }], ['circle', { cx: 60, cy: 52, r: 34, fill: 'var(--c-skin)', stroke: 'var(--c-ink)', 'stroke-width': 3 }]],
  ['g', { class: 'c-eyes' }, ['circle', { cx: 48, cy: 56, r: 5, fill: 'var(--c-ink)' }], ['circle', { cx: 72, cy: 56, r: 5, fill: 'var(--c-ink)' }], ['circle', { cx: 50, cy: 54, r: 1.6, fill: '#fff' }], ['circle', { cx: 74, cy: 54, r: 1.6, fill: '#fff' }]],
  ['g', { class: 'c-lids' }, ['rect', { x: 42, y: 50, width: 12, height: 12, fill: 'var(--c-skin)' }], ['rect', { x: 66, y: 50, width: 12, height: 12, fill: 'var(--c-skin)' }]],
  ['g', { class: 'c-brows' }, ['path', { d: 'M42 44 Q48 41 54 44', fill: 'none', stroke: 'var(--c-ink)', 'stroke-width': 3, 'stroke-linecap': 'round' }], ['path', { d: 'M66 44 Q72 41 78 44', fill: 'none', stroke: 'var(--c-ink)', 'stroke-width': 3, 'stroke-linecap': 'round' }]],
  ['g', { class: 'c-mouth' }, ['path', { class: 'c-mouth-closed', d: 'M52 66 Q60 73 68 66', fill: 'none', stroke: 'var(--c-ink)', 'stroke-width': 3, 'stroke-linecap': 'round' }], ['path', { class: 'c-mouth-open', d: 'M52 65 Q60 78 68 65 Q60 70 52 65 Z', fill: '#7a3b2e', stroke: 'var(--c-ink)', 'stroke-width': 2.5 }]],
  ['g', { class: 'c-blush' }, ['ellipse', { cx: 40, cy: 64, rx: 5, ry: 3, fill: '#ff9d7a', opacity: .5 }], ['ellipse', { cx: 80, cy: 64, rx: 5, ry: 3, fill: '#ff9d7a', opacity: .5 }]],
  ['g', { class: 'c-symbol' },
    ['g', { class: 'c-sym-question' }, ['circle', { cx: 98, cy: 20, r: 10, fill: '#fff', stroke: 'var(--c-ink)', 'stroke-width': 2.5 }], ['path', { d: 'M95 17 Q98 14 101 17 Q101 20 98 21 L98 23', fill: 'none', stroke: 'var(--c-ink)', 'stroke-width': 2.5 }], ['circle', { cx: 98, cy: 26, r: 1.2, fill: 'var(--c-ink)' }]],
    ['path', { class: 'c-sym-sweat', d: 'M20 24 Q26 34 20 38 Q14 34 20 24 Z', fill: '#7ec8ff', stroke: 'var(--c-ink)', 'stroke-width': 2 }],
    ['g', { class: 'c-sym-stars' }, ['path', { d: 'M96 14 L98 20 L104 22 L98 24 L96 30 L94 24 L88 22 L94 20 Z', fill: '#f5c542', stroke: 'var(--c-ink)', 'stroke-width': 2 }]]],
];
const COACHES = {
  tie: { name: '阿铁', role: '训练教练', vars: { '--c-main': '#ea580c', '--c-shirt': '#ea580c', '--c-hair': '#4a3728' },
    hair: ['path', { d: 'M27 46 Q25 14 60 14 Q95 14 93 46 L86 34 L78 40 L70 28 L60 36 L50 28 L42 40 L34 34 Z', fill: 'var(--c-hair)', stroke: 'var(--c-ink)', 'stroke-width': 3, 'stroke-linejoin': 'round' }],
    band: ['path', { d: 'M28 40 Q60 26 92 40 L92 48 Q60 34 28 48 Z', fill: 'var(--c-main)', stroke: 'var(--c-ink)', 'stroke-width': 2.5 }],
    neck: ['g', {}, ['path', { d: 'M52 88 Q60 96 68 88', fill: 'none', stroke: 'var(--c-ink)', 'stroke-width': 2 }], ['circle', { cx: 60, cy: 98, r: 5, fill: '#f5c542', stroke: 'var(--c-ink)', 'stroke-width': 2 }]],
    prop: ['g', {}, ['rect', { x: 82, y: 64, width: 22, height: 6, rx: 3, fill: '#9a9aa2', stroke: 'var(--c-ink)', 'stroke-width': 2 }], ['rect', { x: 78, y: 57, width: 7, height: 20, rx: 3, fill: '#4a4a52', stroke: 'var(--c-ink)', 'stroke-width': 2 }], ['rect', { x: 101, y: 57, width: 7, height: 20, rx: 3, fill: '#4a4a52', stroke: 'var(--c-ink)', 'stroke-width': 2 }]] },
  man: { name: '小满', role: '营养教练', vars: { '--c-main': '#34a853', '--c-shirt': '#ffffff', '--c-hair': '#6b4a2f' },
    hair: ['g', {}, ['path', { d: 'M26 50 Q26 16 60 16 Q94 16 94 50 Q80 34 60 34 Q40 34 26 50 Z', fill: 'var(--c-hair)', stroke: 'var(--c-ink)', 'stroke-width': 3 }], ['circle', { cx: 60, cy: 12, r: 10, fill: 'var(--c-hair)', stroke: 'var(--c-ink)', 'stroke-width': 3 }], ['rect', { x: 52, y: 18, width: 16, height: 5, rx: 2.5, fill: '#ea580c' }]],
    band: ['g', {}],
    neck: ['g', {}, ['path', { d: 'M48 92 L48 102 M72 92 L72 102', stroke: 'var(--c-main)', 'stroke-width': 4 }], ['path', { d: 'M46 100 L74 100 L76 130 Q60 136 44 130 Z', fill: 'var(--c-main)', stroke: 'var(--c-ink)', 'stroke-width': 2.5 }]],
    prop: ['g', {}, ['rect', { x: 20, y: 96, width: 20, height: 26, rx: 3, fill: '#fff', stroke: 'var(--c-ink)', 'stroke-width': 2.5 }], ['path', { d: 'M25 104 H35 M25 110 H35 M25 116 H31', stroke: '#9a9aa2', 'stroke-width': 2 }], ['circle', { cx: 94, cy: 80, r: 8, fill: '#e5484d', stroke: 'var(--c-ink)', 'stroke-width': 2 }], ['path', { d: 'M94 72 Q96 68 99 68', fill: 'none', stroke: '#34a853', 'stroke-width': 2.5 }]] },
  zhi: { name: '小知', role: '问答教练', vars: { '--c-main': '#4a6fa5', '--c-shirt': '#4a6fa5', '--c-hair': '#2b2b33' },
    hair: ['path', { d: 'M26 56 Q24 14 60 14 Q96 14 94 56 Q94 66 88 68 L88 44 Q60 30 32 44 L32 68 Q26 66 26 56 Z', fill: 'var(--c-hair)', stroke: 'var(--c-ink)', 'stroke-width': 3 }],
    band: ['g', {}, ['circle', { cx: 48, cy: 56, r: 9, fill: 'none', stroke: 'var(--c-ink)', 'stroke-width': 2.5 }], ['circle', { cx: 72, cy: 56, r: 9, fill: 'none', stroke: 'var(--c-ink)', 'stroke-width': 2.5 }], ['path', { d: 'M57 56 H63', stroke: 'var(--c-ink)', 'stroke-width': 2.5 }]],
    neck: ['path', { d: 'M60 92 L60 130', stroke: '#9a9aa2', 'stroke-width': 2.5 }],
    prop: ['g', {}, ['path', { d: 'M78 100 L98 94 L110 100 L90 106 Z', fill: '#fff', stroke: 'var(--c-ink)', 'stroke-width': 2.5 }], ['path', { d: 'M90 106 L90 112 M78 100 L78 106 L90 112 L110 106 L110 100', fill: 'none', stroke: 'var(--c-ink)', 'stroke-width': 2.5 }]] },
};
var coachHandles = [];
function mountCoach(slot, coachId, size) {
  const cfg = COACHES[coachId];
  if (!slot || !cfg || slot.dataset.coachMounted) return null;
  slot.dataset.coachMounted = '1';
  slot.classList.add('coach-slot');
  slot.style.setProperty('--coach-size', size + 'px');
  const root = svgNode(['svg', { class: 'coach-root', viewBox: '0 0 120 150', role: 'img', 'data-state': 'idle', 'aria-label': cfg.name + '（' + cfg.role + '）：待机' }]);
  for (const k in cfg.vars) root.style.setProperty(k, cfg.vars[k]);
  COACH_SHARED.forEach((spec) => root.appendChild(svgNode(spec)));
  root.appendChild(svgNode(['g', { class: 'c-hair' }, cfg.hair]));
  root.appendChild(svgNode(['g', { class: 'c-band' }, cfg.band]));
  root.appendChild(svgNode(['g', { class: 'c-neck' }, cfg.neck]));
  root.appendChild(svgNode(['g', { class: 'c-prop' }, cfg.prop]));
  root.appendChild(root.querySelector('.c-symbol'));
  const hit = document.createElement('button');
  hit.type = 'button';
  hit.className = 'coach-hit';
  hit.setAttribute('aria-label', '和' + cfg.role + cfg.name + '互动');
  hit.appendChild(root);
  slot.replaceChildren(hit);
  const handle = { root, slot, coachId, cfg, state: 'idle', blinkTimer: 0, talkTimer: 0, bubbleTimer: 0, prev: 'idle' };
  hit.addEventListener('click', () => coachClick(handle));
  coachHandles.push(handle);
  scheduleBlink(handle);
  return handle;
}
const COACH_STATE_LABEL = { idle: '待机', thinking: '正在思考', talking: '正在回答', happy: '开心', concerned: '担忧', celebrate: '庆祝', wave: '打招呼' };
const COACH_MOUTH = { happy: 'M50 64 Q60 76 70 64', concerned: 'M52 69 Q60 64 68 69', idle: 'M52 66 Q60 73 68 66' };
function setCoachState(handle, state, opts) {
  if (!handle) return;
  const o = opts || {};
  if (state === 'wave') handle.prev = handle.state;
  handle.state = state;
  handle.root.setAttribute('data-state', state);
  handle.root.setAttribute('aria-label', handle.cfg.name + '（' + handle.cfg.role + '）：' + COACH_STATE_LABEL[state]);
  const mouth = handle.root.querySelector('.c-mouth-closed');
  if (mouth) mouth.setAttribute('d', COACH_MOUTH[state] || COACH_MOUTH.idle);
  if (o.line) showCoachBubble(handle, o.line);
  const holdMs = o.holdMs || (state === 'concerned' && handle.slot.closest('.coach-feedback-row') ? 6000 : 0);
  if (holdMs) setTimeout(() => { if (handle.state === state) setCoachState(handle, state === 'wave' ? handle.prev : 'idle'); }, holdMs);
}
function scheduleBlink(handle) {
  handle.blinkTimer = setTimeout(() => {
    if (!document.hidden) {
      handle.root.classList.add('is-blink');
      setTimeout(() => handle.root.classList.remove('is-blink'), 130);
    }
    scheduleBlink(handle);
  }, 4000 + Math.random() * 3000);
}
function coachTalkTick(handle) {
  if (!handle || handle.state !== 'talking') return;
  handle.root.classList.add('is-talk');
  clearTimeout(handle.talkTimer);
  handle.talkTimer = setTimeout(() => handle.root.classList.remove('is-talk'), 120);
}
function coachTalk(handle) {
  if (!handle) return;
  if (handle.state !== 'talking') setCoachState(handle, 'talking');
  coachTalkTick(handle);
}
function coachReact(coachId, state, lineKey, opts) {
  coachHandles.forEach((h) => {
    if (h.coachId !== coachId) return;
    const o = Object.assign({}, opts || {});
    if (lineKey) o.line = pickCoachLine(h, lineKey);
    setCoachState(h, state, o);
  });
}
const COACH_LINES = {
  tie: {
    idle_click: ['稳住，再来一组！', '动作做标准，比加重量重要。', '今天练哪儿？我陪你。'],
    thinking: ['我在想怎么排今天这套。', '先看看你的档案再定。', '稍等，给你配个合适的。'],
    success: ['这套安排妥了，开练！', '计划出来了，照着做就行。', '不错，今天有得练了。'],
    blocked: ['这个先别硬来，听我说。', '有不舒服就先停，咱们换条路。', '安全比重量要紧。'],
    rest_end: ['休息结束，下一组走起！', '喘匀了？来，继续。', '时间到，稳住节奏。'],
    undo: ['撤回了，当没发生过。', '好，恢复原样。', '删错了？给你找回来了。'],
  },
  man: {
    idle_click: ['吃够了才有力气练。', '今天蛋白质够不够？', '别饿着肚子训练。'],
    thinking: ['我在搭今天的三餐。', '看看你的忌口再配。', '稍等，算一下份量。'],
    success: ['这一餐蛋白质不错，给你记上。', '记好了，今天吃得挺均衡。', '搭配出来了，照着吃就行。'],
    blocked: ['这个和你忌口的冲突，换一样。', '先别吃这个，听我解释。', '份量超了，咱们调一调。'],
    rest_end: ['休息时补口水。', '缓一缓，别急着下一组。', '喝点水再练。'],
    undo: ['记错了？给你撤了。', '好，恢复原来那条。', '撤销成功，别担心。'],
  },
  zhi: {
    idle_click: ['先给结论，再说依据。', '这个问题要分两种情况。', '说说你的场景，我帮你拆。'],
    thinking: ['我查一下依据再答。', '稍等，分情况想想。', '让我把证据理一理。'],
    success: ['答完了，依据在下面。', '结论给你，来源可查。', '这个问题说清楚了。'],
    blocked: ['这个情况要先停一停，听我说。', '涉及身体不适，先找专业的人。', '我不能给你冒险的建议。'],
    rest_end: ['休息结束，继续吧。', '缓好了就下一组。', '时间到。'],
    undo: ['撤回了，记录恢复原样。', '好，当没删过。', '给你找回来了。'],
  },
};
const coachLineCursor = {};
function pickCoachLine(handle, key) {
  const bucket = (COACH_LINES[handle.coachId] || {})[key] || [];
  if (!bucket.length) return '';
  const ck = handle.coachId + ':' + key;
  const i = (coachLineCursor[ck] || 0) % bucket.length;
  coachLineCursor[ck] = i + 1;
  return bucket[i];
}
function showCoachBubble(handle, text) {
  if (!text) return;
  clearTimeout(handle.bubbleTimer);
  let b = handle.slot.querySelector('.coach-bubble');
  if (!b) {
    b = document.createElement('span');
    b.className = 'coach-bubble';
    b.setAttribute('aria-hidden', 'true');
    handle.slot.appendChild(b);
  }
  b.textContent = text;
  handle.bubbleTimer = setTimeout(() => { if (b.parentNode) b.parentNode.removeChild(b); }, 5000);
}
function coachClick(handle) {
  setCoachState(handle, 'wave', { line: pickCoachLine(handle, 'idle_click'), holdMs: 900 });
}
function injectCoaches() {
  const mobile = window.matchMedia('(max-width: 768px)').matches;
  const trio = [];
  document.querySelectorAll('[data-coach]').forEach((slot) => {
    const size = parseInt(mobile ? (slot.dataset.coachM || slot.dataset.coachSize) : slot.dataset.coachSize, 10) || 64;
    const h = mountCoach(slot, slot.dataset.coach, size);
    if (h) {
      slot.classList.add('is-enter');
      setTimeout(() => slot.classList.remove('is-enter'), 600);
      if (slot.closest('.coach-trio')) trio.push(h);
    }
  });
  trio.forEach((h, i) => setTimeout(() => setCoachState(h, 'wave', { holdMs: 900 }), 300 + i * 150));
}
injectCoaches();

