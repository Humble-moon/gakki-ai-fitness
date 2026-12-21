/* flourish.js — 数字滚入与可见性暂停。点缀样式在 flourish.css，
   由 index 的懒加载器在 load 后注入（首屏 DCL 与 gzip 预算零负担）。 */
(function () {
  var d = document, h = d.documentElement;
  d.addEventListener('visibilitychange', function () {
    h.classList.toggle('im-paused', d.hidden);
  });
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ── 宽屏两侧空带的器械伙伴（纯装饰，aria-hidden；样式与动效在 flourish.css）──
  var INK = '#18181B', STEEL = '#A1A1AA', OR = '#ea580c', ORS = '#c2410c',
      TEAL = '#0f766e', TEALS = '#115e59', BLUE = '#2563eb', BLUES = '#1e40af',
      AMBER = '#d97706', AMBERS = '#b45309', MAG = '#be185d';
  function face(x, y, s, color) {
    return '<g class="im-eyes"><circle cx="' + (x - 4 * s) + '" cy="' + y + '" r="' + 1.9 * s + '" fill="' + color + '"/>' +
      '<circle cx="' + (x + 4 * s) + '" cy="' + y + '" r="' + 1.9 * s + '" fill="' + color + '"/></g>' +
      '<path d="M' + (x - 4 * s) + ' ' + (y + 3.4 * s) + ' q' + 4 * s + ' ' + 3 * s + ' ' + 8 * s + ' 0" stroke="' + color +
      '" stroke-width="' + 1.6 * s + '" fill="none" stroke-linecap="round"/>';
  }
  function shadow(cx, cy, rx) {
    return '<ellipse class="im-shadow" cx="' + cx + '" cy="' + cy + '" rx="' + rx + '" ry="3.4" fill="rgba(24,24,27,.10)"/>';
  }
  var SVG = {
    dumbbell: '<svg viewBox="0 0 96 50" width="88" height="46" aria-hidden="true">' + shadow(48, 46, 26) +
      '<g class="im-bob"><rect x="30" y="20" width="36" height="9" rx="4.5" fill="' + STEEL + '"/>' +
      '<rect x="8" y="9" width="13" height="31" rx="6" fill="' + OR + '"/><rect x="21" y="14" width="8" height="21" rx="4" fill="' + ORS + '"/>' +
      '<rect x="75" y="9" width="13" height="31" rx="6" fill="' + OR + '"/><rect x="67" y="14" width="8" height="21" rx="4" fill="' + ORS + '"/>' +
      face(48, 23, 0.8, INK) + '</g></svg>',
    kettlebell: '<svg viewBox="0 0 56 62" width="50" height="55" aria-hidden="true">' + shadow(28, 58, 17) +
      '<g class="im-swing"><path d="M18 24 q10 -16 20 0" stroke="' + TEALS + '" stroke-width="6" fill="none" stroke-linecap="round"/>' +
      '<circle cx="28" cy="38" r="18" fill="' + TEAL + '"/><path d="M12 44 a18 18 0 0 0 32 0 z" fill="' + TEALS + '" opacity=".45"/>' +
      face(28, 36, 0.9, '#ffffff') + '</g></svg>',
    sparkles: '<svg viewBox="0 0 64 40" width="56" height="35" aria-hidden="true">' +
      '<path class="im-twinkle" d="M14 2 L16.5 11 L26 13.5 L16.5 16 L14 25 L11.5 16 L2 13.5 L11.5 11 Z" fill="' + OR + '" opacity=".55"/>' +
      '<path class="im-twinkle im-d2" d="M44 14 L46 20.5 L52.5 22.5 L46 24.5 L44 31 L42 24.5 L35.5 22.5 L42 20.5 Z" fill="' + TEAL + '" opacity=".45"/>' +
      '<circle class="im-twinkle im-d3" cx="56" cy="8" r="2.6" fill="' + AMBER + '" opacity=".5"/>' +
      '<g class="im-orbit"><rect x="0" y="0" width="64" height="40" fill="none"/><circle cx="54" cy="7" r="2.2" fill="' + OR + '" opacity=".6"/></g></svg>',
    barbell: '<svg viewBox="0 0 128 46" width="112" height="40" aria-hidden="true">' + shadow(64, 42, 40) +
      '<g class="im-tilt"><rect x="14" y="18" width="100" height="6" rx="3" fill="' + STEEL + '"/>' +
      '<rect x="6" y="7" width="11" height="30" rx="5" fill="' + OR + '"/><rect x="17" y="11" width="7" height="22" rx="3.5" fill="' + ORS + '"/>' +
      '<rect x="111" y="7" width="11" height="30" rx="5" fill="' + OR + '"/><rect x="104" y="11" width="7" height="22" rx="3.5" fill="' + ORS + '"/>' +
      '<rect x="27" y="15" width="4" height="12" rx="2" fill="' + INK + '" opacity=".35"/><rect x="97" y="15" width="4" height="12" rx="2" fill="' + INK + '" opacity=".35"/>' +
      face(64, 20, 0.8, INK) + '</g></svg>',
    bottle: '<svg viewBox="0 0 36 62" width="32" height="55" aria-hidden="true">' + shadow(18, 58, 12) +
      '<g class="im-bob im-d2"><rect x="12" y="3" width="12" height="9" rx="3" fill="' + BLUES + '"/>' +
      '<rect x="8" y="11" width="20" height="46" rx="8" fill="' + BLUE + '"/>' +
      '<rect x="8" y="26" width="20" height="13" fill="#ffffff" opacity=".9"/>' +
      face(18, 31, 0.7, INK) + '</g></svg>',
    medal: '<svg viewBox="0 0 44 58" width="40" height="53" aria-hidden="true">' + shadow(22, 54, 13) +
      '<g class="im-swing im-d3"><path d="M14 3 L20 19 M30 3 L24 19" stroke="' + MAG + '" stroke-width="6" stroke-linecap="round"/>' +
      '<circle cx="22" cy="34" r="14" fill="' + AMBER + '"/><circle cx="22" cy="34" r="9.5" fill="' + AMBERS + '"/>' +
      '<path d="M22 28.5 L23.8 32.2 L27.8 32.8 L24.9 35.6 L25.6 39.6 L22 37.7 L18.4 39.6 L19.1 35.6 L16.2 32.8 L20.2 32.2 Z" fill="#ffffff" opacity=".92"/></g></svg>',
    sleep: '<svg viewBox="0 0 96 50" width="72" height="38" aria-hidden="true" style="display:block;margin:0 auto 10px;--amp:-4px;--bdur:4.8s">' + shadow(48, 46, 24) +
      '<g class="im-bob im-d3"><rect x="30" y="20" width="36" height="9" rx="4.5" fill="' + STEEL + '"/>' +
      '<rect x="8" y="9" width="13" height="31" rx="6" fill="' + OR + '" opacity=".8"/><rect x="21" y="14" width="8" height="21" rx="4" fill="' + ORS + '" opacity=".8"/>' +
      '<rect x="75" y="9" width="13" height="31" rx="6" fill="' + OR + '" opacity=".8"/><rect x="67" y="14" width="8" height="21" rx="4" fill="' + ORS + '" opacity=".8"/>' +
      '<path d="M42 24 q2 2 4 0 M50 24 q2 2 4 0" stroke="' + INK + '" stroke-width="1.6" fill="none" stroke-linecap="round"/>' +
      '<path d="M62 12 q3 -3 6 0 M66 6 q2.4 -2.4 4.8 0" stroke="' + STEEL + '" stroke-width="1.6" fill="none" stroke-linecap="round"/></g></svg>'
  };
  var MOTION = {
    dumbbell: { f: '19s', wx: '12px', wy: '-18px', wx2: '-9px', wy2: '14px', amp: '-12px', r0: '-3deg', r1: '5deg', b: '3.6s', act: 'curl', a: '7.5s' },
    kettlebell: { f: '23s', wx: '-14px', wy: '16px', wx2: '10px', wy2: '-12px', sw: '10deg', b: '4.3s' },
    sparkles: { f: '17s', wx: '10px', wy: '12px', wx2: '-12px', wy2: '-10px', b: '3.1s' },
    barbell: { f: '21s', wx: '-12px', wy: '-14px', wx2: '9px', wy2: '16px', amp: '-10px', r0: '2deg', r1: '-4deg', b: '3.9s', act: 'press', a: '9s' },
    bottle: { f: '18s', wx: '12px', wy: '18px', wx2: '-8px', wy2: '-14px', amp: '-10px', r0: '-2deg', r1: '3deg', b: '3.4s', act: 'hop', a: '8s' },
    medal: { f: '24s', wx: '-10px', wy: '-16px', wx2: '12px', wy2: '10px', sw: '12deg', b: '4.6s' }
  };
  var DUST = {
    'im-rail-left': [['12%', '30%', 'rgba(234,88,12,.4)', '3.8s', '0s'], ['46%', '64%', 'rgba(15,118,110,.35)', '4.6s', '.9s'], ['78%', '26%', 'rgba(217,119,6,.4)', '3.2s', '1.7s']],
    'im-rail-right': [['20%', '66%', 'rgba(15,118,110,.35)', '4.2s', '.4s'], ['52%', '30%', 'rgba(234,88,12,.4)', '3.6s', '1.2s'], ['84%', '60%', 'rgba(217,119,6,.4)', '4.8s', '2s']]
  };
  function rail(cls, items) {
    var box = d.createElement('div');
    box.className = 'im-rail ' + cls;
    box.setAttribute('aria-hidden', 'true');
    box.innerHTML = items.map(function (k) {
      var m = MOTION[k];
      var vars = '--fdur:' + m.f + ';--wx:' + m.wx + ';--wy:' + m.wy + ';--wx2:' + m.wx2 + ';--wy2:' + m.wy2 + ';--bdur:' + m.b +
        (m.amp ? ';--amp:' + m.amp + ';--r0:' + m.r0 + ';--r1:' + m.r1 : '') + (m.sw ? ';--sw:' + m.sw : '');
      var inner = m.act ? '<span class="im-act im-act-' + m.act + '" style="--adur:' + m.a + '">' + SVG[k] + '</span>' : SVG[k];
      return '<span class="im-float" style="' + vars + '">' + inner + '</span>';
    }).join('') + DUST[cls].map(function (p) {
      return '<i class="im-dust" style="top:' + p[0] + ';left:' + p[1] + ';background:' + p[2] + ';--ddur:' + p[3] + ';--ddel:' + p[4] + '"></i>';
    }).join('');
    d.body.appendChild(box);
  }
  rail('im-rail-left', ['dumbbell', 'kettlebell', 'sparkles']);
  rail('im-rail-right', ['barbell', 'bottle', 'medal']);
  var emptyBox = d.getElementById('saved-plans-empty');
  if (emptyBox) emptyBox.insertAdjacentHTML('afterbegin', SVG.sleep);

  if (reduced || navigator.webdriver) return;

  var SEL = '.nutrition-value, .diet-today-kcal';
  function roll(node) {
    if (node.dataset.imRoll) return;
    var raw = (node.textContent || '').trim();
    var m = raw.match(/^([\d,]+(?:\.\d+)?)/);
    if (!m) return;
    var target = parseFloat(m[1].replace(/,/g, ''));
    if (!isFinite(target) || target <= 0) return;
    var suffix = raw.slice(m[1].length);
    var dec = (m[1].split('.')[1] || '').length;
    node.dataset.imRoll = '1';
    var t0 = performance.now(), D = 550;
    function fmt(v) {
      return v.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
    }
    function step(t) {
      var p = Math.min(1, (t - t0) / D);
      var e = 1 - Math.pow(1 - p, 3);
      node.textContent = fmt(target * e) + suffix;
      if (p < 1) requestAnimationFrame(step);
      else node.textContent = fmt(target) + suffix;
    }
    requestAnimationFrame(step);
  }
  function scan(root) {
    if (root.nodeType !== 1) return;
    if (root.matches && root.matches(SEL)) roll(root);
    if (root.querySelectorAll) root.querySelectorAll(SEL).forEach(roll);
  }
  scan(d.body);
  new MutationObserver(function (muts) {
    muts.forEach(function (m) { m.addedNodes.forEach(scan); });
  }).observe(d.body, { childList: true, subtree: true });
})();