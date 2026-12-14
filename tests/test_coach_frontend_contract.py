"""教练包独立于主页面；在离线 Node 时钟上驱动与问答/训练相同的生命周期。"""
import gzip
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / 'app' / 'static'
HTML = (STATIC / 'index.html').read_text(encoding='utf-8')
COACH = (STATIC / 'coach.js').read_text(encoding='utf-8')


def test_coach_block_no_innerhtml_no_prompt():
    assert 'innerHTML' not in COACH and 'prompt(' not in COACH and '.sr-only' not in COACH


def test_sse_count_unchanged():
    assert HTML.count('consumeSse(') == 4
    assert 'consumeSse(' not in COACH


def test_no_external_script():
    assert '<script src=' not in HTML and '<script src=' not in COACH


def test_lazy_loader_and_stubs():
    assert "fetch('/static/coach.js')" in HTML and "addEventListener('load'" in HTML
    assert 'var coachHandles = [];' in HTML and 'function coachReact() {}' in HTML
    assert 's.textContent = code;' in HTML


@pytest.mark.parametrize('fn', ['askQuestion', 'generatePlan', 'generateDietPlan', 'toggleWorkoutSet',
                                'stopWorkoutRest', 'finishWorkout', 'submitDietLog', 'showDietOverwriteBar'])
def test_page_hooks_remain_wired(fn):
    body = HTML.split('function ' + fn)[1].split('\nfunction ')[0]
    assert re.search(r'\b(coachReact|coachTalk|setCoachState)\(', body)


def test_hero_width_changes_with_viewport_not_just_initial_mount():
    rules = COACH.split('@media (max-width: 768px)', 1)
    assert len(rules) == 2
    assert re.search(r'\.coach-hero[^{}]*\{[^{}]*120px', rules[0])
    assert re.search(r'\.coach-hero[^{}]*\{[^{}]*80px', rules[1])


def test_motion_is_opt_in_and_no_persistent_animation_or_overlay():
    assert 'prefers-reduced-motion: no-preference' in COACH
    assert 'infinite' not in COACH and 'setInterval(' not in COACH
    assert 'position: absolute' not in COACH and 'position: fixed' not in COACH


# Only the DOM primitives used at the boundary. The code under test supplies all
# geometry, selectors, state transitions and registrations; time never really elapses.
DOM = r"""
const assert = require('node:assert/strict');
const timers = new Map(); let serial = 0, onMutation = () => {};
global.setTimeout = cb => { timers.set(++serial, cb); return serial; };
global.clearTimeout = key => timers.delete(key);
global.MutationObserver = class { constructor(cb) { onMutation = cb; } observe() {} };
class El {
  constructor(tag) {
    this.tag = tag; this.children = []; this.attrs = {}; this.dataset = {}; this.textContent = '';
    this.className = ''; this.style = {setProperty() {}};
    this.classList = {contains: k => this.className.split(' ').includes(k),
                      add: k => { if (!this.classList.contains(k)) this.className += ' ' + k; },
                      remove: k => { this.className = this.className.split(' ').filter(v => v !== k).join(' '); }};
  }
  setAttribute(k,v) { this.attrs[k] = String(v); if (k === 'class') this.className = v; }
  getAttribute(k) { return this.attrs[k]; }
  addEventListener() {}
  appendChild(n) { n.remove(); this.children.push(n); n.parentNode = this; return n; }
  append(...nodes) { nodes.forEach(n => this.appendChild(n)); }
  remove() { if (this.parentNode) this.parentNode.children = this.parentNode.children.filter(n=>n!==this); this.parentNode = null; }
  replaceChildren(...nodes) { [...this.children].forEach(n => n.remove()); this.append(...nodes); }
  contains(n) { return this === n || this.children.some(c=>c.contains(n)); }
  get isConnected() { return body.contains(this); }
  matches(s) { return s.split(',').some(v => {v = v.trim(); return v === this.tag ||
      v === '#' + this.id || (v.startsWith('.') && this.classList.contains(v.slice(1))) ||
      (v === '[data-coach]' && !!this.dataset.coach) || v === '[data-coach="' + this.dataset.coach + '"]'; }); }
  closest(s) { return this.matches(s) ? this : this.parentNode?.closest(s) || null; }
  querySelectorAll(s) { return this.children.flatMap(c=>[...(c.matches(s)?[c]:[]), ...c.querySelectorAll(s)]); }
  querySelector(s) { return this.querySelectorAll(s)[0] || null; }
}
const body = new El('body'), head = new El('head');
global.document = {body, head, documentElement: body, createElement:t=>new El(t), createElementNS:(_,t)=>new El(t),
                   querySelectorAll:s=>body.querySelectorAll(s), getElementById:id=>body.querySelector('#'+id)};
global.window = {matchMedia: () => ({matches:false})};
const hero = body.appendChild(new El('div')); hero.id = 'coach-trio';
const identity = hero.appendChild(new El('strong')); identity.textContent = '阿铁 · 训练教练';
function slot(id, parent) { const s = new El('span'); s.dataset.coach=id; parent?.appendChild(s); return s; }
const title = body.appendChild(new El('div')); title.className='coach-title-row';
const diet = slot('man',title);
"""


def run_coaches(script, setup=''):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is needed for the offline JavaScript lifecycle tests')
    proc = subprocess.run([node], input='\n'.join((DOM, setup, COACH, script)),
                          text=True, capture_output=True, cwd=ROOT, timeout=10)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize('hero_shape,expected', [
    ('', 1),  # Empty art slot; the neighboring HTML owns the byline.
    ("slot('tie',hero);", 1),  # Single-coach shell still mounts one portrait.
    ("hero.dataset.coach = 'tie';", 1),
    ("hero.id = ''; hero.className = 'coach-trio'; slot('tie',hero); slot('man',hero); slot('zhi',hero);", 3),
])
def test_hero_mounts_authored_trio_and_legacy_shells_idempotently(hero_shape, expected):
    run_coaches(r"""
    injectCoaches();
    assert.equal(hero.querySelectorAll('img').length, EXPECT);
    const portrait = hero.querySelector('img').parentNode;
    assert.match(portrait.getAttribute('aria-label'), /阿铁/);
    assert(portrait.parentNode.classList.contains('coach-hero'));
    assert(hero.contains(identity)); assert.equal(hero.querySelectorAll('.coach-signature').length, 0);
    // authored 挂载点全部装配，不再隐藏「多余」占位——三人教练团是定稿观感。
    for (const s of hero.querySelectorAll('[data-coach]')) assert(!s.hidden);
    if (EXPECT === 3) {
      const labels = [...hero.querySelectorAll('img')].map(i => i.parentNode.getAttribute('aria-label')).join('|');
      assert.match(labels, /小满/); assert.match(labels, /小知/);
    }
    assert.match(diet.querySelector('.coach-signature').textContent, /小满.*营养/);
    assert.equal(coachHandles.length, EXPECT + 1);
    injectCoaches(); // 幂等：重复装配不叠影
    assert.equal(hero.querySelectorAll('img').length, EXPECT);
    """, setup=hero_shape + f'\nconst EXPECT = {expected};')


@pytest.mark.parametrize('coach_id', ['tie', 'man', 'zhi'])
def test_approved_sticker_is_local_transparent_and_lightweight(coach_id):
    from PIL import Image

    asset = STATIC / 'coaches' / f'{coach_id}.webp'
    assert asset.is_file(), f'Missing approved sticker for {coach_id}'
    assert asset.stat().st_size <= 12 * 1024
    with Image.open(asset) as image:
        assert image.format == 'WEBP'
        assert image.size == (240, 240)
        assert image.getchannel('A').getextrema() == (0, 255)


def test_seven_states_and_three_approved_stickers_without_spoken_overlays():
    run_coaches(r"""
    mountCoach(slot('tie',body),'tie',36);
    const h = mountCoach(slot('zhi',body),'zhi',36);
    const images = Object.fromEntries(coachHandles.map(x => [x.coachId, x.root.querySelector('img')?.getAttribute('src')]));
    assert.deepEqual(images, {man:'/static/coaches/man.webp', tie:'/static/coaches/tie.webp', zhi:'/static/coaches/zhi.webp'});
    for (const s of ['thinking','talking','happy','concerned','celebrate','wave','idle']) {
      coachReact('zhi',s,'blocked');
      assert.equal(h.root.getAttribute('data-state'), s);
      assert.match(h.root.getAttribute('aria-label'), /小知/);
      assert(!h.slot.querySelector('.coach-bubble'));
    }
    coachTalk(h); assert.equal(h.state, 'talking');
    """)


def test_same_state_replaces_hold_and_detached_portraits_release_all_work():
    run_coaches(r"""
    // 加载期 injectCoaches 已挂英雄位/饮食位；待机小动作调度各占一个 timer，
    // 故以加载基线计数：本用例只验证「被测手柄自己的 timer 随状态替换/卸载释放」。
    const base = timers.size;
    const s = slot('zhi'), h = mountCoach(s,'zhi',36); // App assembles the turn before insertion.
    body.appendChild(s); setCoachState(h,'happy',{holdMs:100});
    setCoachState(h,'happy',{holdMs:200}); assert.equal(timers.size,base+1);
    const moved = body.appendChild(new El('section')); moved.appendChild(s);
    onMutation([{removedNodes:[s]}]); assert(coachHandles.includes(h));
    s.replaceChildren(); onMutation([{removedNodes:[h.root]}]);
    assert(!coachHandles.includes(h)); assert.equal(timers.size,base);
    coachTalk(h); assert.equal(timers.size,base);
    const again = mountCoach(s,'zhi',36); assert(again && again !== h);
    setCoachState(again,'celebrate',{holdMs:100}); moved.remove();
    onMutation([{removedNodes:[moved]}]); assert(!coachHandles.includes(again)); assert.equal(timers.size,base);
    """)


def test_gzip_budget():
    out = subprocess.run(
        [str(ROOT / '.venv' / 'bin' / 'python'), '-c',
         "import gzip,sys; sys.path.insert(0,'.'); from app.server import _stripped_index; "
         "html,_etag=_stripped_index(); print(len(gzip.compress(html.encode('utf-8'), 9)))"],
        cwd=ROOT, capture_output=True, text=True, check=True)
    assert int(out.stdout.strip()) <= 124604
    assert len(gzip.compress(COACH.encode('utf-8'), 9)) <= 7168
