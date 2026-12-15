"""问答引用展开关键文案：确定性抽取、橙色展示、payload 带 excerpt。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / 'app' / 'static' / 'index.html').read_text(encoding='utf-8')
ORCH = (ROOT / 'src' / 'core' / 'orchestrator.py').read_text(encoding='utf-8')


def test_key_excerpt_picks_query_relevant_sentences():
    from src.core.orchestrator import _key_excerpt
    content = ('肩胛骨收紧下沉是卧推的地基。今天天气不错。'
               '杠铃走弧线能减少肩部撞击。 unrelated filler sentence here。')
    out = _key_excerpt(content, '卧推杠铃弧线伤肩')
    assert '肩胛骨' in out and '弧线' in out
    assert '天气' not in out


def test_key_excerpt_falls_back_and_truncates():
    from src.core.orchestrator import _key_excerpt
    assert _key_excerpt('第一句。第二句。', 'zzz') == '第一句。'
    assert _key_excerpt('', 'q') == ''
    long = '字' * 300 + '。'
    out = _key_excerpt(long, '字')
    assert len(out) == 121 and out.endswith('…')


def test_key_excerpt_strips_markdown_headings():
    from src.core.orchestrator import _key_excerpt
    out = _key_excerpt('## 杠铃轨迹\n\n正确的轨迹是弧线。无关句子。', '杠铃轨迹')
    assert '#' not in out and '\n' not in out
    assert '弧线' in out


def test_frontend_shows_orange_excerpt_on_expand():
    start = HTML.index('function renderSourceList')
    body = HTML[start:HTML.index('/* ================================================================', start)]
    assert "el('p', 'src-excerpt', source.excerpt)" in body
    assert '.src-excerpt { margin: 6px 0 2px; color: var(--accent-ink);' in HTML
    assert '"excerpt": _key_excerpt(c.get("content", ""), question)' in ORCH