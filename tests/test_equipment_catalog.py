"""器械目录契约：≥100 选项、与动作库词表对齐、别名同源、选择器搜索与委托在位。"""
import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / 'app' / 'static' / 'index.html').read_text(encoding='utf-8')


def test_catalog_at_least_100_unique_and_covers_exercise_tags():
    from src.core.equipment_catalog import ALIASES, CATALOG, OPTIONS
    assert len(OPTIONS) >= 100
    assert len(OPTIONS) == len(set(OPTIONS))
    seed = json.loads((ROOT / 'data' / 'seed_exercises.json').read_text(encoding='utf-8'))
    exercises = seed if isinstance(seed, list) else seed.get('exercises', [])
    tags = set()
    for exercise in exercises:
        for part in re.split(r'[或、，,/]', str(exercise.get('equipment', ''))):
            if part.strip():
                tags.add(part.strip())
    assert tags <= set(OPTIONS), f'动作库词表未进选择器: {tags - set(OPTIONS)}'
    assert all(ALIASES[alias] == canonical
               for canonical, aliases in CATALOG.items() for alias in aliases)


def test_endpoint_serves_catalog_to_guest():
    from app.server import app
    with TestClient(app) as client:
        assert client.post('/api/auth/guest').status_code == 200
        resp = client.get('/api/equipment-catalog')
        assert resp.status_code == 200
        body = resp.json()
        assert len(body['options']) >= 100
        assert body['groups']['固定器械'].__contains__('蝴蝶机')


def test_picker_has_search_delegation_and_lazy_catalog():
    pack = (ROOT / 'app' / 'static' / 'equipment.js').read_text(encoding='utf-8')
    assert 'sel-search' in pack and '/api/equipment-catalog' in pack
    assert "fetch('/static/equipment.js')" in HTML  # load 事件后懒加载，守 3G
    assert "closest('.sel-opt')" in HTML
    assert 'EQUIPMENT_FALLBACK' in HTML  # 离线回落，不开天窗


def test_missing_equipment_notices_fold_aliases():
    from src.core.plan_finalization import equipment_notices
    result = {'days': [{'exercises': [{'name': '蝴蝶机夹胸'}, {'name': '引体向上'}]}]}
    meta = {'蝴蝶机夹胸': {'equipment': '固定器械'}, '引体向上': {'equipment': '单杠'}}
    profile = {'available_equipment': ['蝴蝶机', '引体向上架'], 'equipment_confirmed': True}
    assert equipment_notices(result, profile, meta) == []
    # 真缺件仍要报：只有蝴蝶机时引体向上缺单杠。
    partial = {'available_equipment': ['蝴蝶机'], 'equipment_confirmed': True}
    notices = equipment_notices(result, partial, meta)
    assert len(notices) == 1 and '单杠' in notices[0]