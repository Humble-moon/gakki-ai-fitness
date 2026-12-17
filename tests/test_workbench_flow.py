"""训练工作台的可操作结构、真实 JS 取值与 API 边界。不调用模型或浏览器。"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from lxml import html


SOURCE = Path('app/static/index.html').read_text()
PAGE = html.fromstring(SOURCE)


def run_js(names, code):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node.js required for inline UI behavior tests')
    functions = [re.search(rf'^(?:async )?function {name}\([^\n]*?\) \{{.*?^\}}', SOURCE,
                           re.M | re.S).group() for name in names]
    subprocess.run([node, '-'], input='\n'.join(functions) + '\n' + code,
                   text=True, check=True, timeout=10)


def test_plan_has_one_reading_and_submission_order():
    panel = PAGE.get_element_by_id('panel-plan')
    ids = panel.xpath('.//*[@id]/@id')
    assert ids.index('plan-conditions') < ids.index('plan-query') < ids.index('btn-generate')
    assert len(PAGE.xpath('//*[@id="btn-generate"]')) == 1
    # 2026-12-14 用户要求教练团回到首屏：英雄位 authored 三人，不再是单只阿铁。
    assert PAGE.get_element_by_id('coach-trio').xpath('descendant-or-self::*/@data-coach') == ['tie', 'man', 'zhi']
    assert panel.xpath('.//*[@id="plan-result"]//*[contains(@class,"welcome-area")]')


@pytest.mark.parametrize('panel,field', [('plan', 'plan-query'), ('analysis', 'ex-desc'), ('qa', 'qa-query')])
def test_examples_fill_without_submitting(panel, field):
    examples = PAGE.get_element_by_id(f'panel-{panel}').xpath('.//button[contains(@class,"eq-chip")]')
    assert examples
    for button in examples:
        body = button.get('onclick')
        data = {k[5:]: v for k, v in button.attrib.items() if k.startswith('data-')}
        run_js([], f'''const assert = require('node:assert/strict');
          const fields = {{}}, document = {{getElementById: id => fields[id] ||= {{focus() {{}}}}}};
          (function() {{ {body} }}).call({{textContent:{json.dumps(button.text_content())}, dataset:{json.dumps(data)}}});
          assert.ok(fields[{json.dumps(field)}].value.trim());''')


def test_seven_navigation_buttons_are_peers_and_control_their_panels():
    nav = PAGE.xpath('//*[@role="tablist" and contains(@class,"feature-tabs")]')[0]
    tabs = nav.xpath('./button[@role="tab"]')
    names = ['plan', 'saved', 'analysis', 'log', 'progress', 'diet', 'qa']
    assert [tab.get('id') for tab in tabs] == [f'tab-{name}' for name in names]
    assert nav.xpath('.//*[@role="tab"]') == tabs
    assert nav.xpath('.//*[@aria-selected="true" and @tabindex="0"]') == tabs[:1]
    for name, tab in zip(names, tabs, strict=True):
        assert tab.get('aria-controls') == f'panel-{name}'
        assert PAGE.get_element_by_id(f'panel-{name}').get('aria-labelledby') == tab.get('id')


def test_styles_do_not_underline_application_controls():
    styles = '\n'.join(PAGE.xpath('//style/text()'))
    assert not re.search(r'text-decoration(?:-line)?\s*:[^;{}]*\bunderline\b', styles)


def test_programmatic_navigation_refreshes_visible_panel_once():
    run_js(['activateTab'], '''const assert = require('node:assert/strict');
        const calls = [], list = {querySelectorAll: () => [tab]}, tab = {id:'tab-progress',
          closest:()=>list, classList:{toggle(){}}, getAttribute:()=> 'panel-progress', setAttribute(){}, focus(){}};
        const panel = {hidden:true, classList:{toggle(){}}}, document = {getElementById:id=>id===tab.id?tab:panel};
        for (const name of ['loadTrainingStats','loadMemory','loadBodyMeasurements'])
          globalThis[name]=()=>{assert.equal(panel.hidden,false);calls.push(name)};
        activateTab('tab-progress');
        assert.deepEqual(calls,['loadTrainingStats','loadMemory','loadBodyMeasurements']);''')


def test_zero_experience_and_confirmed_empty_equipment_survive_form_roundtrip():
    inputs = {n.get('id'): n.get('value', '') for n in PAGE.xpath('//*[@id="profile-editor"]//*[self::input or self::textarea]')}
    run_js(['getProfile', 'applyProfileToForm'], f'''const assert = require('node:assert/strict');
       const fields=Object.fromEntries(Object.entries({json.dumps(inputs)}).map(([k,v])=>[k,{{
         raw:v, get value(){{return this.raw}}, set value(next){{this.raw=String(next)}}
       }}]));
       const document={{getElementById:id=>fields[id],querySelectorAll:()=>Object.values(fields)}};
       const profileEdits=new Set(), profileSaved=new Set(); let equipmentConfirmed=false;
       const setSelectValue=(id,v)=>{{fields[id].value=Array.isArray(v)?v.join(','):v; return true}};
       const getTags=id=>String(fields[id].value).split(',').filter(Boolean);
       function setEquipmentHint(){{}} function updateProfileSummary(){{}}
       applyProfileToForm({{training_years:0,available_equipment:[],equipment_confirmed:true,injuries:[],habits:[]}});
       const p=getProfile(); assert.equal(p.training_years,0); assert.deepEqual(p.available_equipment,[]);
       assert.equal(p.equipment_confirmed,true);''')


def test_clearing_optional_numbers_does_not_turn_defaults_into_user_values():
    run_js(['getProfile'], '''const assert = require('node:assert/strict');
      const fields = {height:{value:''}, weight:{value:''}, age:{value:''}, years:{value:'0'},
                      days:{value:''}, goal:{value:'增肌'}, sex:{value:'不填'}};
      const document = {getElementById:id=>fields[id]}, getTags = () => [], equipmentConfirmed = false;
      const p=getProfile(); assert.equal(p.age,null); assert.equal(p.height,180);
      assert.equal(p.weight,80); assert.equal(p.training_years,0); assert.equal(p.days_per_week,4);''')


def test_profile_response_cannot_cross_identity_or_overwrite_an_edit():
    run_js(['loadSavedProfile', 'profileIdentity', 'syncProfileIdentity', 'applyProfileToForm'], '''
      const assert = require('node:assert/strict');
      const input = {value:'80'}, document = {getElementById: () => input};
      const profileEdits = new Set(), profileSaved = new Set();
      let athleteKey = 'guest', currentUser = null, profileOwner = null, profileRead = 0;
      function resetProfileForm() { input.value = '80'; profileEdits.clear(); profileSaved.clear(); }
      function setEquipmentHint() {} function updateProfileSummary() {}
      const requests = [], fetch = () => new Promise(resolve => requests.push(weight =>
        resolve({ok:true,json:async()=>({preferences:[{key:'profile',value:{weight}}]})})));
      (async () => {
        const oldRead = loadSavedProfile();
        currentUser = {owner_key:'u:2'};
        const newRead = loadSavedProfile();
        input.value = '71'; profileEdits.add('weight');
        requests[1](65); await newRead;
        assert.equal(input.value,'71');
        requests[0](110); await oldRead;
        assert.equal(input.value,'71');
        assert.equal(profileSaved.size,0);
      })().catch(e => { console.error(e); process.exitCode=1 });''')


def test_plan_restore_does_not_replace_result_if_generation_started_during_load():
    run_js(['restoreLatestPlanOnWelcome'], '''
      const assert = require('node:assert/strict');
      const activeRequests = {plan:null}, athleteKey = 'guest', profileIdentity = () => 'guest';
      const area = {querySelector: () => true, replaceChildren: () => { reads.replaced = true; }};
      const document = {getElementById: () => area};
      const reads = [];
      const fetch = () => new Promise(resolve => reads.push(data => resolve({ok:true,json:async()=>data})));
      (async () => {
        const restore = restoreLatestPlanOnWelcome();
        reads[0]({plans:[{plan_id:'old'}]});
        await new Promise(resolve => setImmediate(resolve));
        activeRequests.plan = {};
        reads[1]({plan_name:'old'}); await restore;
        assert.equal(reads.replaced,undefined);
      })().catch(e => { console.error(e); process.exitCode=1 });''')


def test_plan_and_question_profile_mapping_preserve_confirmed_empty_and_zero():
    from app.server import PlanRequest, QuestionRequest, _profile_from_request
    from src.core.plan_finalization import persist_long_term_profile

    class Preferences:
        values = {}

        def save_preference(self, owner, key, value):
            self.values[owner, key] = value

        def save_injuries(self, owner, injuries):
            pass

    preferences = Preferences()
    for confirmed in (True, False):
        values = dict(training_years=0, available_equipment=[], equipment_confirmed=confirmed)
        for req in (PlanRequest(**values), QuestionRequest(question='怎么安排休息？', **values)):
            persist_long_term_profile(preferences, 'test', _profile_from_request(req).model_dump())
            restored = preferences.values['test', 'profile']
            assert {key: restored[key] for key in values} == values
