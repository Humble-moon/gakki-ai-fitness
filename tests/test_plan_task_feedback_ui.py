"""用 Node 执行页面原函数，覆盖停止等待、迟到回调和调整写入失败。"""
import json
from pathlib import Path
import re
import subprocess


HTML = Path('app/static/index.html').read_text()


def function_source(name):
    return re.search(rf'^(?:async )?function {name}\(.*?^}}', HTML, re.M | re.S)[0]


def run_js(body, *names):
    script = '\n'.join(map(function_source, names)) + '\n' + body
    result = subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def test_stopping_wait_discards_draft_not_input_and_is_not_a_health_warning():
    got = run_js('''
const activeRequests={}, nodes=new Map(), reactions=[], states=[];
const document={getElementById(id){if(!nodes.has(id))nodes.set(id,{value:'每周三天',content:'',replaceChildren(){this.content=''},scrollIntoView(){}});return nodes.get(id)}};
const window={setTimeout,clearTimeout},globalSessionId='demo',athleteKey='demo';
const activateTab=()=>{},showProgress=()=>{},validateProfileFields=()=>'',getProfile=()=>({});
const setRequestState=(...args)=>states.push(args.slice(0,3)),coachReact=(...args)=>reactions.push(args);
async function streamFrom(){document.getElementById('plan-result').content='未核准草稿';throw new DOMException('cancel','AbortError')}
generatePlan().then(()=>console.log(JSON.stringify([document.getElementById('plan-result').content,document.getElementById('plan-query').value,states.at(-1)[1],reactions.some(r=>r[2]==='blocked')])));
''', 'generatePlan')
    assert got == ['', '每周三天', 'cancelled', False]


def test_failed_save_keeps_retry_and_sends_current_identity():
    got = run_js('''
const currentAdviceId='demo',athleteKey='synthetic',btn={hidden:false},notes=[];let sent;
const document={querySelectorAll:()=>[{dataset:{itemId:'one'}}],getElementById:()=>btn};
const showError=(id,s)=>notes.push(s),showStatus=(id,s)=>notes.push(s),setBusy=()=>{};
const fetch=async(url,o)=>{sent=JSON.parse(o.body);return {ok:true,json:async()=>({persisted:false,save_status:'not_saved',retryable:true,note:'暂未保存'})}};
applyAdvice().then(()=>console.log(JSON.stringify([btn.hidden,sent.athlete_key,notes.includes('暂未保存')])));
''', 'applyAdvice')
    assert got == [False, 'synthetic', True]


def test_plan_explains_training_inputs_without_claiming_adoption():
    got = run_js('''
const out=[];
function el(tag, cls, text=''){return {hidden:false,appendChild(child){if(text)out.push(text);text='';return child},setAttribute(){},addEventListener(){},get text(){return text}}}
const container={appendChild(node){if(node.text)out.push(node.text)}};
const create=el;
el=(...args)=>{if(args[2])out.push(args[2]);return create(...args)};
renderPlanExplanation(container,{training_reference:{
  history_status:'included', history:{weeks:8,sessions:2,completion_pct:75},
  adjustments_status:'unavailable', adjustments:[]
}});
console.log(JSON.stringify(out.join(' ')));
''', 'renderPlanExplanation')
    assert '本次参考' in got and '2 次训练' in got
    assert '没能读取已确认的调整' in got
    assert '不代表每条都已写进计划' in got

