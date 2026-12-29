// Test the inspector component using a synthetic in-memory episode only.
// Run with Node 22 and jsdom 26.1.0. Input is the pristine template on stdin.
'use strict';
const fs = require('node:fs');
const assert = require('node:assert/strict');
const {JSDOM, VirtualConsole} = require('jsdom');
const template = fs.readFileSync(0, 'utf8');
const frame = (k, missing = false) => ({
  k, pose: [0, 0.3, k/10], images: missing ? {robot0_eye_in_hand:'QQ=='} :
      {agentview:'Qg==', robot0_eye_in_hand:'QQ=='}
});
const call = (id, a, b, tool, decision, parent=null) => ({
  id, parent, tool, a, b, goal: 'agent', args: {x: 1}, facts:{}, out: {v:id}, decision, status:'success'
});
const payload = '<img src=x onerror=alert(1)>';
const scene = {
  label: 'Sample A', request:payload, profile:'robot_rgbd', source:'archive',
  group:'A', digest:'a'.repeat(64), member:'sample.rua', published:false, steps:3,
  calls:[call(1,0,0,'plan',1),call(2,0,2,'carry',2),call(3,1,2,'move_to_pose',2,2),call(4,2,3,'release',3)],
  controllers:[{start_step:1,end_step:2,phase:'action',stop:'ok'}],
  actions:[0,1,2].map(n=>[0,0,0,0,0,0,n/5]),
  frames:[0,1,2,3].map(k=>frame(k)), roots:[0,1,3], index:{owners:[1,1,2]}
};
const noCamera = {
  ...scene,label:'Sample B',group:'B', source:'pilot', success:false, withheld:true,
  calls:[call(1,0,0,'defer',1)],controllers:[],steps:0,actions:[],frames:[frame(0,true)],
  roots:[0],index:{owners:[]}
};
const summary = {scale:[],screen:'summary',audit:[],checks:8,teams:[{seconds:1,team:1}],
  extra:'extra', chain:'paired', order:'f'.repeat(64)};
const errors=[];
const logs = new VirtualConsole();
logs.on('jsdomError',e=>errors.push(e.message));
const dom = new JSDOM(template.replace('__DOCUMENT__',JSON.stringify({cases:[scene,noCamera],summary})
  .replace(/</g,'\\u003c')),{
    runScripts:'dangerously',virtualConsole:logs,beforeParse(win){
      win.HTMLDialogElement.prototype.showModal=function(){this.open=true};
      win.HTMLDialogElement.prototype.close=function(){this.open=false};
    }
});
const w=dom.window;
const get=id=>w.document.getElementById(id);
const click=id=>get(id).click();
const pick=(id, value)=>{get(id).value=value;get(id).dispatchEvent(new w.Event('change'))};
assert.deepEqual(errors,[]);
assert.equal(get('request').textContent,payload);
assert.equal(get('request').querySelector('img'),null);
assert.equal(get('steps').children.length,3);
assert.equal(get('after').disabled,true);
assert.equal(get('name').textContent,scene.label);
assert.equal(get('fixed').hidden,false);
click('next');
assert.match(get('current').textContent,/carry/);
assert.match(get('actionrange').textContent,/2 × 7/);
assert.equal(get('vector').children.length,7);
assert.equal(get('childrows').children.length,2);
get('childrows').lastElementChild.click();
assert.match(get('current').textContent,/move_to_pose/);
assert.match(get('counter').textContent,/1 \/ 3/);
click('after');
assert.match(get('counter').textContent,/2 \/ 3/);
assert.equal(get('vector').children.length,1);
click('before');
get('scrub').value='2';
get('scrub').dispatchEvent(new w.Event('input'));
assert.match(get('current').textContent,/release/);
click('nextframe');
assert.equal(get('nextframe').disabled,true);
click('prevframe');
click('play');
click('play');
pick('filter','1');
assert.equal(get('chooser').options.length,1);
assert.equal(get('name').textContent,noCamera.label);
assert.equal(get('fixed').hasAttribute('src'),false);
assert.equal(get('fixed').hidden,true);
assert.equal(get('wrist').hidden,false);
assert.equal(get('play').disabled,true);
assert.equal(get('next').disabled,true);
assert.match(get('state').textContent,/拒绝/);
pick('filter','*');pick('chooser','1');pick('chooser','0');
assert.equal(get('name').textContent,scene.label);
assert.equal(get('fixed').hidden,false);
click('report');
assert.ok(get('audit').open);
assert.match(get('reportbody').textContent,/summary/);
click('close');
assert.ok(!get('audit').open);
assert.deepEqual(errors,[]);
w.close();
console.log('inspector component OK');
