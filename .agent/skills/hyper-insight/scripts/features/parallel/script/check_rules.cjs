const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = ['balance_rules.js','timeline_assistant.js'].map(name => fs.readFileSync(path.join(__dirname,name),'utf8')).join('\n');
const directions = Object.fromEntries('S1 S2 S3 S4 S5 S6 M1 M2 M3'.split(' ').map(key => [key, []]));

function scan(events, {stages=[0,0], regions=[], domain='EP', members=[0,1], boxes=[]}={}) {
    const context = {
        data:{events,compute_regions:regions}, dock:{directions}, reportId:'test', analysisData:{report:'test',boxes},
        groupMap:new Map([['group',{domain, group_id:'group', members}]]),
        operatorDetails:{communication:{last0:{status:'matched',time:{'Wait Time(ms)':0.012}}}},
        q:() => ({options:[],querySelector:() => ({dataset:{}})}), stageOf:rank => stages[rank],
        recordFor:event => event.record, eventDomains:() => [domain], canonicalDomain:value => value
    };
    return vm.runInNewContext(source+'\nindexIssues(); Object.fromEntries(issueIndex);', context);
}

function compute(rank, start, end, name='TopK', shape='"4, 8"') {
    return {kind:'compute', rank, step:1, name, event_id:`${rank}:${start}`, _start:start, _end:end,
        _duration:end-start, record:{'Input Shapes':shape}};
}
for (const [name,key] of [['TopK','S4'],['Rotary','S5']]) {
    const first = compute(0,1,3,name);
    const second = compute(0,4,6,name);
    assert.equal(scan([first,{...second,record:null,input_shapes:[[4,8]]}])[key].length,2);
    assert.equal(scan([first,compute(0,4,6,name,'8,4')])[key].length,0);
    for (const shape of ['N/A','";;"',null,[],[-1,4],'?,4']) {
        assert.equal(scan([compute(0,1,3,name,shape),compute(0,4,6,name,shape)])[key].length,0);
    }
}
const scalar = [compute(0,1,3,'Arange',';;'),compute(0,5,7,'Arange',';;')];
for (const event of scalar) event.record['Output Shapes']='128';
assert.match(scan(scalar).S5[0].evidence,/输出形状/);
const pair = [compute(0,10,120),compute(1,10,70)];
assert.equal(scan(pair).M1.length,2);
for (const stages of [[0,1],[null,null],[-1,-1],['unknown','unknown']]) assert.equal(scan(pair,{stages}).M1.length,0);
assert.equal(scan([pair[0],compute(1,10,50,'TopK','8,4')]).M1.length,0);
assert.equal(scan([pair[0],{...pair[1],step:2}]).M1.length,0);

function call(rank, id, start) {
    return {kind:'communication',rank,step:1,name:'alltoall__'+id,group_id:'group',event_id:id+rank,
        ordinal:rank+100,_start:start,_end:start+5,_duration:5};
}
const firstCalls = [call(0,'first',0),call(1,'first',0)];
const lastCalls = [call(0,'last',140),call(1,'last',200)];
const sample = [...firstCalls,...pair,...lastCalls];
for (const domain of ['EP','DP','CP','TP']) {
    const result = scan(sample,{domain}).M2;
    assert.equal(result.filter(box => box.metric==='compute').length,2);
    assert.equal(result.filter(box => box.metric==='arrival').length,2);
    assert.match(result.find(box => box.metric==='compute' && box.rank===0).evidence,/50.0 μs.*等待 12.0 μs/);
    assert.match(result.find(box => box.rank===1).evidence,/等待未证实/);
}
assert.equal(scan(sample,{members:[0,1,2]}).M2.length,0);
assert.equal(scan([...sample,lastCalls[0]]).M2.length,0);
assert.equal(scan([...firstCalls,...pair,...lastCalls.slice(0,1),call(1,'other',220)]).M2.length,0);
assert.equal(scan([...sample,compute(1,15,60)]).M2.filter(box=>box.metric==='compute').length,2);
assert.equal(scan([...firstCalls,...lastCalls,compute(0,10,50),compute(1,10,50)]).M2.filter(box=>box.metric==='compute').length,0);
assert.match(scan(sample).M2.find(box => box.metric==='compute').evidence,/专家路由量未证实/);
const routed = firstCalls.map(event => ({...event,args:{routed_tokens:event.rank ? 100 : 200}}));
assert.match(scan([...routed,...pair,...lastCalls]).M2.find(box => box.metric==='compute').evidence,/路由 token/);
const regions = [0,1].map(rank => ({rank,step:1,phase:'f',micro:1,start_us:0,end_us:125,group_id:'group'}));
const pipeline = {domain:'PP',stages:[0,1],regions};
assert.equal(scan(pair,pipeline).M2.length,2);
for (const change of [{micro:2},{phase:'b'},{stage:0},{start_us:null}]) {
    assert.equal(scan(pair,{...pipeline,regions:[regions[0],{...regions[1],...change}]}).M2.length,0);
}
const annotation = {direction:'M1',refs:['0:10'],rank:0,kind:'compute',step:'1',start:10,end:120,reviewed:true};
assert.equal(scan(pair,{boxes:[annotation,{...annotation,control:true}]}).M1.length,4);
const dp = {domain:'DP',regions:regions.map(region => ({...region, group_id:`pipe${region.rank}`,valid_tokens:10+region.rank}))};
assert.equal(scan(pair,dp).M2.length,2);
assert.match(scan(pair,dp).M2[0].evidence,/数据副本.*有效 token/);
assert.equal(scan(pair,{...dp,stages:[0,1]}).M2.length,0);
for (const [domain,name] of [['TP','MatMul'],['CP','FlashAttention']]) {
    const specialized = scan([...firstCalls,...pair.map(event=>({...event,name})),...lastCalls],{domain});
    assert.match(specialized.M2.find(box=>box.metric==='compute').evidence,/首核输入形状/);
    const mismatched = scan([...firstCalls,{...pair[0],name},pair[1],...lastCalls],{domain});
    assert.match(mismatched.M2.find(box=>box.metric==='compute').evidence,/未对齐/);
}
const short = Array.from({length:8},(_,index)=>compute(0,index*2,index*2+1,'Mul'));
assert.equal(scan(short).S2.length,1);
assert.equal(scan(short.map((event,index)=>({...event,tid:index%2}))).S2.length,0);
assert.equal(scan(short.map((event,index)=>({...event,name:index?'Relu':'MatMul'}))).S1.length,1);
assert.equal(scan([{...pair[0],name:'NLLLoss',valid_rows:32,total_rows:32}]).S3.length,0);
assert.equal(scan([{...pair[0],name:'NLLLoss',valid_rows:7,total_rows:32}]).S3.length,1);
const representatives=vm.runInNewContext(source+'\npriorityRows', {dock:{directions},reportId:'',analysisData:{}});
const candidate=scan(pair).M1;
const matches = [...candidate,...candidate.map(box=>({...box,comparison:'other',impact:300})),annotation].map(box=>({box:box===annotation?{...box,imported:true}:box}));
assert.equal(representatives(matches).length,3);
assert.equal(representatives(matches).filter(row=>row.box.comparison==='other').length,2);
console.log('PASS: shape, stage, domain alignment, wait, routing, streams, mask, representative selection, source separation');
