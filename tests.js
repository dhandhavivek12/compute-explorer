const assert=require('node:assert/strict');const {evaluate:e,defaults:d}=require('./engine');let count=0;function test(name,f){f();console.log('PASS',name);count++}
test('baseline finite',()=>{let r=e(d);assert(r.fits&&r.rate>0&&r.ideal<=r.time)});
test('KV doubles with context',()=>assert.equal(e({...d,context:d.context*2}).kvResident,2*e(d).kvResident));
test('KV doubles with batch',()=>assert.equal(e({...d,batch:d.batch*2}).kvResident,2*e(d).kvResident));
test('70B BF16 exceeds H100',()=>assert.equal(e({...d,model:'m70'}).rate,null));
test('FP8 reduces weight storage',()=>assert.equal(e({...d,precision:'fp'}).weightResident,e(d).weightResident/2));
test('higher effective bandwidth cannot slow model',()=>assert(e({...d,mem:100}).rate>=e(d).rate));
test('higher effective compute cannot slow model',()=>assert(e({...d,math:100}).rate>=e(d).rate));
test('PUE changes energy, not GPU throughput',()=>{let r=e({...d,pue:1.5});assert.equal(r.rate,e(d).rate);assert(r.energy<e(d).energy)});
test('power assumption changes energy not speed',()=>{let r=e({...d,watts:500});assert.equal(r.rate,e(d).rate);assert(r.energy>e(d).energy)});
test('ideal equals estimate at full efficiencies',()=>{let r=e({...d,mem:100,math:100});assert.equal(r.ideal,r.time)});
test('prefill counts input tokens',()=>assert.equal(e({...d,phase:'prefill'}).kind,'input'));
test('invalid power rejected',()=>assert.throws(()=>e({...d,watts:1000})));
test('invalid zero batch rejected',()=>assert.throws(()=>e({...d,batch:0})));
test('manual energy identity',()=>{let r=e(d);assert.equal(r.energy,r.rate/r.power);assert.equal(r.facility,r.replicas*r.rate)});
test('manual baseline residency', () => {
  const r=e(d);
  assert.equal(r.params,8030261248);
  assert.equal(r.weightResident,16060522496);
  assert.equal(r.kvResident,8589934592);
  assert.equal(r.usable,72000000000);
});
test('manual three-token attention across two prompts', () => {
  // 2 prompts × (1+2+3) causal pairs × 4 FLOPs × 4,096 width × 32 layers
  const r=e({...d,batch:2,context:3,phase:'prefill'});
  assert.equal(r.ops.find(op=>op.id==='attention').flops,6291456);
  // Six positions; per layer 16,384 Q/output bytes + 8,192 K/V bytes each.
  assert.equal(r.ops.find(op=>op.id==='attention').bytes,4718592);
  assert.equal(r.ops.find(op=>op.id==='vocab').flops,2*2*4096*128256);
});
test('decode reads shared KV heads and appends one KV pair per sequence', () => {
  const r=e({...d,batch:1,context:3});
  assert.equal(r.ops.find(op=>op.id==='attention').flops,1572864);
  assert.equal(r.ops.find(op=>op.id==='attention').bytes,1048576);
});
test('attention stays BF16 under FP8 linear projections', () => {
  const r=e({...d,precision:'fp'});
  assert.equal(r.ops.find(op=>op.id==='attention').peak,989e12);
  assert.equal(r.ops.find(op=>op.id==='qkv').peak,1979e12);
});
test('non-finite values and missing catalog selections rejected', () => {
  for(const key of ['mem','math','watts','host','pue','mw','reserve','electricity','rental']) {
    for(const value of [NaN,Infinity,undefined])assert.throws(()=>e({...d,[key]:value}),/valid/);
  }
  for(const key of ['model','hw'])assert.throws(()=>e({...d,[key]:'unknown'}),/valid/);
});
test('power boundaries and whole replicas', () => {
  const r=e(d);
  assert.equal(r.server,750);assert.equal(r.power,900);
  assert.equal(r.replicas,11111);
  assert.equal(e({...d,mw:0.0008}).replicas,0);
  assert.equal(e({...d,model:'m70'}).replicas,0);
});
test('facility power admits exactly affordable replicas with decimal PUE', () => {
  const config={...d,pue:1.1,mw:0.0165};
  const r=e(config);
  const {sizeDecodeFleet}=require('./engine');
  const exact=sizeDecodeFleet(r,20*r.rate);
  assert.equal(exact.requiredReplicas,exact.affordableReplicas);
  assert.equal(exact.shortfall,0);
  assert.equal((exact.requiredWatts/1000).toFixed(2),'16.50');
  const above=sizeDecodeFleet(r,r.facility*(1+Number.EPSILON));
  assert.equal(above.requiredReplicas,21);
  assert(above.shortfall>0);
  assert.equal(r.replicas,20); // 16,500 W / (750 W × 1.1)
  assert.equal(e({...config,mw:0.016499999999999997}).replicas,19);
  assert.equal(e({...config,mw:0.016500000000000004}).replicas,20);
});
test('electricity and rental are independent alternatives', () => {
  const r=e(d),hours=1e6/r.rate/3600;
  const close=(a,b)=>assert(Math.abs(a-b)<1e-10);
  close(r.outputKwh,hours*0.9);
  close(r.outputJoules,900/r.rate);
  close(r.electricityCost,hours*0.9*0.12);
  close(r.rentalCost,hours*3);
  close(r.perKw,r.rate/0.9);
  assert.equal(e({...d,electricity:0}).rentalCost,r.rentalCost);
  assert.equal(e({...d,rental:0}).electricityCost,r.electricityCost);
});
test('infeasible and input-only workloads have no output economics', () => {
  for(const change of [{phase:'prefill'},{model:'m70'}]){
    const r=e({...d,...change});
    for(const key of ['outputJoules','outputKwh','electricityCost','rentalCost'])assert.equal(r[key],null);
  }
});
test('older scenarios inherit price assumptions', () => {
  const {electricity,rental,...old}=d;
  assert.equal(e(old).electricityCost,e(d).electricityCost);
  assert.equal(e(old).rentalCost,e(d).rentalCost);
});
test('catalog identifiers require string keys', () => {
  for (const change of [{hw:['h100']},{model:['m8']},{hw:'constructor'}]) assert.throws(()=>e({...d,...change}));
});
test('one position uses one causal pair in both phases', () => {
  const pre=e({...d,batch:1,context:1,phase:'prefill'});
  const dec=e({...d,batch:1,context:1,phase:'decode'});
  assert.equal(pre.ops.find(op=>op.id==='attention').flops,524288);
  assert.equal(dec.ops.find(op=>op.id==='attention').flops,524288);
  assert.equal(pre.kvResident,131072);
  assert.equal(dec.kvResident,131072);
});
test('operation traces and mission readings survive presentation order changes', () => {
  const {missions}=require('./challenges');
  for(const phase of ['prefill','decode']){
    const result=e({...d,phase});
    assert.deepEqual(result.ops.map(op=>op.id).sort(),['attention','ffn','output','qkv','vocab']);
    assert(result.ops.every(op=>op.flopFormula && op.byteFormula));
    const attention=result.ops.find(op=>op.id==='attention');
    assert(attention.byteFormula.includes(phase==='prefill'?'BS(S+1)/2':'P = BS'));
    const reordered={...result,ops:result.ops.slice().reverse()};
    for(const m of missions)assert.deepEqual(m.observe(result),m.observe(reordered));
  }
});
const {assessDesign,designMissions} = require('./challenges');
test('design assessor enforces replica domain directly', () => {
  for (const count of [0,-1,1.5,'1',NaN,Infinity,2]) {
    assert.throws(()=>assessDesign(designMissions[0],count,e(d)),RangeError);
  }
});
test('exact demand, time and power constraints are inclusive and have zero margins', () => {
  const mission=designMissions[1];
  const result={fits:true,rate:2000,time:0.014,power:900,weightResident:60,kvResident:12,usable:72};
  const trial=assessDesign(mission,5,result);
  assert.deepEqual(trial.failed,[]);
  assert.deepEqual(trial.margin,{memoryBytes:0,rate:0,stepMs:0,power:0});
  for (const [change,reason,metric] of [[{power:901},'power budget','power'],[{time:0.015},'latency limit','stepMs'],[{rate:1999},'below demand','rate']]) {
    const marginal=assessDesign(mission,5,{...result,...change});
    assert.equal(marginal.failed.length,1);
    assert(marginal.failed[0].includes(reason));
    assert(marginal.margin[metric]<0);
  }
  const infeasible=assessDesign(mission,5,{...result,fits:false,kvResident:13});
  assert.deepEqual(infeasible.margin,{memoryBytes:-1,rate:null,stepMs:null,power:0});
});
test('catalog capabilities use positive dense TFLOP/s for both selected and attention formats', () => {
  const {HW,supportsPrecision}=require('./engine');
  for(const [hw,spec] of Object.entries(HW)){
    for(const precision of ['bf','fp']){
      assert(supportsPrecision(spec,precision));
      for(const op of e({...d,hw,precision}).ops) {
        assert.equal(op.precision,op.id==='attention'?'bf':precision);
        assert.equal(op.peak,spec[op.precision]*1e12);
      }
    }
  }
  for(const missing of [undefined,0,-1,NaN,Infinity])assert.equal(supportsPrecision({fp:missing},'fp'),false);
  HW.fixture={...HW.h100,fp:undefined};
  try {
    assert(e({...d,hw:'fixture'}).fits);
    assert.throws(()=>e({...d,hw:'fixture',precision:'fp'}));
    HW.fixture={...HW.h100,bf:undefined};
    assert.throws(()=>e({...d,hw:'fixture',precision:'fp'}));
  } finally { delete HW.fixture; }
});
test('inverse fleet sizing rounds demand up and power budget down', () => {
  const {sizeDecodeFleet}=require('./engine');
  const r=e({...d,mw:0.0045});
  assert.deepEqual(sizeDecodeFleet(r,0),{requiredReplicas:0,requiredWatts:0,affordableReplicas:5,shortfall:0});
  assert.equal(sizeDecodeFleet(r,5*r.rate).requiredReplicas,5);
  const justOver=sizeDecodeFleet(r,5*r.rate+1);
  assert.equal(justOver.requiredReplicas,6);
  assert.equal(justOver.requiredWatts,5400);
  assert.equal(justOver.shortfall,1);
  assert.equal(sizeDecodeFleet(e({...d,mw:0.0008}),100).shortfall,100);
  assert.throws(()=>sizeDecodeFleet(r,-1));
  assert.throws(()=>sizeDecodeFleet(e({...d,phase:'prefill'}),100));
  assert.throws(()=>sizeDecodeFleet(e({...d,model:'m70'}),100));
});
test('inverse sizing agrees with advertised capacity at floating-point boundaries', () => {
  const {sizeDecodeFleet} = require('./engine');
  const r = e({...d,batch:32});
  const capacity = 7*r.rate;
  assert.equal(sizeDecodeFleet(r,capacity).requiredReplicas,7);
  assert.equal(sizeDecodeFleet(r,capacity+capacity*Number.EPSILON).requiredReplicas,8);
  assert.equal(sizeDecodeFleet(r,capacity-capacity*Number.EPSILON).requiredReplicas,7);
});
test('benchmark manifest uses published ITL as relative error denominator', () => {
  const {evidenceManifest, compareBenchmark} = require('./benchmarks');
  const {rows,sourceSha256,model,devices} = evidenceManifest();
  assert.equal(new Set(rows.map(row=>row.id)).size,rows.length);
  assert.equal(rows[0].id,'nim-1.8.0-llama31-8b-tp1-c1-h100-bf-in1000-out1000');
  for (const file of ['engine.js','benchmarks.js']) {
    const bytes = require('node:fs').readFileSync(require.resolve('./'+file));
    assert.equal(sourceSha256[file],require('node:crypto').createHash('sha256').update(bytes).digest('hex'));
  }
  assert.equal(model.kvHeads,8);
  assert.deepEqual(devices.map(h=>h.bandwidthTBps),[3.35,4.8]);
  assert.equal(rows.length,12);
  for (const row of rows) {
    assert.equal(row.signedRelativeErrorPct,100*(row.estimatedMs-row.measuredMs)/row.measuredMs);
  }
  assert.equal(rows[0].signedRelativeErrorPct.toFixed(2),'-7.13');
  assert.throws(()=>compareBenchmark({...rows[0],output:1},e,d),RangeError);
});
const {evaluateRequest,requestDefaults,evaluateStep,HW}=require('./engine');
const request=changes=>evaluateRequest({...requestDefaults,...changes});
function near(actual,expected) {
  assert(Math.abs(actual-expected)<=1e-10*Math.max(1,Math.abs(expected)),actual+' expected '+expected);
}
const tiny={L:2,d:8,f:12,h:4,kv:2,head:3,v:16};
test('independent rectangular projection, untied parameters, causal pairs and shared KV',()=>{
  const r=request({arch:tiny,batch:2,prompt:3,output:4});
  const p=r.prefill;
  assert.deepEqual(p.parameters,{embedding:128,vocabulary:128,query:192,key:96,value:96,output:192,mlp:576,normalization:40});
  assert.equal(p.params,1448);
  const ops=Object.fromEntries(p.ops.map(op=>[op.id,op]));
  // Six rows times 8 input features times (12+6+6) output features, in two layers.
  assert.equal(ops.qkv.flops,4608);
  assert.equal(ops.output.flops,2304);
  assert.equal(ops.attention.flops,1152);
  assert.equal(ops.ffn.flops,6912);
  assert.equal(ops.vocab.flops,512);
  assert.equal(p.kvResident,288);
  assert.equal(r.finalContext,6);
  assert.equal(r.finalCache,576);
});
test('book roofline example: H100 BF16 1e12 FLOPs at peak takes about 1.01 ms',()=>{
  const q=evaluateStep({...d,math:100}).ops[0];
  near(q.tc/q.flops*1e12*1000,1.0111223458038423);
  near(q.peak/(HW.h100.bw*1e12),989/3.35);
});
test('MHA GQA MQA change key/value parameters and cache, leaving query capacity fixed',()=>{
  const stages=[4,2,1].map(kv=>request({arch:{...tiny,kv}}).prefill);
  for(const field of ['kvResident']) {
    assert.equal(stages[0][field],2*stages[1][field]);
    assert.equal(stages[1][field],2*stages[2][field]);
  }
  assert.equal(stages[0].parameters.query,stages[2].parameters.query);
  assert.equal(stages[0].parameters.key,4*stages[2].parameters.key);
});
test('weight, linear compute and KV storage independently controlled',()=>{
  const base=request({}).prefill;
  const storage=request({weightPrecision:'fp'}).prefill;
  const compute=request({precision:'fp'}).prefill;
  assert.equal(storage.weightResident,base.weightResident/2);
  assert.equal(storage.ops[0].peak,base.ops[0].peak);
  assert.equal(compute.weightResident,base.weightResident);
  assert.equal(compute.ops[0].peak,1979e12);
  assert.equal(request({kvBytes:1}).prefill.kvResident,base.kvResident/2);
});
test('both roofs limit operations and dense-SKU peaks stay separate from assumed efficiency',()=>{
  const r=request({});
  for(const op of [...r.prefill.ops,...r.decode.ops]) assert(op.ideal<=Math.max(op.tc,op.tm));
  assert(r.prefill.ops.some(op=>op.tc>op.tm));
  assert(r.decode.ops.some(op=>op.tm>op.tc));
});
test('full request matches explicit step sums at growing contexts',()=>{
  for(const output of [1,2,17,213]){
    const c={...requestDefaults,prompt:17,output},r=evaluateRequest(c),p=r.performance;
    let sum=0;
    for(let i=1;i<output;i++) sum+=evaluateStep({...c,phase:'decode',context:c.prompt+i}).time;
    near(p.seconds,r.prefill.time+sum);
    near(p.decodeSeconds,sum);
    near(p.qps,c.batch/p.seconds);near(p.throughput,c.batch*output/p.seconds);
    if(output===1){assert.equal(p.tpot,null);assert.equal(p.generationRate,null);assert.equal(r.decode,null)}
    else {near(p.tpot,sum/(output-1));near(p.generationRate,1/p.tpot)}
  }
});
test('late decode OOM and prefill workspace OOM suppress all full-request performance',()=>{
  const c={batch:64,prompt:8,output:8192};
  assert(request({...c,output:1}).fits);
  const late=request(c);
  assert.equal(late.peakPhase,'decode');assert.equal(late.performance,null);
  const largePrompt=request({batch:64,prompt:7500,output:1,kvBytes:1});
  assert(largePrompt.prefill.weightResident+largePrompt.prefill.kvResident<largePrompt.prefill.usable);
  assert.equal(largePrompt.performance,null);
  assert.equal(largePrompt.peakPhase,'prefill');
});
test('request fits at the exact peak allocation and rejects the next byte',()=>{
  const m=request({reserve:0}).peakMemory;
  const reserve=(m.capacity-m.used)*100/m.capacity;
  assert.equal(request({reserve}).peakMemory.remaining,0);
  assert(request({reserve}).fits);
  const overflow=request({reserve:reserve+100/m.capacity});
  assert.equal(overflow.peakMemory.remaining,-1);
  assert.equal(overflow.performance,null);
});
test('request energy and prices include prompt even when only one token is generated',()=>{
  for(const output of [1,128]){
    const r=request({output}),p=r.performance;
    near(p.joules,900*p.seconds);near(p.tokensPerJoule,4*output/(900*p.seconds));
    near(p.tokensPerKwh,p.tokensPerJoule*3600000);
    near(p.kwhPerMillion,1e6/p.tokensPerKwh);
    near(p.electricityCost,p.kwhPerMillion*0.12);
    near(p.rentalCost,p.seconds/3600*3*1e6/(4*output));
  }
  const p=request({rental:0,electricity:0}).performance;
  assert.equal(p.rentalCost,0);assert.equal(p.electricityCost,0);
});
test('reject unsafe dimensions, invalid grouping, lengths and precision',()=>{
  for(const changes of [{arch:{kv:3}},{arch:{head:0}},{arch:{L:Infinity}},{prompt:0},{output:8193},{batch:257},{output:1.2},{weightPrecision:'int7'},{precision:'int7'},{math:Number.MIN_VALUE},{electricity:undefined},{arch:[]}])
    assert.throws(()=>request(changes));
  assert(request({arch:{head:512},prompt:131072,batch:256,output:8192}).performance===null);
});
test('phase attribution matches explicit resource limits across generated positions',()=>{
  for(const changes of [{},{prompt:7,output:1},{prompt:8000,output:97,math:1,mem:100}]){
    const c={...requestDefaults,...changes},r=evaluateRequest(c);
    const critical=step=>step.ops.reduce((sum,op)=>sum+(op.tc>op.tm?op.tc:op.tc===op.tm?op.tc/2:0),0);
    near(r.phaseWork.promptArithmetic,critical(r.prefill));
    let arithmetic=0;
    for(let n=1;n<c.output;n++) arithmetic+=critical(evaluateStep({...c,phase:'decode',context:c.prompt+n}));
    near(r.phaseWork.decodeArithmetic,arithmetic);
    assert(r.phaseWork.weightTransferSeconds<=r.performance.decodeSeconds);
  }
});
console.log(`${count} tests passed; not benchmark validation.`);
