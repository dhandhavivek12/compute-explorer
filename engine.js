/* Compute Explorer — uncalibrated analytical estimates. Decimal SI units. */
const HW={h100:{name:'NVIDIA H100 SXM',mem:80,bw:3.35,bf:989,fp:1979,max:700,source:'https://www.nvidia.com/en-us/data-center/h100/'},h200:{name:'NVIDIA H200 SXM',mem:141,bw:4.8,bf:989,fp:1979,max:700,source:'https://www.nvidia.com/en-us/data-center/h200/'},mi300:{name:'AMD MI300X OAM',mem:192,bw:5.3,bf:1307.4,fp:2614.9,max:750,source:'https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html'}};
const MODELS={m8:{name:'Dense 8B · GQA',L:32,d:4096,f:14336,h:32,kv:8,v:128256,maxContext:131072,source:'https://huggingface.co/meta-llama/Llama-3.1-8B'},m70:{name:'Dense 70B · GQA',L:80,d:8192,f:28672,h:64,kv:8,v:128256,maxContext:131072,source:'https://huggingface.co/meta-llama/Llama-3.1-70B'}};
// Each SKU supplies dense TFLOP/s under its supported format keys.
// Missing or nonpositive peaks cannot be used for that precision.
const formats = {
  bf: {name:'BF16', bytes:2},
  fp: {name:'FP8', bytes:1}
};
function supportsPrecision(hardware, precision) {
  return typeof precision==='string' && Object.hasOwn(formats,precision) &&
    Object.hasOwn(hardware,precision) && Number.isFinite(hardware[precision]) && hardware[precision]>0;
}
const defaults = {
  hw: 'h100', model: 'm8', phase: 'decode', precision: 'bf', kvBytes: 2,
  batch: 16, context: 4096, math: 65, mem: 75, watts: 600, host: 150,
  pue: 1.2, mw: 10, reserve: 10, electricity: 0.12, rental: 3
};

function cacheBytes(layers, batch, context, kvHeads, headWidth, elementBytes) {
  return 2 * layers * batch * context * kvHeads * headWidth * elementBytes;
}

function evaluateStep(input) {
  // Older saved scenarios predate the two optional price assumptions.
  const c = { electricity: defaults.electricity, rental: defaults.rental, ...input };
  const h = HW[c.hw];
  const numeric = ['math', 'mem', 'watts', 'host', 'pue', 'reserve', 'electricity', 'rental'];
  if (typeof c.hw !== 'string' || typeof c.model !== 'string' || !Object.hasOwn(HW, c.hw) || !Object.hasOwn(MODELS, c.model) ||
      (!supportsPrecision(h,c.precision) || !supportsPrecision(h,'bf')) || !['decode', 'prefill'].includes(c.phase) ||
      ![1, 2].includes(c.kvBytes) || !Number.isSafeInteger(c.batch) || c.batch < 1 ||
      !Number.isSafeInteger(c.context) || c.context < 1 || !numeric.every(key => Number.isFinite(c[key])) ||
      c.math <= 0 || c.math > 100 || c.mem <= 0 || c.mem > 100 || c.watts <= 0 || c.watts > h.max ||
      c.host < 0 || c.pue < 1 || c.reserve < 0 || c.reserve >= 100 ||
      c.electricity < 0 || c.rental < 0) throw Error('Enter a valid value in each configuration field.');

  const m = architecture(c);
  const weightPrecision = c.weightPrecision === undefined ? c.precision : c.weightPrecision;
  if (!supportsPrecision(h, weightPrecision)) throw Error('Choose a supported weight precision.');
  const { batch: B, context: S } = c;
  const { d: D, L, f: F, v: V, h: H } = m;
  const head = m.head, Q = H*head, K = m.kv*head, w = formats[weightPrecision].bytes;
  const prefill = c.phase === 'prefill', n = prefill ? B*S : B;
  const pairs = B * (prefill ? S*(S+1)/2 : S);
  const parameters = {embedding:D*V, vocabulary:D*V, query:L*D*Q, key:L*D*K, value:L*D*K,
    output:L*Q*D, mlp:3*L*D*F, normalization:(2*L+1)*D};
  const params = Object.values(parameters).reduce((sum, count) => sum+count, 0);
  const weightResident = params*w, kvResident = cacheBytes(L,B,S,m.kv,head,c.kvBytes);
  const peak = h[c.precision]*1e12, bw = h.bw*1e12;
  function op(id, name, shape, flopFormula, byteFormula, flops, bytes, precision = c.precision) {
    const p = h[precision]*1e12;
    const tc = flops/(p*c.math/100), tm = bytes/(bw*c.mem/100);
    return { id, name, shape, flopFormula, byteFormula, flops, bytes, precision, peak: p, tc, tm, ideal: Math.max(flops/p, bytes/bw) };
  }
  const a = 2;
  const ops = [
    op('qkv', 'Attention inputs (Q, K, V projections)', `[${n}, ${D}] × [${D}, ${Q+2*K}] · ${L} layers`,
      '2nL(DQ + 2DK)', 'L[(DQ + 2DK)w + n(D + Q + 2K)a]',
      2*n*(D*Q+2*D*K)*L, ((D*Q+2*D*K)*w+n*(D+Q+2*K)*a)*L),
    op('attention', 'Compare and combine tokens (attention)', `Q [${B}, ${H}, ${prefill?S:1}, ${head}] · K,V each [${B}, ${m.kv}, ${S}, ${head}] · ${L} layers`,
      '4QPL', prefill ? 'Ln[2Qa + 2K(a + k)], P = BS(S+1)/2' : 'L[2BSKk + 2BKk + 2nQa], P = BS',
      4*Q*pairs*L, (prefill ? n*(2*Q*a+2*K*(a+c.kvBytes)) :
        2*B*S*K*c.kvBytes+2*B*K*c.kvBytes+n*2*Q*a)*L, 'bf'),
    op('output', 'Combine attention heads (output projection)', `[${n}, ${Q}] × [${Q}, ${D}] · ${L} layers`,
      '2nQDL', 'L[QDw + n(Q+D)a]',
      2*n*Q*D*L, (Q*D*w+n*(Q+D)*a)*L),
    op('ffn', 'Feed-forward layers (SwiGLU)', `Gate and up [${n}, ${D}] × [${D}, ${F}] · down [${n}, ${F}] × [${F}, ${D}] · ${L} layers`,
      '6nDFL', 'L[3DFw + n(2D + 5F)a]',
      6*n*D*F*L, (3*D*F*w+n*(2*D+5*F)*a)*L),
    op('vocab', 'Score possible next tokens (vocabulary projection)', `[${B}, ${D}] × [${D}, ${V}]`,
      '2BDV', 'DVw + B(D + V)a',
      2*B*D*V, D*V*w+B*(D+V)*a)
  ];
  const sum = f => ops.reduce((total, group) => total + f(group), 0);
  const duration = o => Math.max(o.tc, o.tm);
  const time = sum(duration), ideal = sum(o => o.ideal), bytes = sum(o => o.bytes), flops = sum(o => o.flops);
  const usable = h.mem*1e9*(1-c.reserve/100), fits = weightResident+kvResident <= usable;
  const rate = fits ? n/time : null, server = c.watts+c.host, power = server*c.pue;
  const energy = fits ? rate/power : null;
  const outputJoules = fits && !prefill ? power/rate : null;
  const outputKwh = outputJoules === null ? null : outputJoules/3.6;
  const big = ops.reduce((x,y) => duration(x)>duration(y) ? x : y);
  return { h,m,ops,params,weightResident,kvResident,usable,fits,rate,server,power,parameters,
    time,ideal,flops,bytes,ai:flops/bytes,energy,peak,bw,
    kind:prefill?'input':'output',bottleneck:big.name+' · '+(big.tm>big.tc?'memory':'compute'),
    outputJoules,outputKwh,perKw:fits?1000*energy:null,
    electricityCost:outputKwh===null?null:outputKwh*c.electricity,
    rentalCost:outputJoules===null?null:c.rental*1e6/(3600*rate) };
}

const architectureLimits = {L:256, d:32768, f:131072, h:256, kv:256, head:512, v:262144};
function architecture(config) {
  const preset = MODELS[config.model];
  const model = {...preset, head:preset.d/preset.h};
  const custom = config.arch === undefined ? {} : config.arch;
  if (!custom || typeof custom !== 'object' || Array.isArray(custom) ||
      Object.keys(custom).some(key=>!Object.hasOwn(architectureLimits,key))) throw Error('Invalid architecture.');
  for (const [key, max] of Object.entries(architectureLimits)) {
    if (Object.hasOwn(custom,key)) model[key] = custom[key];
    if (!Number.isInteger(model[key]) || model[key]<1 || model[key]>max)
      throw Error('Architecture dimensions must be whole numbers within their displayed limits.');
  }
  if (model.h % model.kv !== 0) throw Error('Query heads must divide evenly into groups of key/value heads.');
  return model;
}
const requestDefaults = {
  hw:defaults.hw, model:defaults.model, precision:defaults.precision, weightPrecision:'bf', kvBytes:2,
  batch:4, prompt:512, output:128, math:defaults.math, mem:defaults.mem, reserve:defaults.reserve,
  watts:defaults.watts, host:defaults.host, pue:defaults.pue, electricity:defaults.electricity, rental:defaults.rental
};
function workspaceBytes(step, batch, positions) {
  const {d, f, h, head, kv, v} = step.m;
  // One unfused gated MLP or a streamed attention block, plus a residual.
  // Only the last position projects to vocabulary. Two-byte intermediates.
  return 2*batch*Math.max(positions*(d+2*f), positions*(d+(h+2*kv)*head), d+v);
}
function evaluateRequest(c) {
  for (const [key,limit] of [['batch',256],['prompt',131072],['output',8192]]) {
    if (!Number.isInteger(c[key]) || c[key]<1 || c[key]>limit)
      throw Error('Enter a whole '+key+' value between 1 and '+limit+'.');
  }
  const limits = {math:[1,100],mem:[1,100],watts:[1,HW[c.hw]?.max],host:[0,10000],
    pue:[1,5],reserve:[0,99],rental:[0,10000],electricity:[0,100]};
  for (const [key,[min,max]] of Object.entries(limits)) {
    if (!Number.isFinite(c[key]) || c[key]<min || c[key]>max) throw Error('Enter a valid '+key+' assumption.');
  }
  const steps = c.output-1;
  const prefill = evaluateStep({...c,phase:'prefill',context:c.prompt});
  const finalContext = c.prompt+steps;
  const decode = steps ? evaluateStep({...c,phase:'decode',context:finalContext}) : null;
  function memory(step, positions) {
    const weights = step.weightResident, cache = step.kvResident;
    const activations = workspaceBytes(step,c.batch,positions);
    const capacity = step.h.mem*1e9, reserve = capacity*c.reserve/100;
    const used = weights+cache+activations+reserve;
    return {weights,cache,activations,reserve,capacity,used,remaining:capacity-used};
  }
  const promptMemory = memory(prefill,c.prompt);
  const finalMemory = decode && memory(decode,1);
  const peakInDecode = finalMemory && finalMemory.used>promptMemory.used;
  const peakMemory = peakInDecode ? finalMemory : promptMemory;
  const fits = peakMemory.remaining>=0;
  const result = {fits,prefill,decode,finalContext,peakMemory,peakPhase:peakInDecode?'decode':'prefill',
    finalCache:(decode||prefill).kvResident, performance:null};
  if (!fits) return result;

  // Attribute each group's elapsed time to its limiting resource. Split exact ties.
  const arithmeticTime = (tc,tm) => tc>tm ? tc : tc===tm ? tc/2 : 0;
  const promptArithmetic = prefill.ops.reduce((sum,op)=>sum+arithmeticTime(op.tc,op.tm),0);
  let decodeArithmetic = 0, weightTransferSeconds = 0;
  let decodeSeconds = 0;
  if (steps) {
    // Only attention varies with context. Both of its candidate times are affine
    // in attended positions. Take the maximum at EACH step, including ridge crossings.
    const first = evaluateStep({...c,phase:'decode',context:c.prompt+1});
    const a = first.ops.find(op=>op.id==='attention'), z = decode.ops.find(op=>op.id==='attention');
    decodeSeconds = steps * first.ops.filter(op=>op.id!=='attention').reduce((t,op)=>t+Math.max(op.tc,op.tm),0);
    const counts=first.parameters;
    const matrixWeights={qkv:counts.query+counts.key+counts.value,output:counts.output,ffn:counts.mlp,vocab:counts.vocabulary};
    const bytesPerWeight=formats[c.weightPrecision ?? c.precision].bytes;
    for (const op of first.ops.filter(group=>group.id!=='attention')) {
      decodeArithmetic += steps*arithmeticTime(op.tc,op.tm);
      if (op.tm>op.tc) weightTransferSeconds += steps*matrixWeights[op.id]*bytesPerWeight/(first.bw*c.mem/100);
    }
    for (let i=0;i<steps;i++) {
      const fraction = steps===1 ? 0 : i/(steps-1);
      const tc=a.tc+(z.tc-a.tc)*fraction, tm=a.tm+(z.tm-a.tm)*fraction;
      decodeSeconds += Math.max(tc,tm);
      decodeArithmetic += arithmeticTime(tc,tm);
    }
  }
  const seconds = prefill.time+decodeSeconds, tokens = c.batch*c.output;
  const joules = prefill.power*seconds, perMillion = 1e6/tokens;
  result.phaseWork = {promptArithmetic,decodeArithmetic,weightTransferSeconds};
  result.performance = {seconds,decodeSeconds,ttft:prefill.time,tpot:steps ? decodeSeconds/steps : null,
    generationRate:steps ? steps/decodeSeconds : null,throughput:tokens/seconds,qps:c.batch/seconds,
    joules,tokensPerJoule:tokens/joules,tokensPerKwh:tokens/joules*3.6e6,
    kwhPerMillion:joules/3.6e6*perMillion,electricityCost:joules/3.6e6*c.electricity*perMillion,
    rentalCost:seconds/3600*c.rental*perMillion};
  return result;
}

// Node-only entry point
if (typeof module !== 'undefined') {
  const legacy = require('./legacy-fleet');
  module.exports = {HW,MODELS,defaults,formats,supportsPrecision,cacheBytes,architecture,architectureLimits,
    evaluateStep,evaluateRequest,requestDefaults,evaluate:input=>legacy.evaluate(input,evaluateStep),sizeDecodeFleet:legacy.sizeDecodeFleet};
}
