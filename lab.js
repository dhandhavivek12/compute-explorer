const $ = id => document.getElementById(id);
function fmt(n, digits=2) {
  if(n==null) return '—';
  if(n!==0 && Math.abs(n)<0.5*10**(-digits)) return n.toExponential(2);
  return n.toLocaleString('en-US',{maximumFractionDigits:digits});
}
const ms = seconds => seconds==null ? '—' : fmt(seconds*1000,seconds<0.001?4:2)+' ms';
function gb(bytes) {
  if (bytes>0 && bytes<1e6) return fmt(bytes)+' bytes';
  if (bytes>=1e6 && bytes<1e8) return fmt(bytes/1e6,2)+' MB';
  return fmt(bytes/1e9,3)+' GB';
}
const money = n => '$'+fmt(n,5);
const cell = (label,value) => '<div><small>'+label+'</small><b>'+value+'</b></div>';
const formatOptions = Object.entries(formats).map(([id,f])=>[id,f.name]);
const fields = {};
const explanations={
  batch:['Batch size',['One batch runs equal-length requests together on a single GPU.','A weight read can serve several requests. Each request still needs its own saved attention data.']],
  weightPrecision:['Weight storage',['Weights are the numbers learned by the model. BF16 stores two bytes per weight and FP8 stores one.','Changing storage changes memory use and transfer time. Arithmetic precision is a separate choice.']],
  mem:['Memory bandwidth efficiency',['Published bandwidth is a hardware ceiling. This setting is the share of that ceiling you expect to sustain.','Transfer time = estimated bytes moved ÷ effective bytes per second.']],
  context:['Cached context',['The prompt produces the first output. Each later step saves one more position.','Longest cached context = prompt tokens + answer tokens − 1 per request.']],
  rates:['Reading the rates',['Time per later token averages the intervals after the first output. One user’s streaming speed is its reciprocal.','Batch output divides all generated tokens by the complete batch duration, including reading the prompt.','Queries per second (QPS) divides completed requests by batch duration, assuming identical batches run back to back.']],
  baseline:['Published-limit estimate',['The calculator runs this same request with both arithmetic and memory bandwidth at 100% of the published dense ceilings.','Share of baseline speed = ideal modeled time ÷ current modeled time. Both use the same traffic and overlap assumptions.','The gain line tries doubling the batch, changing storage or arithmetic precision, narrowing the cache and switching GPUs. Gains compare batch throughput to one decimal place. Quality and kernel support can change with precision.']]
};
function infoButton(key) {
  return '<button type="button" class="info" data-explain="'+key+'" aria-haspopup="dialog" aria-label="Explain '+explanations[key][0]+'">ⓘ</button>';
}
document.addEventListener('click',event=>{
  const trigger=event.target.closest('[data-explain]');
  if(!trigger) return;
  const [title,items]=explanations[trigger.dataset.explain];
  $('helpTitle').textContent=title;
  $('helpItems').replaceChildren(...items.map(item=>{
    const li=document.createElement('li');li.textContent=item;return li;
  }));
  $('helpDialog').showModal();
});
function field(parent,id,label,hint,options) {
  const box=document.createElement('div');
  box.className='field';
  box.innerHTML='<div class="field-title"><label for="'+id+'">'+label+'</label>'+(Object.hasOwn(explanations,id)?infoButton(id):'')+'</div>';
  const select=Array.isArray(options[0]);
  const input=document.createElement(select?'select':'input');
  input.id=id;
  input.setAttribute('aria-describedby',id+'Hint');
  if(select) for(const [key,name] of options) input.add(new Option(name,key));
  else {
    input.type='number';
    [input.min,input.max,input.step]=options;
  }
  const help=document.createElement('small');
  help.className='hint'; help.id=id+'Hint'; help.textContent=hint;
  box.append(input,help);
  $(parent).append(box);
  fields[id]=input;
}
field('basics','hw','Graphics processor (GPU)','One accelerator, using the specifications for this variant.',Object.entries(HW).map(([id,h])=>[id,h.name]));
field('basics','model','Model preset','Choosing a preset restores its original dimensions.',Object.entries(MODELS).map(([id])=>[id,id==='m8'?'Llama 3.1 · 8B parameters':'Llama 3.1 · 70B parameters']));
field('workload','batch','Batch size · requests','Requests processed together can share a weight read.',[1,256,1]);
$('workload').insertAdjacentHTML('beforeend','<input id="batchSlider" type="range" min="1" max="256" value="4" aria-label="Adjust requests in the batch">');
$('batchSlider').oninput=event=>{fields.batch.value=$('batchSlider').value;change(event)};
$('workload').insertAdjacentHTML('beforeend','<div class="row" id="lengths"></div>');
field('lengths','prompt','Prompt · tokens','Input per request. A token is a piece of text.',[1,131072,1]);
field('lengths','output','Answer · tokens','Assumed answer length. Real answers vary, so pick a typical one.',[1,8192,1]);
$('workload').insertAdjacentHTML('beforeend','<p class="hint"><span id="contextReading"></span> '+infoButton('context')+'</p>');
$('basics').insertAdjacentHTML('beforeend','<details><summary>GPU specifications</summary><div id="spec"></div></details>');
const archNames={L:['Layers','Repeated Transformer blocks.'],d:['Model width','Features per token in the residual stream.'],f:['Feed-forward width (MLP)','Hidden features in the gated feed-forward layer.'],
  h:['Query heads','Parallel attention queries per layer.'],kv:['Key/value heads','Cache groups shared by query heads.'],head:['Head width','Features per attention head.'],v:['Vocabulary size','Number of distinct token IDs.']};
field('architecture','attention','Attention layout','Choose how query heads share keys and values.',[['mha','Multi-head (MHA)'],['gqa','Grouped-query (GQA)'],['mqa','Multi-query (MQA)']]);
for(const [id,[label,hint]] of Object.entries(archNames)) field('architecture',id,label,hint,[1,architectureLimits[id],1]);
$('architecture').insertAdjacentHTML('beforeend','<p id="modelSource" class="hint"></p><button id="restoreModel">Restore preset dimensions</button>');
$('restoreModel').onclick=change;
field('precisionSettings','weightPrecision','Weight storage','Bytes per trained parameter. FP8 uses one byte, BF16 uses two.',formatOptions);
field('precisionSettings','precision','Matrix compute precision','Selects the dense arithmetic ceiling. Attention uses BF16.',formatOptions);
field('precisionSettings','kvBytes','Key/value cache storage','Bytes per saved key or value element.',[[2,'2 bytes · 16-bit'],[1,'1 byte · 8-bit']]);
field('precisionSettings','math','Compute efficiency · %','Assumed fraction of the dense peak rate.',[1,100,'any']);
field('precisionSettings','mem','Memory bandwidth efficiency · %','Assumed fraction of peak data transfer speed.',[1,100,'any']);
field('precisionSettings','reserve','Runtime reserve · % of memory','Headroom for the allocator and other runtime buffers.',[0,99,'any']);
field('prices','watts','Operating GPU power · W','Assumed average draw during both phases.',[1,750,'any']);
$('wattsHint').insertAdjacentHTML('afterend','<small id="powerAdjustment" role="status"></small>');
fields.watts.setAttribute('aria-describedby','wattsHint powerAdjustment');
field('prices','host','Allocated server overhead · W','CPU, memory and other server power assigned to this GPU.',[0,10000,'any']);
field('prices','pue','Facility power multiplier (PUE)','Includes cooling and power delivery. A value of 1 adds no overhead.',[1,5,'any']);
field('prices','electricity','Electricity price · USD/kWh','Illustrative facility electricity tariff.',[0,100,'any']);
$('electricityHint').innerHTML='Starting value between the 2025 U.S. industrial (8.62¢) and commercial (13.41¢) averages from the <a href="https://www.eia.gov/EnergyExplained/electricity/prices-and-factors-affecting-prices.php">EIA</a>.';
field('prices','rental','All-in GPU rental · USD/hour','Hourly price for the single-GPU allocation, including electricity.',[0,10000,'any']);

let phase='decode', pinned=null, current=null;
function read() {
  const c={...requestDefaults,arch:{}};
  for(const [key,input] of Object.entries(fields)) {
    if(!input.value || !input.validity.valid) throw Error('Check '+input.labels[0].textContent+' ('+input.min+'–'+input.max+').');
    const v=input.type==='number'||key==='kvBytes' ? Number(input.value) : input.value;
    if(Object.hasOwn(archNames,key)) c.arch[key]=v;
    else if(key!=='attention') c[key]=v;
  }
  if($('attention').value==='gqa' && (c.arch.kv<=1 || c.arch.kv>=c.arch.h))
    throw Error('Grouped-query attention needs more than one key/value head and fewer key/value heads than query heads.');
  return c;
}
function setArch(model) {
  for(const key of Object.keys(archNames)) $(key).value=model[key];
  $('attention').value=model.kv===1?'mqa':model.kv===model.h?'mha':'gqa';
  $('kv').disabled=$('attention').value!=='gqa';
}
function apply(c) {
  $('powerAdjustment').textContent='';
  for(const key of Object.keys(fields)) if(Object.hasOwn(c,key)) $(key).value=c[key];
  $('watts').max=HW[c.hw].max;
  setArch(architecture(c));
}
function spec(c) {
  const h=HW[c.hw];
  $('wattsHint').textContent='Assumed average draw. Rated maximum '+h.max+' W.';
  $('spec').innerHTML='<p class="hint">'+h.mem+' GB high-bandwidth memory · '+h.bw+' TB/s peak bandwidth. Dense peaks of '+fmt(h.bf)+' BF16 and '+fmt(h.fp)+' FP8 trillion operations/s. Maximum rated power '+h.max+' W. Structured-sparsity rates are excluded.</p><a href="'+h.source+'">Official specifications ↗</a>';
  $('modelSource').innerHTML='Baseline dimensions from the <a href="'+MODELS[c.model].source+'">public model configuration</a>. Edited dimensions describe a hypothetical model.';
}
function bar(label,value,max,display,color) {
  const width=max>0?100*value/max:0;
  return '<div class="bar-label"><span>'+label+'</span><b>'+display+'</b></div><div class="compare-bar" aria-hidden="true"><i style="width:'+width+'%;background:'+color+'"></i></div>';
}
function track(items,total) {
  return '<div class="track" aria-hidden="true">'+items.map(([name,value,style])=>'<i class="sw-'+style+'" style="width:'+100*value/total+'%"></i>').join('')+'</div>';
}
function key(name,style) {return '<span class="key sw-'+style+'" aria-hidden="true"></span>'+name}
function memory(r) {
  const m=r.peakMemory;
  const items=[['Weights',m.weights,'weight'],['Key/value cache',m.cache,'cache'],['Live buffers',m.activations,'activation'],['Runtime reserve',m.reserve,'reserve'],['Free',Math.max(0,m.remaining),'free']];
  let chart=track(items,Math.max(m.used,m.capacity));
  if(m.used>m.capacity) {
    chart='<div class="capacity-chart" style="--capacity:'+100*m.capacity/m.used+'%">'+chart+'<small>'+gb(m.capacity)+' capacity</small></div>';
  }
  $('memory').innerHTML='<h2>What fits in memory?</h2><p><b>'+gb(m.used)+'</b> required of '+gb(m.capacity)+' at peak, while '+phaseName(r.peakPhase)+'.</p>'+
    chart+'<div class="memory-list">'+items.map(([n,v,s])=>'<span>'+key(n,s)+' '+gb(v)+'</span>').join('')+'</div>'+
    '<details><summary>Why memory changes</summary><p>Weights are shared by every request. Each cached position adds a key and a value for every layer, request and key/value head. Each new token reads the growing cache, so longer context can also slow the next token. Longer prompts need larger temporary buffers. The chart shows the phase with the largest combined footprint.</p><p>At the final cached position ('+fmt(r.finalContext)+' tokens per request), the cache occupies '+gb(r.finalCache)+'. The last generated token is returned without being fed back.</p></details>';
}
function contextNote(config,positions) {
  const limit=MODELS[config.model].maxContext;
  return positions>limit?'This exceeds the reference preset’s '+fmt(limit)+'-token context window. The estimate is hypothetical.':'';
}
function phaseName(phase) {
  return phase==='prefill'?'reading the prompt':'generating the answer';
}
function limitLabel(arithmetic, total) {
  if (Math.abs(2*arithmetic-total)<total*1e-10) return 'balanced arithmetic and transfer';
  return arithmetic>total/2?'limited by arithmetic':'limited by memory transfer';
}
function alternatives(c,r) {
  const options=[
    ['Batch '+c.batch+' → '+c.batch*2,'batch',c.batch*2],
    ['FP8 weight storage','weightPrecision','fp'],['FP8 arithmetic','precision','fp'],
    ['8-bit cache','kvBytes',1],...Object.entries(HW).map(([id,h])=>[h.name,'hw',id])
  ];
  const rows=[];
  for(const [label,key,next] of options) {
    if(c[key]===next || (key==='batch' && next>256) || (key==='hw' && c.watts>HW[next].max)) continue;
    const trial=evaluateRequest({...c,[key]:next});
    if(trial.fits) rows.push({key,label,ttft:trial.performance.ttft,gain:r.fits?100*(trial.performance.throughput/r.performance.throughput-1):null});
  }
  return rows;
}
// Compare at the displayed precision so equal tenth-percent gains share a rank.
function bestChange(rows,performance) {
  const best=Math.max(0,...rows.map(row=>Number(row.gain.toFixed(1))));
  if(!best) return 'None of the tested single changes improves batch throughput at this precision.';
  const winners=rows.filter(row=>Number(row.gain.toFixed(1))===best);
  const batch=winners.find(row=>row.key==='batch');
  const tradeoff=batch?' With the bigger batch, the first-token wait goes from '+ms(performance.ttft)+' to '+ms(batch.ttft)+'.':'';
  return 'Biggest batch throughput gain: '+winners.map(row=>row.label).join(' or ')+' (+'+best.toFixed(1)+'%).'+tradeoff;
}
function memoryWarning(c,r,rows) {
  const m=r.peakMemory;
  const reserveHelps=c.reserve>requestDefaults.reserve && evaluateRequest({...c,reserve:requestDefaults.reserve}).fits;
  const reserveAdvice=reserveHelps?'Lower the runtime reserve to '+requestDefaults.reserve+'%. ':'';
  const alternatives=rows.map(row=>row.label).join(' or ');
  let cause;
  if(m.weights>m.capacity) {
    cause='The model’s weights alone need '+gb(m.weights)+' and this GPU has '+gb(m.capacity)+'.';
  } else if(m.weights+m.reserve>m.capacity) {
    cause='The weights need '+gb(m.weights)+' and the runtime reserve needs '+gb(m.reserve)+' on a GPU with '+gb(m.capacity)+'.';
  } else {
    const minimum=evaluateRequest({...c,batch:1,prompt:1,output:1});
    if(minimum.fits) {
      const length=r.peakPhase==='prefill'?'prompt':'prompt or answer';
      const warning='This batch needs '+gb(-m.remaining)+' more than the GPU has while '+phaseName(r.peakPhase)+'. '+reserveAdvice+'Reduce the batch size, shorten the '+length+', or choose a GPU with more memory.';
      if(rows.length) return warning+' Tested changes that make this setup fit: '+alternatives+'.';
      return reserveHelps?warning:warning+' This setup does not fit; none of the tested single changes makes it fit.';
    }
    cause='Even one request with a one-token prompt and answer exceeds memory by '+gb(-minimum.peakMemory.remaining)+', including the cache, live buffers and runtime reserve.';
  }
  let advice=rows.length?'Try '+alternatives+', or a smaller model.':'Choose a smaller model or a GPU with more usable memory.';
  if(reserveHelps) advice=reserveAdvice.trimEnd()+(rows.length?' Other tested changes that fit: '+alternatives+'.':'');
  return cause+' Batch size and prompt length cannot fix that. '+advice+' A speed comparison requires a setup that fits.';
}

function latency(c,r,rows) {
  const p=r.performance;
  const note=contextNote(c,r.finalContext);
  const work=r.phaseWork, ideal=evaluateRequest({...c,math:100,mem:100}).performance;
  const userSpeed=p.generationRate===null?'Not applicable for a one-token answer':fmt(p.generationRate)+' tok/s';
  const mean=p.tpot===null?'Not applicable for a one-token answer':ms(p.tpot);
  const promptLimit=limitLabel(work.promptArithmetic,p.ttft);
  const generation=p.tpot===null?'':`<span>${key('Generating the answer','decode')} · ${ms(p.decodeSeconds)} for ${fmt(c.output-1)} later ${c.output===2?'token':'tokens'} · ${limitLabel(work.decodeArithmetic,p.decodeSeconds)}</span>`;
  const lesson=work.promptArithmetic>p.ttft/2 && work.weightTransferSeconds>p.decodeSeconds/2
    ? '<p class="lesson">Reading the prompt is limited by arithmetic, so a larger batch adds work. Generating the answer is limited by moving weights through memory once per step, shared across the batch.</p>' : '';
  $('latency').innerHTML=`<h2>Request timeline</h2><small>Mathematical estimates · Updates as you change settings · ${c.batch} ${c.batch===1?'request':'requests'} in one batch</small>
    ${note?'<p class="lesson">'+note+'</p>':''}
    <div class="hero-number">${fmt(p.seconds,p.seconds<0.01?5:3)} <span>seconds per request</span></div>
    ${track([['Prompt',p.ttft,'prompt'],['Answer',p.decodeSeconds,'decode']],p.seconds)}
    <div class="phase-key"><span>${key('Reading the prompt','prompt')} · ${ms(p.ttft)} to first token · ${promptLimit}</span>${generation}</div>
    <div class="tiles"><div><small>Time per later token</small><strong>${mean}</strong></div><div><small>One user’s streaming speed</small><strong>${userSpeed}</strong></div><div><small>Batch output, end to end</small><strong>${fmt(p.throughput)} tok/s</strong></div><div><small>Completed requests (QPS) ${infoButton('rates')}</small><strong>${fmt(p.qps,2)} /s</strong></div></div>
    ${lesson}<div class="insights"><p id="baseline">At the chip’s published limits (100% efficiency), this request would take ${fmt(ideal.seconds,ideal.seconds<0.01?5:3)} s. Your settings reach ${(100*ideal.seconds/p.seconds).toFixed(1)}% of that speed. ${infoButton('baseline')}</p><p id="bestChange">${bestChange(rows,p)}</p></div>`;
}
function energy(c,r) {
  const p=r.performance, power=r.prefill.power;
  $('economics').innerHTML='<h2>Energy and cost</h2><p>At <b>'+fmt(power)+' W</b> for the facility, the whole batch consumes <b>'+fmt(p.joules)+' joules</b>, including reading the prompt.</p>'+
    '<div class="readings">'+cell('Generated tokens / joule',fmt(p.tokensPerJoule,4))+cell('Generated tokens / kWh',fmt(p.tokensPerKwh,0))+cell('kWh / million outputs',fmt(p.kwhPerMillion,4))+'</div><h3>Cost per million generated tokens</h3>'+
    bar('Electricity only',p.electricityCost,Math.max(p.electricityCost,p.rentalCost),money(p.electricityCost),'var(--green)')+
    bar('All-in rental',p.rentalCost,Math.max(p.electricityCost,p.rentalCost),money(p.rentalCost),'var(--gold)')+
    '<details><summary>Follow the energy calculation</summary><p>('+fmt(c.watts)+' W GPU + '+fmt(c.host)+' W server allocation) × '+fmt(c.pue)+' PUE = '+fmt(power)+' facility watts. Multiply by the batch duration for joules. One kWh is 3.6 million joules.</p><p>Scale the batch electricity bill or its hourly rental charge to one million output tokens. These are two ways to price the same run. Adding them would count electricity twice. Changing the assumed operating watts changes only energy accounting in this model.</p></details>';
}
function roofline(c,step,op) {
  const peak=op.peak/1e12, bw=step.bw/1e12, effectivePeak=peak*c.math/100, effectiveBw=bw*c.mem/100;
  const intensity=op.flops/op.bytes, rate=op.flops/Math.max(op.tc,op.tm)/1e12;
  const ridge=effectivePeak/effectiveBw, ceiling=Math.min(peak,bw*intensity);
  const low=Math.floor(Math.log10(Math.min(1,intensity,ridge,peak/bw)));
  const high=Math.ceil(Math.log10(Math.max(1000,intensity,ridge,peak/bw)));
  const ymin=Math.floor(Math.log10(Math.min(effectiveBw*10**low,rate,1)));
  const ymax=Math.ceil(Math.log10(peak));
  const chartWidth=window.matchMedia('(max-width:650px)').matches?355:495;
  const right=chartWidth-28;
  const x=n=>62+(right-62)*(Math.log10(n)-low)/(high-low);
  const y=n=>166-145*(Math.log10(n)-ymin)/(ymax-ymin);
  function line(p,b) {
    return 'M62 '+y(b*10**low)+' L'+x(p/b)+' '+y(p)+' H'+right;
  }
  let ticks='';
  for(let i=low;i<=high;i++) ticks+='<text x="'+x(10**i)+'" y="184" text-anchor="middle">'+fmt(10**i,4)+'</text>';
  for(let i=ymin;i<=ymax;i++) ticks+='<path d="M62 '+y(10**i)+' H'+right+'" stroke="#d4dbd6"/><text x="57" y="'+(y(10**i)+4)+'" text-anchor="end">'+fmt(10**i,5)+'</text>';
  $('roof').innerHTML='<svg viewBox="0 0 '+chartWidth+' 211" class="chart" role="img" aria-label="Roofline chart for '+op.name+' on logarithmic axes"><g font-size="11" fill="#405551">'+ticks+'</g><path d="M62 20 V166 H'+right+'" fill="none" stroke="#66857a"/><path d="'+line(peak,bw)+'" fill="none" stroke="#146557" stroke-width="3"/><path d="'+line(effectivePeak,effectiveBw)+'" fill="none" stroke="#8b5d29" stroke-width="2" stroke-dasharray="6 4"/><circle cx="'+x(intensity)+'" cy="'+y(rate)+'" r="5" fill="#99421f" stroke="white" stroke-width="2"/><g fill="#304641" font-size="12"><text x="'+(right+62)/2+'" y="205" text-anchor="middle">Arithmetic intensity · FLOPs per byte</text><text transform="translate(13 90) rotate(-90)" text-anchor="middle">TFLOP/s</text></g></svg>';
  $('roofReading').innerHTML='<p class="sub">The solid roof is the dense hardware limit. The dashed roof uses your efficiencies. The dot marks this operation at '+fmt(intensity)+' FLOPs/byte and '+fmt(rate)+' trillion operations/s. The theoretical ceiling here is '+fmt(ceiling)+' TFLOP/s. The ridge moves from '+fmt(peak/bw)+' to '+fmt(ridge)+' FLOPs/byte under the assumed efficiencies.</p>';
}
function inspect(c,r) {
  const inspectingDecode=phase==='decode' && r.decode;
  const step=inspectingDecode?r.decode:r.prefill;
  $('decode').disabled=!r.decode;
  $('decode').setAttribute('aria-pressed',String(Boolean(inspectingDecode)));
  $('prefill').setAttribute('aria-pressed',String(!inspectingDecode));
  const select=$('roofOperation');
  if(!select.options.length) {
    for(const group of step.ops) select.add(new Option(group.name,group.id));
    select.value='ffn';
  }
  const op=step.ops.find(group=>group.id===select.value), max=Math.max(op.tc,op.tm);
  const largest=step.ops.reduce((a,b)=>Math.max(a.tc,a.tm)>=Math.max(b.tc,b.tm)?a:b);
  $('timings').innerHTML='<p class="sub">The largest contributor in this phase is <b>'+largest.name+'</b> at '+ms(Math.max(largest.tc,largest.tm))+' of '+ms(step.time)+'. '+(inspectingDecode?'This is the final token interval. The timeline averages all '+fmt(c.output-1)+' later intervals.':'')+'</p>'+bar('Arithmetic',op.tc,max,ms(op.tc),'var(--green)')+bar('Memory transfer',op.tm,max,ms(op.tm),'var(--gold)')+
    '<p><b>'+ (op.tm>op.tc?'Moving data takes longer.':op.tc>op.tm?'Arithmetic takes longer.':'Both times are equal.')+'</b> With overlap, this group contributes '+ms(max)+' to the '+(inspectingDecode?'final step of generating the answer':'work of reading the prompt')+'.</p>';
  roofline(c,step,op);
  $('opDetails').innerHTML='<p><b>'+op.name+'</b> · '+op.shape+'</p><p>'+fmt(op.flops)+' floating-point operations · '+fmt(op.bytes)+' bytes transferred. FLOPs = '+op.flopFormula+'. Bytes = '+op.byteFormula+'.</p><p class="hint">D = model width, Q = combined query width, K = combined key width, F = MLP width, V = vocabulary, L = layers, n = positions processed, B = batch, S = attended length, P = causal pairs, w/a/k = bytes per weight, activation and cache element.</p><h3>Model parameters</h3><p>'+fmt(step.params)+' total. Separate embedding and vocabulary weights, three SwiGLU matrices, two RMS normalization scales per layer and a final scale. Biases are omitted.</p><div class="readings">'+Object.entries(step.parameters).map(([name,value])=>cell(name,fmt(value))).join('')+'</div>';
}
function comparison(c,r) {
  $('swap').disabled=!pinned;
  if(pinned) {
    const a=evaluateRequest(pinned);
    const rows=[['Peak memory',gb(a.peakMemory.used),gb(r.peakMemory.used)],['Batch output · tok/s',fmt(a.performance?.throughput),fmt(r.performance?.throughput)],['Prompt to first token',ms(a.performance?.ttft),ms(r.performance?.ttft)],['Time per later token',ms(a.performance?.tpot),ms(r.performance?.tpot)],['Request · seconds',fmt(a.performance?.seconds,4),fmt(r.performance?.seconds,4)],['Electricity · USD/million',fmt(a.performance?.electricityCost,5),fmt(r.performance?.electricityCost,5)]];
    $('comparison').innerHTML='<table><thead><tr><th>Metric</th><th>Pinned</th><th>Current</th></tr></thead><tbody>'+rows.map(([n,x,y])=>'<tr><th>'+n+'</th><td>'+x+'</td><td>'+y+'</td></tr>').join('')+'</tbody></table>';
  } else $('comparison').textContent='Pin a baseline to compare it with your next change.';
  const batches=[...new Set([1,c.batch,Math.min(256,c.batch*2)])].sort((a,b)=>a-b);
  $('sweep').innerHTML='<table><thead><tr><th>Requests</th><th>Output tok/s</th><th>Mean interval</th></tr></thead><tbody>'+batches.map(batch=>{
    const p=evaluateRequest({...c,batch}).performance;
    return '<tr><th>'+batch+'</th><td>'+(p?fmt(p.throughput):'Exceeds memory')+'</td><td>'+ms(p?.tpot)+'</td></tr>';
  }).join('')+'</tbody></table>';
}
function draw() {
  if(fields.batch.validity.valid && fields.batch.value) $('batchSlider').value=fields.batch.value;
  const openCards=['memory','economics'].filter(id=>$(id).querySelector('details[open]'));
  const lengthsValid=[fields.prompt,fields.output].every(input=>input.value && input.validity.valid);
  const positions=fields.prompt.valueAsNumber+fields.output.valueAsNumber-1;
  const context=lengthsValid?contextNote({model:fields.model.value},positions):'';
  $('contextReading').textContent=lengthsValid?['Longest cached context: '+fmt(positions)+(positions===1?' token':' tokens'),context].filter(Boolean).join('. '):'Cached context unavailable';
  spec({hw:$('hw').value,model:$('model').value});
  let c,r;
  try { c=read(); r=evaluateRequest(c); }
  catch(error) {
    current=null;
    $('invalid').textContent=error.message;
    $('invalid').hidden=false;
    for(const id of ['latency','memory','performance','economics']) $(id).hidden=true;
    $('comparison').textContent='Correct the inputs to compare configurations.';
    $('sweep').textContent=''; $('pin').disabled=true; $('swap').disabled=true;
    $('status').textContent='Invalid configuration.'; $('mobileResult').textContent=error.message; return;
  }
  const baseline=architecture({model:c.model});
  const modified=Object.keys(archNames).some(key=>baseline[key]!==c.arch[key]);
  $('modelHint').textContent=modified?'Custom dimensions are active. Choose a preset to restore its dimensions.':'Edit the model’s dimensions under Model architecture below.';
  current=c;
  $('pin').disabled=false;
  $('invalid').hidden=r.fits;
  const rows=alternatives(c,r);
  if(!r.fits) $('invalid').textContent=memoryWarning(c,r,rows);
  $('status').textContent=r.fits?'Estimates updated. Batch fits in memory.':'Batch exceeds GPU memory.';
  $('mobileResult').textContent=r.fits?fmt(r.performance.seconds,3)+' s per request · '+gb(r.peakMemory.used)+' peak':$('invalid').textContent;
  $('memory').hidden=false; memory(r);
  for(const id of ['latency','performance','economics']) $(id).hidden=!r.fits;
  if(r.fits) {latency(c,r,rows); inspect(c,r); energy(c,r);}
  for(const id of openCards) $(id).querySelector('details').open=true;
  comparison(c,r);
}
function importConfig(value) {
  const saved=JSON.parse(value);
  if(!saved || typeof saved!=='object' || Array.isArray(saved)) throw Error('Expected a scenario object.');
  const legacy=!Object.hasOwn(saved,'prompt') && Object.hasOwn(saved,'context');
  const allowed=new Set([...Object.keys(legacy?defaults:requestDefaults),'arch']);
  if(Object.keys(saved).some(key=>!allowed.has(key))) throw Error('Unknown scenario field.');
  for(const key of ['model','hw','batch','precision','kvBytes']) if(!Object.hasOwn(saved,key)) throw Error('Missing '+key+'.');
  const c={...requestDefaults};
  for(const key of [...Object.keys(requestDefaults),'arch']) if(Object.hasOwn(saved,key)) c[key]=saved[key];
  if(legacy) {
    if(!['decode','prefill'].includes(saved.phase) || !Number.isSafeInteger(saved.context) || saved.context<1)
      throw Error('Legacy settings require a phase and a positive context.');
    const replayDecode=saved.phase==='decode' && saved.context>1;
    c.prompt=replayDecode?saved.context-1:saved.context;
    c.output=replayDecode?2:1;
    c.weightPrecision=c.precision;
  }
  else if(!Object.hasOwn(saved,'prompt')||!Object.hasOwn(saved,'output')) throw Error('Missing request lengths.');
  if(c.arch && Object.keys(c.arch).some(k=>!Object.hasOwn(archNames,k))) throw Error('Unknown architecture dimension.');
  evaluateRequest(c);
  const arch=architecture(c);
  for(const [key,input] of Object.entries(fields)) {
    if(input.type!=='number') continue;
    const n=Object.hasOwn(archNames,key)?arch[key]:c[key];
    const max=key==='watts'?HW[c.hw].max:Number(input.max);
    if(!Number.isFinite(n)||n<Number(input.min)||n>max) throw Error('Value outside controls: '+key);
  }
  return {c,legacyPhase:legacy?saved.phase:null};
}
$('basics').insertAdjacentHTML('afterbegin','<p id="mobileSummary"><span id="mobileResult"></span> <a href="#result">View results ↓</a></p>');
function change(event) {
  const id=event.target.id;
  $('powerAdjustment').textContent='';
  if(id==='model'||id==='restoreModel') setArch(architecture({model:fields.model.value}));
  if(id==='hw') {
    fields.watts.max=HW[fields.hw.value].max;
    if(fields.watts.valueAsNumber>Number(fields.watts.max)) {
      fields.watts.value=fields.watts.max;
      $('powerAdjustment').textContent='GPU power lowered to '+fields.watts.max+' W, the rated maximum for this GPU.';
    }
  }
  if(id==='h'||id==='attention') {
    const layout=fields.attention.value, heads=fields.h.valueAsNumber;
    fields.kv.disabled=layout!=='gqa';
    if(layout==='mqa') fields.kv.value=1;
    else if(layout==='mha') fields.kv.value=fields.h.value;
    else if(id==='attention' && fields.h.value && fields.h.validity.valid) {
      let group=Math.floor(heads/2);
      while(group>1 && heads%group) group--;
      fields.kv.value=Math.max(2,group);
    }
  }
  draw();
}
for(const input of Object.values(fields)) input.addEventListener(input.tagName==='SELECT'?'change':'input',change);
$('roofOperation').onchange=draw;
for(const id of ['prefill','decode']) $(id).onclick=()=>{phase=id;draw()};
$('pin').onclick=()=>{
  pinned=current;
  $('viewComparison').hidden=false;
  $('pin').textContent='Update pinned settings';
  draw();
};
$('viewComparison').onclick=()=>{
  $('compareSettings').open=true;
  $('compareSettings').querySelector('summary').focus();
};
$('swap').onclick=()=>{const next=pinned;pinned=current;apply(next);draw()};
$('reset').onclick=()=>{apply(requestDefaults);phase='decode';$('roofOperation').value='ffn';draw()};
$('save').onclick=()=>{
  if(!current) {$('saveStatus').textContent='Correct the inputs before exporting.';return;}
  $('scenario').value=JSON.stringify(current,null,2);$('scenario').select();
  $('saveStatus').textContent='Settings selected. Copy to save.';
};
$('load').onclick=()=>{
  try {
    const {c,legacyPhase}=importConfig($('scenario').value);
    if(legacyPhase) phase=legacyPhase;
    apply(c);draw();
    const description=c.output===2?'The final step of generating the answer uses the saved context.':
      legacyPhase==='decode'?'A context of one permits a prompt-only replay.':'The prompt phase reproduces the saved context.';
    $('saveStatus').textContent=legacyPhase?'Legacy settings loaded. '+description:'Settings loaded.';
  }
  catch(error){$('saveStatus').textContent='Could not load settings. '+error.message;}
};
for(const [i,b] of benchmarkCases.entries()) $('bench').add(new Option((b.hw==='h100'?'H100 80 GB':'H200 141 GB')+' (variant not stated) · '+formats[b.precision].name+' · '+b.prompt+' in / '+b.output+' out',i));
function benchmark() {
  const b=benchmarkCases[Number($('bench').value)], estimate=compareBenchmark(b,evaluateStep,defaults);
  $('benchReading').textContent='Published mean interval '+fmt(b.measuredMs)+' ms. Analytical estimate '+fmt(estimate.estimatedMs,3)+' ms ('+fmt(estimate.signedRelativeErrorPct,2)+'%). Board variants and runtime details are incomplete. The BF16 H100/H200 ranking reverses between model and measurement.';
}
$('bench').onchange=benchmark;
window.matchMedia('(max-width:650px)').addEventListener('change',draw);
apply(requestDefaults);draw();benchmark();
