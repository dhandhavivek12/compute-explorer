// Run with Node 18+ and a local Chromium browser. Set CHROME_BIN on other platforms.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { spawn } = require('node:child_process');
const { once } = require('node:events');

const bin = process.env.CHROME_BIN || (fs.existsSync('/usr/bin/chromium') ? '/usr/bin/chromium' : '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'compute-explorer-browser-'));
const browser = spawn(bin, ['--headless', '--disable-background-networking', '--no-first-run',
  '--disable-sync', '--remote-debugging-pipe', '--user-data-dir='+profile], {stdio:['ignore','ignore','inherit','pipe','pipe']});
const exit = once(browser,'exit');
let serial = 0, buffer = '';
const pending = new Map(), errors = [];
let artifactUrl, localServer;
browser.stdio[4].setEncoding('utf8').on('data', chunk => {
  buffer += chunk;
  let end;
  while ((end = buffer.indexOf('\0')) >= 0) {
    const msg = JSON.parse(buffer.slice(0,end));
    buffer = buffer.slice(end+1);
    if (msg.method==='Network.requestWillBeSent' && msg.params.request.url!==artifactUrl && /^https?:/.test(msg.params.request.url)) errors.push('External runtime request: '+msg.params.request.url);
    if (msg.method==='Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails.text);
    if (pending.has(msg.id)) {
      pending.get(msg.id)(msg);
      pending.delete(msg.id);
    }
  }
});
function send(method, params={}, sessionId) {
  const id = ++serial;
  return new Promise((resolve,reject) => {
    pending.set(id, msg=>msg.error?reject(Error(msg.error.message)):resolve(msg.result));
    browser.stdio[3].write(JSON.stringify({id,method,params,sessionId})+'\0', err=>{if(err)reject(err)});
  });
}
async function checkPage() {
  const el=id=>document.getElementById(id);
  const check=(value,label)=>{if(!value)throw Error(label)};
  const set=(id,v)=>{
    const node=el(id);node.value=v;
    node.dispatchEvent(new Event(node.tagName==='SELECT'?'change':'input',{bubbles:true}));
  };
  const text=id=>el(id).textContent;
  check(text('latency').includes('seconds per request'),'baseline timeline');
  check(text('memory').includes('Live buffers'),'memory composition');
  for(const id of ['hw','model','attention','kvBytes','weightPrecision','precision','math','pue','watts','host','rental']) check(el(id).labels.length,'named '+id);
  const ids=[...document.querySelectorAll('[id]')].map(n=>n.id);
  check(new Set(ids).size===ids.length,'unique control identifiers');
  set('batchSlider',7);check(el('batch').value==='7','workload slider');
  set('batch',4);check(el('batchSlider').value==='4','numeric batch keeps slider aligned');
  check(!el('performance').open && !el('method').open,'details start collapsed');
  check(!/\b(prefill|decode|TTFT|TPOT|SwiGLU|FLOPs|roofline)\b/i.test(document.body.innerText),'plain first view');
  check(text('baseline').includes('0.611 s') && text('baseline').includes('74.5%'),'published-limit baseline');
  check(text('bestChange').includes('Batch 4 → 8 or FP8 weight storage (+86.0%)'),'rounded gain tie');
  check(text('latency').includes('limited by arithmetic') && text('latency').includes('limited by memory transfer'),'both phase labels');
  check(text('contextReading')==='Longest cached context: 639 tokens','cached context');
  check(text('bestChange').includes('45.53 ms to 90.64 ms'),'batch throughput tradeoff');
  check(text('latency').includes('Mathematical estimates'),'estimate label');
  check(!el('memory').querySelector('.capacity-chart'),'fitting chart keeps its original scale');
  check(!el('pin').closest('details') && el('pin').getBoundingClientRect().height>0 && el('viewComparison').hidden,'pin is discoverable with disclosures closed');
  check(text('bench').includes('variant not stated') && !text('bench').includes('SXM'),'benchmark variants');
  const baseline=text('latency');
  el('pin').click();set('batch',8);check(text('latency')!==baseline && text('comparison').includes('Pinned'),'compare');
  check(text('baseline').includes('74.0%'),'consistent baseline precision');
  el('viewComparison').click();
  check(el('compareSettings').open && document.activeElement===el('compareSettings').querySelector('summary'),'comparison shortcut opens the pinned results');
  el('compareSettings').open=false;
  check(text('comparison').includes('45.53 ms') && text('comparison').includes('90.64 ms') && text('comparison').includes('Time per later token'),'pinned first and later tokens');
  el('swap').click();check(text('latency')===baseline,'swap round trip');
  el('save').click();const saved=el('scenario').value;
  set('model','m70');check(!el('invalid').hidden && el('latency').hidden && el('economics').hidden && el('performance').hidden,'OOM');
  check(text('invalid').includes('weights alone need 141.107 GB') && text('invalid').includes('FP8 weight storage'),'weights cannot fit');
  const chart=el('memory').querySelector('.capacity-chart');
  const marker=getComputedStyle(chart,'::before');
  const position=parseFloat(marker.left)/chart.getBoundingClientRect().width;
  check(chart.textContent.includes('80 GB capacity') && Math.abs(position-0.5332)<0.001 && marker.backgroundImage!=='none','overflow threshold and warning fill');
  check(!text('invalid').includes('Lower the runtime reserve'),'default reserve guidance unchanged');
  set('weightPrecision','fp');check(!el('latency').hidden && el('invalid').hidden,'weight storage recovers');
  set('weightPrecision','bf');
  set('hw','mi300');check(text('spec').includes('5.3') && !el('latency').hidden,'larger SKU');
  set('watts',750);check(!text('powerAdjustment'),'manual power edit');
  set('hw','h100');
  check(el('watts').value==='700' && text('powerAdjustment')==='GPU power lowered to 700 W, the rated maximum for this GPU.','GPU power clamp is explained');
  set('hw','h200');check(text('spec').includes('141 GB') && !text('powerAdjustment'),'GPU switch without clamping');
  set('hw','mi300');set('watts',750);set('hw','h100');set('batchSlider',8);
  check(!text('powerAdjustment'),'next workload edit clears the power adjustment');
  el('scenario').value=saved;el('load').click();check(text('latency')===baseline,'replay');
  el('scenario').value='{"hw":"bad"}';el('load').click();check(text('saveStatus').includes('Could not load') && text('latency')===baseline,'invalid replay keeps last scenario');
  el('scenario').value=JSON.stringify(defaults);el('load').click();
  check(el('output').value==='2' && el('prompt').value==='4095' && el('decode').getAttribute('aria-pressed')==='true','legacy final-step replay');
  set('output',1);check(el('decode').disabled && text('latency').includes('Not applicable for a one-token answer') && !text('latency').includes('— tok/s'),'one-token request');
  el('reset').click();
  set('output',2);check(text('latency').includes('for 1 later token ·'),'singular later token');
  set('output',1);
  check(text('bestChange').includes('FP8 arithmetic') && !text('bestChange').includes('bigger batch'),'non-batch winner has no batch tradeoff');
  el('reset').click();
  set('batch',64);set('output',8192);
  check(text('invalid').includes('more than the GPU has while generating the answer') && !text('invalid').includes('weights alone'),'generation OOM guidance');
  el('reset').click();
  for(const [key,v] of Object.entries({L:16,d:2048,f:4096,h:16,kv:4,head:80,v:65536})) set(key,v);
  set('attention','mqa');check(el('kv').value==='1' && el('kv').disabled,'MQA');
  set('attention','mha');check(el('kv').value==='16','MHA');
  set('attention','gqa');set('kv',3);check(!el('invalid').hidden && el('memory').hidden,'bad groups suppress stale values');
  set('kv',4);check(el('invalid').hidden,'group recovery');
  for(const id of ['weightPrecision','precision']) set(id,'fp');
  set('kvBytes',1);set('prompt',24);set('output',12);
  el('prefill').click();
  for(const option of el('roofOperation').options) {
    set('roofOperation',option.value);
    check(text('opDetails').includes(option.text) && el('roof').querySelector('svg'),'operation shape and roof');
  }
  el('decode').click();check(el('decode').getAttribute('aria-pressed')==='true','decode inspection');
  for(const [id,value] of Object.entries({reserve:12,math:75,mem:80,watts:550,host:100,pue:1.1,electricity:0,rental:0}))set(id,value);
  check(text('economics').includes('715 W') && text('economics').includes('$0'),'costs and power');
  set('output','');check(!el('invalid').hidden && el('economics').hidden,'empty input');
  set('output',2);check(el('invalid').hidden,'field recovery');
  for(const option of el('bench').options){set('bench',option.value);check(text('benchReading').includes('Published mean interval'),'benchmark')}
  el('reset').click();
  set('reserve',99);
  check(text('invalid').includes('Lower the runtime reserve to 10%.') && !text('invalid').includes('smaller model'),'99% reserve offers a feasible fix');
  set('reserve',10);check(el('invalid').hidden,'lowering reserve restores the original request');
  set('batch',1);set('prompt',1);set('output',1);set('reserve',79.924);
  check(text('invalid').includes('Even one request') && !text('invalid').includes('Reduce the batch'),'irreducible buffers in OOM guidance');
  check(/Lower the runtime reserve to 10%.*FP8 weight storage/.test(text('invalid')),'lower reserve comes before other working remedies');
  set('reserve',10);
  set('batch',1);set('prompt',131072);set('output',2);
  check(text('contextReading').includes('131,073') && !el('latency').hidden,'context stress case is runnable in the estimator');
  check(text('contextReading').includes('hypothetical'),'over-window estimate is labeled');
  set('output',1);
  check(!text('contextReading').includes('hypothetical'),'last supported cached position');
  for(const [key,v] of Object.entries({h:1,L:1,d:1,f:1,head:1,v:1}))set(key,v);
  set('attention','mqa');set('prompt',1);
  const renderedSeconds=el('latency').querySelector('.hero-number').textContent.trim().split(' ')[0];
  check(Number(renderedSeconds)>0 && Number(el('economics').querySelector('.bar-label b').textContent.slice(1))>0,'small positive estimates stay positive');
  el('save').click();
  const tiny=el('scenario').value;
  for(const invalid of ['{','[]',JSON.stringify({...JSON.parse(tiny),batch:-1}),
    JSON.stringify({...JSON.parse(tiny),arch:{...JSON.parse(tiny).arch,h:7,kv:4}})]) {
    el('scenario').value=invalid;el('load').click();
    check(text('saveStatus').includes('Could not load') && el('h').value==='1','invalid replay is atomic');
  }
  set('h',257);set('attention','gqa');
  check(!el('invalid').hidden && el('latency').hidden,'invalid head count during layout change');
  el('reset').click();
}
async function run() {
  const browserVersion = await send('Browser.getVersion');
  console.log('Browser '+browserVersion.product);
  const {targetId}=await send('Target.createTarget',{url:'about:blank'});
  const {sessionId}=await send('Target.attachToTarget',{targetId,flatten:true});
  const call=(method,params)=>send(method,params,sessionId);
  await call('Network.enable');
  await call('Runtime.enable');
  const navigation=await call('Page.navigate',{url:pathToFileURL(path.join(__dirname,'index.html')).href});
  if(navigation.errorText==='net::ERR_BLOCKED_BY_ADMINISTRATOR') {
    // Managed browsers can restrict file navigation. Serve only the built HTML
    // on loopback, then take the page offline before exercising its controls.
    localServer=require('node:http').createServer((req,res)=>{
      if(req.url!=='/index.html') {res.writeHead(404);res.end();return;}
      res.setHeader('Content-Type','text/html; charset=utf-8');
      res.end(fs.readFileSync(path.join(__dirname,'index.html')));
    });
    localServer.listen(0,'127.0.0.1'); await once(localServer,'listening');
    artifactUrl='http://127.0.0.1:'+localServer.address().port+'/index.html';
    const hosted=await call('Page.navigate',{url:artifactUrl});
    if(hosted.errorText)throw Error('Opening local artifact: '+hosted.errorText);
    console.log('Testing the standalone HTML on loopback; managed browser restricts file navigation.');
  } else if(navigation.errorText) throw Error('Opening offline artifact: '+navigation.errorText);
  async function evaluate(expression) {
    const result=await call('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});
    if(result.exceptionDetails)throw Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
    return result.result.value;
  }
  for(let i=0;i<100;i++) {
    if(await evaluate("document.readyState==='complete' && !!document.querySelector('#latency .hero-number')"))break;
    await new Promise(resolve=>setTimeout(resolve,50));
  }
  await call('Network.emulateNetworkConditions',{offline:true,latency:0,downloadThroughput:0,uploadThroughput:0});
  await evaluate('('+checkPage.toString()+')()');
  const notice=await evaluate("document.querySelector('.license-text').textContent");
  if(notice!==fs.readFileSync(path.join(__dirname,'LICENSE'),'utf8')) throw Error('standalone MIT notice');
  async function key(key,code,virtualKey) {
    for(const type of ['keyDown','keyUp']) await call('Input.dispatchKeyEvent',{type,key,code,windowsVirtualKeyCode:virtualKey,text:type==='keyDown'&&key==='Enter'?'\r':''});
  }
  await evaluate("document.getElementById('batch').focus()");
  await key('ArrowUp','ArrowUp',38);
  if(!await evaluate("document.getElementById('batch').value==='5'"))throw Error('keyboard batch change');
  await evaluate("document.getElementById('reset').click()");
  await evaluate("document.querySelector('[data-explain=batch]').focus()");
  await key('Enter','Enter',13);
  if(!await evaluate("document.getElementById('helpDialog').open"))throw Error('keyboard help open');
  await key('Escape','Escape',27);
  if(!await evaluate("!document.getElementById('helpDialog').open && document.activeElement.dataset.explain==='batch'"))throw Error('help focus return');
  await evaluate("document.querySelector('#method summary').focus()");
  await key('Enter','Enter',13);
  if(!await evaluate("document.getElementById('method').open"))throw Error('keyboard disclosure');
  await evaluate("document.getElementById('method').open=false");
  for(const width of [320,375,768,1280]) {
    await call('Emulation.setDeviceMetricsOverride',{width,height:900,deviceScaleFactor:1,mobile:width<500});
    if([375,1280].includes(width)) {
      // Use real pointer input on the rendered page and verify help is reachable on touch.
      const mobile=width===375;
      await call('Emulation.setTouchEmulationEnabled',{enabled:mobile,maxTouchPoints:1});
      async function activate(selector) {
        const point=await evaluate(`(() => {const button=document.querySelector(${JSON.stringify(selector)});button.scrollIntoView({block:'center',behavior:'instant'});const r=button.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()`);
        if(mobile) {
          await call('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[point]});
          await call('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]});
        } else {
          for(const type of ['mousePressed','mouseReleased']) await call('Input.dispatchMouseEvent',{...point,type,button:'left',clickCount:1});
        }
      }
      await activate('[data-explain=batch]');
      if(!await evaluate("document.getElementById('helpDialog').open"))throw Error('pointer help at '+width);
      await activate('#helpDialog button');
      await activate('#performance > summary');
      if(!await evaluate("document.getElementById('performance').open"))throw Error('pointer inspector at '+width);
      await activate('#prefill');
      if(!await evaluate("document.getElementById('prefill').getAttribute('aria-pressed')==='true'"))throw Error('pointer phase change at '+width);
      await activate('#decode');
      await call('Emulation.setTouchEmulationEnabled',{enabled:false});
    }
    if(width<500) {
      await evaluate("$('model').value='m70';$('model').dispatchEvent(new Event('change'))");
      const overflowFits=await evaluate(`(() => {
        const chart=document.querySelector('.capacity-chart');
        const label=chart.querySelector('small').getBoundingClientRect();
        const bar=chart.getBoundingClientRect();
        return label.left>=bar.left-1 && label.right<=bar.right+1 &&
          document.documentElement.scrollWidth<=document.documentElement.clientWidth;
      })()`);
      if(!overflowFits) throw Error('memory capacity marker overflows at '+width);
      await evaluate(`(() => {
        const saved={...requestDefaults,arch:{L:1,d:1,f:1,h:1,kv:1,head:1,v:1},batch:256,prompt:1,output:2};
        $('scenario').value=JSON.stringify(saved);$('load').click();$('pin').click();
        document.querySelectorAll('details').forEach(d=>d.open=true);
      })()`);
      if(!await evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth"))throw Error('large comparison values overflow phone viewport at '+width);
      await evaluate("document.getElementById('reset').click();document.getElementById('pin').click()");
    }
    for(const expanded of [false,true]) {
      await evaluate('document.querySelectorAll("details").forEach(d=>d.open='+expanded+')');
      if(!await evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth"))throw Error('page overflow at '+width);
    }
    await evaluate("document.querySelectorAll('details').forEach(d=>d.open=false)");
    if(process.env.AUDIT_SCREENSHOT_DIR && [375,1280].includes(width)) {
      const dir=process.env.AUDIT_SCREENSHOT_DIR;
      fs.mkdirSync(dir,{recursive:true});
      for(const section of ['top','result','performance']){
        await evaluate("document.activeElement.blur()");
        if(section==='performance')await evaluate("document.getElementById('performance').open=true;document.getElementById('roofDetails').open=true");
        await evaluate(section==='top'?'window.scrollTo({top:0,behavior:"instant"})':'document.getElementById("'+section+'").scrollIntoView({behavior:"instant"})');
        await evaluate("new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))");
        const {data}=await call('Page.captureScreenshot',{format:'png'});
        fs.writeFileSync(path.join(dir,section+'-'+width+'.png'),Buffer.from(data,'base64'));
      }
    }
  }
  if(errors.length)throw Error(errors.join('\n'));
  console.log('PASS offline Chrome controls, full requests, architecture, charts, comparisons, replay, pricing and responsive widths.');
}
const timeout=setTimeout(()=>browser.kill('SIGKILL'),30000);
Promise.race([run(),exit.then(([code])=>{throw Error('Browser exited early: '+code)})])
  .catch(error=>{console.error(error);process.exitCode=1})
  .finally(async()=>{clearTimeout(timeout);localServer?.close();browser.kill();await exit;fs.rmSync(profile,{recursive:true,force:true,maxRetries:10,retryDelay:100})});
