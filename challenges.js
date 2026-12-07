// Each mission compares two fixed configurations. Both run through evaluate().
const missions = [
  { name:'Find the decode bottleneck', difficulty:'Beginner', topics:['time', 'ops'], question:'At batch 1, which limit sets the feed-forward time?',
    base:{batch:1}, change:{mem:100}, knob:'Raise HBM efficiency to 100%', choices:['Memory bandwidth','Matrix compute'],
    observe:r=>{const o=r.ops.find(op=>op.id==='ffn');return [o.tm*1000,o.tc*1000]}, labels:['Transfer time (ms)','Compute time (ms)'],
    answer:(a,b)=>a[0]>a[1]?0:1, why:'Each weight is read for one sequence. Transfer time exceeds compute time, so faster memory shortens the group.' },
  { name:'Find the prefill bottleneck', difficulty:'Beginner', topics:['phase', 'math'], question:'For prompt prefill, which limit sets the feed-forward time?',
    base:{phase:'prefill',batch:1}, change:{math:100}, knob:'Raise compute efficiency to 100%', choices:['Memory bandwidth','Matrix compute'],
    observe:r=>{const o=r.ops.find(op=>op.id==='ffn');return [o.tm*1000,o.tc*1000]}, labels:['Transfer time (ms)','Compute time (ms)'],
    answer:a=>a[0]>a[1]?0:1, why:'Thousands of prompt positions share the same weights. The longer of the two times determines the group runtime.' },
  { name:'Batch for weight reuse', difficulty:'Beginner', topics:['batch', 'roof'], question:'When decode batch grows from 1 to 16, what happens to feed-forward arithmetic intensity?',
    base:{batch:1}, change:{batch:16}, knob:'Set batch to 16', choices:['It rises','It falls'],
    observe:r=>{const o=r.ops.find(op=>op.id==='ffn');return [o.flops/o.bytes]}, labels:['Feed-forward FLOPs/byte'],
    answer:(a,b)=>b[0]>a[0]?0:1, why:'Sixteen sequences share a weight read. The useful arithmetic grows faster than the modeled memory traffic.' },
  { name:'Quantize the weights', difficulty:'Intermediate', topics:['quant', 'kv'], question:'With FP8 weights and the KV format held fixed, which resident allocation halves?',
    base:{}, change:{precision:'fp'}, knob:'Switch weights to FP8', choices:['Weights','KV cache'],
    observe:r=>[r.weightResident/1e9,r.kvResident/1e9], labels:['Weights (GB)','KV cache (GB)'],
    answer:(a,b)=>b[0]===a[0]/2?0:1, why:'FP8 uses one byte per weight and BF16 uses two. The KV element size has its own control.' },
  { name:'Budget the KV cache', difficulty:'Intermediate', topics:['kv', 'context'], question:'What happens to the resident KV cache when context grows from 4,096 to 8,192?',
    base:{}, change:{context:8192}, knob:'Double the context', choices:['It doubles','It quadruples'],
    observe:r=>[r.kvResident/1e9], labels:['KV cache (GB)'], answer:(a,b)=>b[0]===2*a[0]?0:1,
    why:'Each additional token adds one key and one value per KV head per layer. Resident cache bytes grow linearly with context.' },
  { name:'Fit the 70B model', difficulty:'Intermediate', topics:['memory', 'model'], question:'Can a single H100 SXM hold the 70B workload in BF16, even at batch 1?',
    base:{batch:1}, change:{model:'m70'}, knob:'Load the 70B model', choices:['It fits','It exceeds usable HBM'],
    observe:r=>[(r.weightResident+r.kvResident)/1e9,r.usable/1e9], labels:['Required (GB)','Usable (GB)'],
    answer:(a,b)=>b[0]<=b[1]?0:1, why:'The 70B weights alone exceed the usable HBM. Reducing batch only shrinks the KV cache.' },
  { name:'Scale under a power budget', difficulty:'Advanced', topics:['pue', 'capacity'], question:'With the same 10 MW budget, what falls when PUE rises from 1.2 to 1.5?',
    base:{}, change:{pue:1.5}, knob:'Set PUE to 1.5', choices:['Fleet throughput','Per-GPU throughput'],
    observe:r=>[r.facility,r.rate], labels:['Fleet output tokens/s','GPU output tokens/s'],
    answer:(a,b)=>b[0]<a[0]?0:1, why:'More facility power goes to overhead per replica. Fewer whole replicas fit while the work and time per GPU stay fixed.' }
];
const designMissions = [
  {name:'Serve twice the demand',difficulty:'Advanced',topics:['rate','time'],
    question:'Demand rises from 900 to 1,800 output tokens/s. Choose a decode batch that serves it on one H100 with at most 12 ms per step.',
    demand:1800, maxStepMs:12, maxReplicas:1, budgetW:900},
  {name:'Size the serving fleet',difficulty:'Expert',topics:['capacity','watts','time'],
    question:'Serve 10,000 output tokens/s within 4.5 kW of average facility draw and 14 ms per decode step. Choose batch and replica count.',
    demand:10000,maxStepMs:14,maxReplicas:8,budgetW:4500}
];
function assessDesign(mission,replicas,result) {
  if (!Number.isSafeInteger(replicas) || replicas < 1 || replicas > mission.maxReplicas) {
    throw new RangeError(`Choose a whole replica count from 1 to ${mission.maxReplicas}.`);
  }
  const rate = result.fits ? result.rate*replicas : null;
  const stepMs = result.fits ? result.time*1000 : null;
  const power = replicas*result.power;
  const failed = [];
  if (!result.fits) failed.push('resident weights and KV exceed usable memory');
  if (result.fits && rate<mission.demand) failed.push('fleet throughput is below demand');
  if (result.fits && stepMs>mission.maxStepMs) failed.push('the batch step exceeds the latency limit');
  if (power>mission.budgetW) failed.push('facility draw exceeds the power budget');
  const residentBytes = result.weightResident + result.kvResident;
  const margin = {
    memoryBytes: result.usable-residentBytes,
    rate: result.fits ? rate-mission.demand : null,
    stepMs: result.fits ? mission.maxStepMs-stepMs : null,
    power: mission.budgetW-power
  };
  return {rate,stepMs,power,residentBytes,usableBytes:result.usable,margin,failed};
}
if (typeof module !== 'undefined') module.exports = { missions, designMissions, assessDesign };
