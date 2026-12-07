// Controls and saved scenarios specify decimal SI quantities. Resolve near-integer
// power budgets using those decimals so one rounding error cannot add or drop a GPU.
function affordableReplicas(config, facilityWatts) {
  const ratio = config.mw*1e6/facilityWatts;
  if (!Number.isSafeInteger(Math.round(ratio)) ||
      Math.abs(ratio-Math.round(ratio)) > 4*Number.EPSILON*ratio) return Math.floor(ratio);
  function decimal(value) {
    const [digits, exponent='0'] = String(value).split('e');
    const [whole, fraction=''] = digits.split('.');
    const scale = fraction.length-Number(exponent);
    return {n:BigInt(whole+fraction)*10n**BigInt(Math.max(0,-scale)), d:10n**BigInt(Math.max(0,scale))};
  }
  const gpu = decimal(config.watts), host = decimal(config.host);
  const pue = decimal(config.pue), budget = decimal(config.mw);
  const serverNumerator = gpu.n*host.d + host.n*gpu.d;
  return Number((budget.n*1000000n*gpu.d*host.d*pue.d)/(budget.d*serverNumerator*pue.n));
}

// Full-load, independent single-GPU decode replicas. Budgeted capacity comes from evaluate().
function sizeDecodeFleet(result, demand) {
  if (!Number.isFinite(demand) || demand<0) throw Error('Enter a nonnegative demand.');
  if (!result.fits || result.kind!=='output') throw Error('Sizing requires a feasible decode scenario.');
  // At an exact fleet capacity the quotient can round just above its integer.
  // Compare in tokens/s, the same boundary used to report fleet throughput.
  const wholeReplicas = Math.floor(demand/result.rate);
  const requiredReplicas = wholeReplicas*result.rate < demand ? wholeReplicas+1 : wholeReplicas;
  return {
    requiredReplicas,
    requiredWatts: requiredReplicas*result.power,
    affordableReplicas: result.replicas,
    shortfall: Math.max(0,demand-result.facility)
  };
}


function evaluate(input, evaluateStep) {
  const result = evaluateStep(input);
  if (!Number.isFinite(input.mw) || input.mw <= 0) throw Error('Enter a valid facility budget.');
  const powerSlots = affordableReplicas(input, result.power);
  const replicas = result.fits ? powerSlots : 0;
  return {...result, powerSlots, replicas, facility:result.fits ? replicas*result.rate : null};
}
module.exports = {evaluate, sizeDecodeFleet};
