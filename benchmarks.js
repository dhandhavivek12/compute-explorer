// NVIDIA NIM 1.8.0, Llama 3.1 8B Instruct, one concurrent request, TP1.
// Source and comparison boundaries are recorded in SOURCES.md.
const benchmarkCases = [
  {hw:'h100', precision:'bf', prompt:1000, output:1000, measuredMs:6.52},
  {hw:'h200', precision:'bf', prompt:1000, output:1000, measuredMs:7.11},
  {hw:'h100', precision:'fp', prompt:200, output:200, measuredMs:4.63},
  {hw:'h100', precision:'fp', prompt:500, output:2000, measuredMs:4.56},
  {hw:'h100', precision:'fp', prompt:1000, output:1000, measuredMs:4.53},
  {hw:'h100', precision:'fp', prompt:5000, output:500, measuredMs:4.62},
  {hw:'h100', precision:'fp', prompt:20000, output:2000, measuredMs:5.06},
  {hw:'h200', precision:'fp', prompt:200, output:200, measuredMs:4.35},
  {hw:'h200', precision:'fp', prompt:500, output:2000, measuredMs:4.25},
  {hw:'h200', precision:'fp', prompt:1000, output:1000, measuredMs:4.24},
  {hw:'h200', precision:'fp', prompt:5000, output:500, measuredMs:4.36},
  {hw:'h200', precision:'fp', prompt:20000, output:2000, measuredMs:4.65}
];

const benchmarkSettings = {phase:'decode', model:'m8', batch:1, kvBytes:2, math:65, mem:75, reserve:10};

function compareBenchmark(row, evaluateStep, baseline) {
  if (!Number.isInteger(row.output) || row.output < 2 || !(row.measuredMs > 0) || !Number.isFinite(row.measuredMs)) {
    throw RangeError('ITL comparison requires multiple output tokens and a finite positive measurement');
  }
  const config = {...baseline, ...benchmarkSettings, hw:row.hw, precision:row.precision};
  let seconds = 0;
  for (let generated = 1; generated < row.output; generated++) {
    const step = evaluateStep({...config, context:row.prompt+generated});
    if (!step.fits) throw Error('Benchmark workload exceeds usable memory');
    seconds += step.time;
  }
  const estimatedMs = 1000*seconds/(row.output-1);
  const differenceMs = estimatedMs-row.measuredMs;
  return {estimatedMs, differenceMs, signedRelativeErrorPct:100*differenceMs/row.measuredMs};
}

// Node-only entry point
if (typeof module !== 'undefined') {
  function evidenceManifest() {
    const {evaluate, defaults, MODELS, HW} = require('./engine');
    const {readFileSync} = require('node:fs');
    const {createHash} = require('node:crypto');
    const sourceHashes = {};
    for (const file of ['engine.js','benchmarks.js']) {
      sourceHashes[file] = createHash('sha256').update(readFileSync(require.resolve('./'+file))).digest('hex');
    }
    const model = MODELS[benchmarkSettings.model];
    const devices = [...new Set(benchmarkCases.map(row=>row.hw))].map(id=>{
      const h = HW[id];
      return {id, name:h.name, memoryGB:h.mem, bandwidthTBps:h.bw,
        denseBF16Tflops:h.bf, denseFP8Tflops:h.fp, source:h.source};
    });
    return {
      schemaVersion:2, sourceSha256:sourceHashes,
      model:{id:benchmarkSettings.model, layers:model.L, hiddenWidth:model.d, feedForwardWidth:model.f,
        queryHeads:model.h, kvHeads:model.kv, vocabulary:model.v, source:model.source},
      devices, role:'descriptive comparison; no fitting or holdout validation',
      source:{publisher:'NVIDIA', url:'https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance',
        table:'NIM 1.8.0, Llama 3.1 8B Instruct', concurrency:1, tensorParallelSize:1,
        measurement:'inter-token latency (ms)', runDate:null},
      assumptions:{...benchmarkSettings, board:'SXM', precisionCodes:{bf:'BF16',fp:'FP8 weights and linear GEMMs'},
        interval:'Mean modeled step over attended lengths prompt+1 through prompt+output-1 inclusive'},
      unknowns:['board variant in measured run','measured KV format','achieved efficiencies',
        'kernel traffic','run-to-run variance','observed power'],
      errorFormula:'100 * (estimatedMs - measuredMs) / measuredMs',
      rows:benchmarkCases.map(row=>({
        id:`nim-1.8.0-llama31-8b-tp1-c1-${row.hw}-${row.precision}-in${row.prompt}-out${row.output}`,
        ...row,...compareBenchmark(row,evaluate,defaults)
      }))
    };
  }
  module.exports = {benchmarkCases, compareBenchmark, evidenceManifest};
  if (require.main === module) {
    const manifest = evidenceManifest();
    if (process.argv.includes('--json')) console.log(JSON.stringify(manifest,null,2));
    else console.table(manifest.rows);
  }
}
