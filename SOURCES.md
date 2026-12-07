# Catalog provenance

Source review date: November 29, 2026. Each row represents one accelerator. Compute Explorer interprets vendor GB as decimal gigabytes, TB/s as 10¹² bytes per second, and TFLOP/s as 10¹² floating-point operations per second. A fused multiply-add counts as two operations.

| Accelerator | Memory (GB) | Peak memory bandwidth (TB/s) | Dense BF16 (TFLOP/s) | Dense FP8 (TFLOP/s) | Published power rating | Vendor source |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| NVIDIA H100 SXM | 80 | 3.35 | 989 | 1,979 | Up to 700 W configurable TDP | [H100 specifications](https://www.nvidia.com/en-us/data-center/h100/) |
| NVIDIA H200 SXM | 141 | 4.8 | 989 | 1,979 | Up to 700 W configurable TDP | [H200 specifications](https://www.nvidia.com/en-us/data-center/h200/) |
| AMD Instinct MI300X OAM | 192 | 5.3 | 1,307.4 | 2,614.9 | 750 W peak board power | [MI300X specifications](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html) · [CDNA 3 architecture tables](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf) |

NVIDIA’s SXM product tables quote BF16 and FP8 peaks with structured sparsity. Dense Hopper matrix operations have half that theoretical rate. Compute Explorer uses the rounded whole-TFLOP/s dense rates, consistent with the H100 SXM5 whitepaper values of 989.4 and 1,978.9. For H200 SXM the dense rates are inferred from its matching rounded sparse ratings. AMD lists separate dense and sparse columns in its architecture paper. [Hopper architecture whitepaper](https://resources.nvidia.com/en-us-hopper-architecture) · [H200 specifications and sparsity footnote](https://www.nvidia.com/en-us/data-center/h200/)

The ratings bound the GPU power input. Scenario-average GPU draw, host draw, facility power usage effectiveness (PUE), electricity price and rental price are hypothetical inputs. A particular operator’s power measurements, tariff and instance contract would be needed for a site-specific estimate.

## Model architecture

| Model | Transformer layers | Hidden width | Feed-forward width | Query heads | Key/value heads | Vocabulary entries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 3.1 8B | 32 | 4,096 | 14,336 | 32 | 8 | 128,256 |
| Llama 3.1 70B | 80 | 8,192 | 28,672 | 64 | 8 | 128,256 |

Meta’s base-model registry gives the dimensions, head counts and exact vocabulary size. Table 3 of Meta’s architecture paper gives the feed-forward widths. Both architectures have 128 elements per attention head and 1,024 key/value elements per layer per position for each of keys and values. The implementation allocates separate token-embedding and vocabulary-output matrices. [Meta model registry](https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py) · [The Llama 3 Herd of Models, Table 3](https://arxiv.org/html/2407.21783v3) · [Meta reference implementation](https://github.com/meta-llama/llama-models/blob/main/models/llama3/model.py)

Both reference presets have a published context window of 128K (131,072 positions). Longer cached contexts are labeled hypothetical. [Llama 3.1 model card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md)

BF16 and idealized FP8 are simulation choices. Selecting FP8 weight storage assigns one byte per parameter. Selecting FP8 arithmetic independently uses the FP8 dense peak for linear projections. Attention arithmetic and activation traffic use BF16. Cache element size is independent. State for quantization scales, conversions, and accuracy effects falls outside these estimates.

## Public latency cross-check · November 29, 2026

NVIDIA reports 6.52 ms inter-token latency (ITL) for its NIM 1.8.0 Llama 3.1 8B Instruct container at concurrency one, one H100 80 GB, BF16 TP1, 1,000 input tokens and 1,000 output tokens. ITL is a serving measurement between successive outputs. The table labels the device H100 80G and does not identify the SXM variant in the row. [NVIDIA NIM performance tables, Llama 3.1 8B Instruct](https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance)

For an illustrative comparison, Compute Explorer assumes H100 SXM, one sequence, BF16 weights, two-byte KV elements, 65% math efficiency and 75% HBM efficiency. Treat prefill as producing the first output. Average the remaining 999 analytical decode steps over attended lengths 1,001 through 1,999. The result is 6.055 ms per step. To reproduce from the repository root:

```sh
node -e "const {defaults,evaluate}=require('./engine');const steps=Array.from({length:999},(_,i)=>evaluate({...defaults,batch:1,context:1001+i}).time);console.log(1000*steps.reduce((a,b)=>a+b)/steps.length)"
```

The model uses the base architecture and omits serving overhead; the source measures an instruction-tuned service. The row does not establish the cache format, kernel traffic, or observed efficiency. This single cross-check leaves the original efficiency assumptions intact. Held-out performance accuracy and power predictions remain unvalidated.

### Benchmark explorer coverage

The offline selector includes all 12 concurrency-one H100 and H200 cases in the NIM 1.8.0 Llama 3.1 8B Instruct section. Each device has five FP8 prompt/output length pairs and one BF16 pair. The stored measurement is the ITL column in milliseconds. Run `node benchmarks.js` to reproduce the modeled values and signed differences. The cases share the assumptions and limitations above. [NVIDIA performance tables](https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance)

### Discrepancy across the six hardware pairs

With the recorded baseline assumptions the model estimates shorter intervals than the published ITL in all twelve cases. The signed difference (estimate minus measurement) ranges from −2.884 to −0.465 ms. For each of the five FP8 prompt/output pairs, the measurement and the model both rank H200 ahead of H100. The one BF16 pair reverses the ranking. At 1,000 input and 1,000 output tokens the H200−H100 difference is +0.590 ms measured versus −1.829 ms modeled.

The engine's direction can be explained directly. In these batch-one traces every modeled group has transfer time greater than or equal to compute time at every sampled step. At matched precision and token lengths, the model assigns the two cards identical bytes and HBM efficiency. Its H200/H100 time ratio is therefore the inverse bandwidth ratio, 3.35/4.8 ≈ 0.698. The reported BF16 measurements give 7.11/6.52 ≈ 1.090. A common additive overhead on both devices would leave the direction unchanged.

The public rows establish the observed ordering. They do not identify the cause of the BF16 reversal. Board variant, engine profile, kernel selection, cache format, achieved bandwidth, stream timing and variance across repeated runs are candidate checks. Resolve these using actual run manifests and per-kernel traces before fitting device-specific efficiencies. The rows provide no energy observations. Run `node benchmarks.js` for all twelve signed differences. [NVIDIA latency tables](https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance)

### Reproducing the evidence manifest

Run `node benchmarks.js --json` at a recorded Git revision to export all 12 rows. Prompt and output lengths are tokens. Each row carries the published mean ITL in milliseconds and the model's mean decode-step duration in milliseconds. Signed relative error is 100 × (estimate − measurement) / measurement. Here the estimates range from 7.13% to 51.78% below the measurements. The manifest records assumptions, unknowns and the source table. The publication's run date is unknown. All twelve rows have already been inspected and serve as descriptive comparisons.

## Electricity price

The adjustable starting price is USD 0.12/kWh. The EIA reports 2025 U.S. average industrial and commercial retail prices of 8.62¢ and 13.41¢ per kWh on its price explainer. Regional tariffs vary. [EIA electricity prices and factors affecting prices](https://www.eia.gov/EnergyExplained/electricity/prices-and-factors-affecting-prices.php)
