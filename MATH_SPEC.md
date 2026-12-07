# Compute Explorer methodology

## V1 full-request model

All capacities and transfer rates use decimal SI units. A multiply-add counts as two floating-point operations.

**Shape accounting.** For per-head width A, query width Q = H × A and shared KV width K = Hkv × A. The query and output matrices each have DQ parameters per layer. K and V each have DK. The gated MLP has 3DF. Two untied embedding/output matrices add 2DV and RMS normalization adds (2L+1)D. Biases are absent. Q can differ from D. Query heads must form whole groups of KV heads. One KV head is MQA, matching query and KV counts give MHA, and intermediate divisors give GQA. Weight storage and linear arithmetic independently select BF16 or FP8. Activations and attention arithmetic stay BF16. Mixed precision assumes ideal conversion and omits conversion buffers, scales and numerical accuracy effects.

**Phase times.** For n processed positions the linear groups cost 2nLD(Q+2K), 2nLQD and 6nLDF FLOPs. The final vocabulary projection costs 2BDV. Causal attention costs 4QL times B·S(S+1)/2 in prompt processing and B·S during one decode step. The operation inspector shows each estimated byte count. We model one weight read per step shared across the batch, grouped KV reuse, streamed attention without a materialized score matrix, full overlap within each group and sequential groups. Real kernels may reread tiles or overlap differently. Ideal and efficiency-adjusted roofs use their own compute and bandwidth rates.

Approximate high-bandwidth memory traffic per operation follows this table. Here B is batch, S is attended length, n is the number of positions processed, w is bytes per weight, a is bytes per activation, and k is bytes per cache element.

| Group | Estimated bytes |
|---|---|
| Attention input projections | L[D(Q+2K)w + n(D+Q+2K)a] |
| Attention while reading the prompt | Ln[2Qa + 2K(a+k)] |
| Attention while generating one later token | L[2BSKk + 2BKk + 2nQa] |
| Attention output projection | L[QDw + n(Q+D)a] |
| Gated feed-forward layers | L[3DFw + n(2D+5F)a] |
| Vocabulary projection | DVw + B(D+V)a |

The input embedding table is counted in resident memory. Its full size is excluded from bytes read per step because a lookup reads only a few rows.

For operation FLOPs F and estimated bytes X, arithmetic time is F divided by effective FLOPs/s. Transfer time is X divided by effective bytes/s. The group takes the longer time. Its arithmetic intensity is F/X and its ridge point is effective FLOPs/s divided by effective bytes/s. Published and adjusted roofs use their respective rates.

For each phase, attribute each operation's modeled duration to the slower resource (split exact ties equally) and label the resource accounting for most elapsed time. For answer generation this includes every later interval. The weight-sharing explanation appears only when bandwidth-limited matrix weight reads account for over half of generation time and arithmetic accounts for over half of prompt time.

For the displayed baseline, evaluate the same batch at 100% arithmetic and bandwidth efficiency. The speed fraction is baseline duration divided by current duration. For the biggest gain, evaluate each permitted single change with the same lengths, efficiency and accounting assumptions. Discard infeasible trials and group gains at the displayed precision (one decimal percentage point).

**Request boundaries.** For prompt length I and generated length O, prefill provides token one. Sum O−1 decode times over attended lengths I+1 through I+O−1. Only attention changes with context. Both its arithmetic and transfer times are affine in context, so we interpolate each separately and take their maximum at every step. This gives the same sum as explicit step evaluation, including regime crossings. TTFT = prefill time. TPOT = decode time/(O−1). Generation speed per sequence = 1/TPOT. Both interval measures are unavailable at O=1. T = prefill + decode; batch output rate = BO/T and QPS = B/T for repeated equal-length, immediately available batches. The same T is experienced by every request. Tokenization, queuing, sampling, streaming transport and early EOS are outside this model.

**Peak memory.** Estimate live workspace at N positions per sequence as 2B × max[N(D+2F), N(D+Q+2K), D+V] bytes. This assumes two MLP buffers plus residual, or QKV projections plus residual, or last-position logits. Workspace is reused across layers. Add a separate adjustable runtime reserve and KV storage (2LBSK × cache element bytes). Compare simultaneous totals at prefill (N=S=I) and final decode (N=1, S=I+O−1). O=1 has only prefill. Earlier decode totals cannot be larger. The chart shows the peak phase; the final cache is disclosed separately. This is an explicit live-buffer assumption. Allocators, fused/chunked kernels, quantization metadata and caches may change the physical peak. An over-budget request suppresses achievable performance, energy and cost.

**Energy and prices.** Facility joules E = T × (GPU W + host W) × PUE. Generated tokens/J = BO/E. Multiply by 3,600,000 for tokens/kWh. Electricity cost per million = (E/3,600,000) × tariff × 1,000,000/(BO). All-in rental per million = (T/3,600) × hourly price × 1,000,000/(BO). Power and prices are user assumptions. GPU rated maximum bounds the draw input. No clock response or measured power curve is implied.

**Reference checks.** The book’s H100 BF16 peak example gives about 1.01 ms for one trillion FLOPs at 989 TFLOP/s. Its forward matrix-product rule yields 4,608 QKV FLOPs for two layers, six positions, input width 8, and 24 projected outputs. A separate small architecture fixture enumerates every parameter, causal pair and cache element. The applied-inference chapter is Part 8 of the scaling book. Its TPU examples clarify memory and batch/service boundaries; the GPU catalog supplies the device ceilings. [Rooflines](https://jax-ml.github.io/scaling-book/roofline/) · [Transformer accounting](https://jax-ml.github.io/scaling-book/transformers/) · [Inference](https://jax-ml.github.io/scaling-book/inference/) · [Serving LLaMA](https://jax-ml.github.io/scaling-book/applied-inference/) · [GPU kernel architecture](https://mlc.ai/modern-gpu-programming-for-mlsys/)
