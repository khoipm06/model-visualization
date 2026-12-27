export interface TechnicalReference {
  readonly id: string
  readonly title: string
  readonly ops: readonly string[]
  readonly summary: string
  readonly derivationTex: string
  readonly complexity: string
  readonly stability: string
  readonly links: readonly { readonly label: string; readonly url: string }[]
}

export const TECHNICAL_REFERENCES: readonly TechnicalReference[] = Object.freeze([
  {
    id: 'rmsnorm',
    title: 'Pre-Norm RMSNorm & Residual Stream',
    ops: ['attn_norm', 'ffn_norm', 'final_norm', 'attn_add', 'ffn_add'],
    summary: 'Scales each token vector by its root-mean-square norm without mean subtraction. Pre-norm taps the unnormalized residual bypass before normalization.',
    derivationTex: String.raw`\operatorname{RMSNorm}(x)_i = \frac{x_i g_i}{\sqrt{\frac{1}{d}\sum_{j=1}^d x_j^2 + \varepsilon}},\quad u = x + F(\operatorname{RMSNorm}(x))`,
    complexity: 'O(T · d) FLOPs, O(T · d) memory traffic (memory-bound).',
    stability: 'Accumulate sum-of-squares in FP32/FP64 to prevent underflow/overflow; epsilon (1e-5 or 1e-6) guards zero vectors.',
    links: [
      { label: 'Zhang & Sennrich (2019) RMSNorm', url: 'https://arxiv.org/abs/1910.07467' },
      { label: 'Qwen3-8B config (b968826d)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json' },
    ],
  },
  {
    id: 'rope',
    title: 'Rotary Position Embeddings (RoPE)',
    ops: ['rope_q', 'rope_k'],
    summary: 'Rotates adjacent (or split-half) query and key channel pairs by angle θ = pos / base^(2j/dh) so Q·K depends only on relative offset (pos_q − pos_k).',
    derivationTex: String.raw`R(\theta)\begin{bmatrix}x_{2j}\\x_{2j+1}\end{bmatrix} = \begin{bmatrix}x_{2j}\cos\theta - x_{2j+1}\sin\theta \\ x_{2j}\sin\theta + x_{2j+1}\cos\theta\end{bmatrix}`,
    complexity: 'O(T · H · dh) trig/multiply-add ops; fused in-place before KV cache write.',
    stability: 'Always apply absolute token position during cached decoding; wrong offset corrupts relative phase.',
    links: [
      { label: 'Su et al. RoFormer (2021)', url: 'https://arxiv.org/abs/2104.09864' },
      { label: 'Llama 3 Reference Model', url: 'https://github.com/meta-llama/llama-models/blob/main/models/llama3/reference_impl/model.py' },
    ],
  },
  {
    id: 'gqa',
    title: 'Grouped-Query Attention (GQA) & Causal Mask',
    ops: ['q_proj', 'k_proj', 'v_proj', 'scores', 'mask', 'attention', 'context', 'o_proj'],
    summary: 'Maps Hq query heads onto Hkv shared KV heads via group index g(h) = floor(h · Hkv / Hq). Reduces KV cache footprint by Hq / Hkv.',
    derivationTex: String.raw`S_{t,h,s}=\frac{Q'_{t,h}\cdot K'_{s,g(h)}}{\sqrt{d_h}},\quad M_{t,h,s}=\begin{cases}S_{t,h,s}&s\le p_t\\-\infty&s>p_t\end{cases}`,
    complexity: 'Prefill O(T² · Hq · dh); single-token decode O(S · Hq · dh) FLOPs reading O(S · Hkv · dh) KV bytes.',
    stability: 'Subtract row max m = max_s M_{t,h,s} before exp(). Guard fully masked rows (m = -∞) to output 0 rather than NaN.',
    links: [
      { label: 'Ainslie et al. GQA (2023)', url: 'https://arxiv.org/abs/2305.13245' },
    ],
  },
  {
    id: 'kv-cache',
    title: 'Autoregressive KV Cache vs Full-Prefix Recomputation',
    ops: ['cache_k', 'cache_v'],
    summary: 'Prefill writes K/V for positions 0..T-1. Each decode step processes 1 new token, appends its K/V at absolute position p, and reads all 0..p cached entries.',
    derivationTex: String.raw`\text{KV payload} = B \cdot L \cdot 2 \cdot H_{kv} \cdot d_h \cdot S \cdot \text{sizeof}(\text{dtype})`,
    complexity: 'Converts O(S²) per decode step to O(S) compute at the cost of linear KV VRAM growth.',
    stability: 'Cached decode logits match full-prefix recomputation to floating-point tolerance when RoPE positions and masks agree.',
    links: [
      { label: 'Qwen3.5-35B-A3B config (2508b243)', url: 'https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json' },
    ],
  },
  {
    id: 'swiglu-moe',
    title: 'SwiGLU & Sparse Mixture of Experts (MoE)',
    ops: ['gate_proj', 'up_proj', 'silu', 'swiglu', 'down_proj', 'router_logits', 'moe_topk', 'moe_permute', 'moe_experts', 'moe_unpermute', 'moe_shared', 'moe_combine'],
    summary: 'Dense FFN evaluates all channels per token. MoE routes each token to top-k experts (ties broken by ascending index), runs grouped SwiGLU on active experts only, restores token order, and adds the pinned shared expert.',
    derivationTex: String.raw`Y_{\text{MoE}}(z) = \sum_{k=1}^{K} w_k E_{e_k}(z) + E_{\text{shared}}(z),\quad w = \operatorname{softmax}(\operatorname{TopK}(z W_r))`,
    complexity: 'Decouples total stored parameters from active FLOPs per token; residency/PCIe eviction affects latency without altering logits.',
    stability: 'Deterministic ascending tie-breaking and inverse permutation guarantee reproducible token order.',
    links: [
      { label: 'Qwen3-30B-A3B config (ad44e777)', url: 'https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json' },
    ],
  },
  {
    id: 'roofline-hardware',
    title: 'Roofline Model, Tiled GEMM & Expert Residency',
    ops: ['logits', 'probabilities', 'greedy'],
    summary: 'Performance is bounded by min(Peak Compute, Memory Bandwidth × Arithmetic Intensity). Single-token decode projections have low intensity and sit memory-bound.',
    derivationTex: String.raw`P_{\text{bound}} = \min\left(P_{\text{peak}},\; \text{BW} \times \frac{\text{FLOPs}}{\text{Bytes}}\right),\quad \text{FMA} = 2\;\text{FLOPs}`,
    complexity: 'Tiled GEMM blocks (BM×BN×BK) reuse A/B operands in shared memory across K-loop steps synchronized by __syncthreads().',
    stability: 'Always separate logical payload from physical aligned allocation and distinguish simulated policy timings from measured counters.',
    links: [
      { label: 'Williams et al. Roofline (2009)', url: 'https://dl.acm.org/doi/10.1145/1498765.1498785' },
    ],
  },
  {
    id: 'hybrid-deltanet-sparse',
    title: 'Hybrid Gated DeltaNet & Qwen4 Sparse Indexer',
    ops: [],
    summary: 'Qwen3.5/3.6/4 alternate 3 Gated DeltaNet linear-attention layers with 1 full GQA layer (DDDA×10). DeltaNet keeps constant-size FP32 matrix + BF16 conv state; Qwen4 adds a compressed sparse indexer to bound reads without evicting KV.',
    derivationTex: String.raw`S_{\text{read}} = \min\!\left(S,\; B_{\text{idx}} + (S \bmod r)\right),\quad \text{Retained KV} = S \text{ (no eviction)}`,
    complexity: 'DeltaNet state is O(1) in sequence length; full attention retains O(S) KV while sparse selection bounds per-step KV reads.',
    stability: 'Keep DeltaNet recurrent state in FP32 (mamba_ssm_dtype=float32) to prevent decay drift across long contexts.',
    links: [
      { label: 'Qwen3.6-35B-A3B (345d467b)', url: 'https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/config.json' },
      { label: 'Qwen4-35B-A3B (c93e56b8)', url: 'https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json' },
    ],
  },
])

export function searchReferences(query: string): readonly TechnicalReference[] {
  const q = query.trim().toLowerCase()
  if (!q) return TECHNICAL_REFERENCES
  return TECHNICAL_REFERENCES.filter(
    (ref) =>
      ref.title.toLowerCase().includes(q) ||
      ref.summary.toLowerCase().includes(q) ||
      ref.complexity.toLowerCase().includes(q) ||
      ref.stability.toLowerCase().includes(q) ||
      ref.ops.some((op) => op.includes(q)),
  )
}
