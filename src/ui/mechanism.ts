import {
  escapeHtml,
  getCausalAttentionGrid,
  getGqaGroups,
  getMoeRouting,
  getOutputDistribution,
  getPassContext,
} from '../model/illustrative.ts'
import type { ArchMode, PassMode, StepId } from '../model/types.ts'

export function renderMechanismHtml(stepId: StepId, mode: ArchMode, pass: PassMode): string {
  const ctx = getPassContext(pass)

  if (stepId === 'embedding') {
    const chips = ctx.kvTokens
      .map((tok, i) => {
        const isActive = i >= ctx.startPos
        const cls = isActive ? 'is-new' : 'is-cached'
        return `<span class="token-cell ${cls}">${i}: "${escapeHtml(tok)}"${isActive ? '' : ' (cached)'}</span>`
      })
      .join('')
    return `
      <div class="mech-box">
        <div class="token-row">${chips}</div>
        <p class="mech-caption">${
          pass === 'decode'
            ? 'Only the blue token needs a new embedding. The earlier positions are already cached.'
            : 'Positions start at zero. At each position t, the model uses the token ID to look up a row in its embedding table E.'
        }</p>
      </div>
    `
  }

  if (stepId === 'attn_norm' || stepId === 'ffn_norm') {
    const target = stepId === 'attn_norm' ? 'Attention' : 'Feed-Forward'
    return `
      <div class="mech-box">
        <div class="bar-list">
          <div class="bar-row"><span>Input x</span><div class="bar-track"><div class="bar-fill is-ochre" style="width:88%"></div></div><span>raw</span></div>
          <div class="bar-row"><span>RMS(x)</span><div class="bar-track"><div class="bar-fill" style="width:52%"></div></div><span>scale</span></div>
          <div class="bar-row"><span>x_norm</span><div class="bar-track"><div class="bar-fill is-teal" style="width:64%"></div></div><span>scaled</span></div>
        </div>
        <p class="mech-caption">Divide each number by the root mean square, then apply a learned scale before ${target}.</p>
      </div>
    `
  }

  if (stepId === 'qkv_rope') {
    return `
      <div class="mech-box">
        <div class="bar-list">
          <div class="bar-row"><span>Q × 8</span><div class="bar-track"><div class="bar-fill" style="width:100%"></div></div><span>rotate</span></div>
          <div class="bar-row"><span>K × 2</span><div class="bar-track"><div class="bar-fill is-teal" style="width:25%"></div></div><span>rotate</span></div>
          <div class="bar-row"><span>V × 2</span><div class="bar-track"><div class="bar-fill is-teal" style="width:25%"></div></div><span>keep</span></div>
        </div>
        <p class="mech-caption">Each head compares tokens independently. Eight query heads share two key heads and two value heads.</p>
      </div>
    `
  }

  if (stepId === 'gqa_kv') {
    const groups = getGqaGroups()
    const rows = groups
      .map(
        (qs, kvIdx) =>
          `<div class="head-group"><span>KV ${kvIdx}</span><div class="token-row">${qs
            .map((h) => `<span class="token-cell is-new">Q${h}</span>`)
            .join('')}</div></div>`,
      )
      .join('')
    const slots = ctx.kvTokens
      .map((tok, i) => `<span class="token-cell ${i >= ctx.startPos ? 'is-new' : 'is-cached'}">k${i} "${escapeHtml(tok)}"</span>`)
      .join('')
    return `
      <div class="mech-box">
        <div class="bar-list" style="margin-bottom:10px">${rows}</div>
        <div class="token-row">${slots}</div>
        <p class="mech-caption">The cache holds ${ctx.kvLength} positions (${pass === 'decode' ? '3 reused and 1 new' : 'one per prompt token'}).</p>
      </div>
    `
  }

  if (stepId === 'causal_attn') {
    const rows = getCausalAttentionGrid(pass)
    const headers = ctx.kvTokens.map((t, i) => `<th scope="col">${i}:${escapeHtml(t)}</th>`).join('')
    const body = rows
      .map((r) => {
        const cells = r.weights
          .map((w) => {
            if (w === null) return '<td class="is-masked">mask</td>'
            const bg = `rgba(37, 84, 138, ${(0.08 + w * 0.38).toFixed(2)})`
            return `<td class="is-active-cell" style="background:${bg}">${w.toFixed(2)}</td>`
          })
          .join('')
        return `<tr><th scope="row">${r.absPos}:${escapeHtml(r.queryToken)}</th>${cells}</tr>`
      })
      .join('')
    return `
      <div class="mech-box">
        <table class="causal-table">
          <thead><tr><th scope="col">Q \\ K</th>${headers}</tr></thead>
          <tbody>${body}</tbody>
        </table>
        <p class="mech-caption">Layer 0, head 0. Rows are queries (Q) and columns are keys (K). Darker cells carry more weight.</p>
      </div>
    `
  }

  if (stepId === 'context_out') {
    const lastRow = getCausalAttentionGrid(pass).at(-1)!
    const bars = lastRow.weights
      .map((w, i) => {
        const pct = Math.round((w ?? 0) * 100)
        return `<div class="bar-row"><span>V[${i}] ${escapeHtml(ctx.kvTokens[i] ?? '')}</span><div class="bar-track"><div class="bar-fill is-teal" style="width:${pct}%"></div></div><span>${pct}%</span></div>`
      })
      .join('')
    return `
      <div class="mech-box">
        <div class="bar-list">${bars}</div>
        <p class="mech-caption">Head 0 in layer 0 mixes these values for “${escapeHtml(lastRow.queryToken)}”.</p>
      </div>
    `
  }

  if (stepId === 'residual_1' || stepId === 'residual_2') {
    const sub = stepId === 'residual_1' ? 'Attention output' : 'FFN output'
    const extra = stepId === 'residual_2' ? ' Repeated across Layers 0, 1, 2, and 3.' : ''
    return `
      <div class="mech-box">
        <div class="token-row">
          <span class="token-cell is-cached">Saved input</span>
          <span class="token-cell">+</span>
          <span class="token-cell is-new">${sub}</span>
        </div>
        <p class="mech-caption">Add matching entries in the two vectors.${extra}</p>
      </div>
    `
  }

  if (stepId === 'ffn_block') {
    if (mode === 'dense') {
      return `
        <div class="mech-box">
          <div class="bar-list">
            <div class="bar-row"><span>Gate</span><div class="bar-track"><div class="bar-fill is-ochre" style="width:100%"></div></div><span>64d</span></div>
            <div class="bar-row"><span>Up</span><div class="bar-track"><div class="bar-fill is-ochre" style="width:100%"></div></div><span>64d</span></div>
            <div class="bar-row"><span>Down</span><div class="bar-track"><div class="bar-fill" style="width:50%"></div></div><span>32d</span></div>
          </div>
          <p class="mech-caption">The Swish function (SiLU) shapes the gate. Multiply each gate value by its matching Up feature (⊙), then reduce 64 features to 32.</p>
        </div>
      `
    }
    const moe = getMoeRouting(pass)
    const activeSet = new Set<number>(moe.activeExperts)
    const cells = Array.from({ length: 16 }, (_, e) => {
      const idx = moe.activeExperts.indexOf(e)
      const label = idx >= 0 ? `E${e} ${Math.round(moe.activeWeights[idx]! * 100)}%` : `E${e}`
      return `<span class="expert-cell ${activeSet.has(e) ? 'is-active' : ''}">${label}</span>`
    }).join('')
    return `
      <div class="mech-box">
        <div class="expert-grid" style="margin-bottom:8px">${cells}</div>
        <div class="token-row"><span class="token-cell is-cached">${escapeHtml(moe.sharedLabel)}</span></div>
        <p class="mech-caption">The default synthetic Lab run routes the last token, “${escapeHtml(moe.token)}”, to two experts in layer 0. Percentages show their shares of the routed output.${mode === 'compare' ? ' The dense track uses a Swish-gated linear unit (SwiGLU) to weight each feature.' : ''}</p>
      </div>
    `
  }

  if (stepId === 'lm_head') {
    return `
      <div class="mech-box">
        <div class="token-row">
          <span class="token-cell is-new">Last pos (${ctx.kvLength - 1}: "${escapeHtml(ctx.activeTokens.at(-1) ?? '')}")</span>
          <span class="token-cell">RMSNorm</span>
          <span class="token-cell is-cached">W_lm → 16 logits</span>
        </div>
        <p class="mech-caption">Only the final token position projects into vocabulary scores to predict the next token.</p>
      </div>
    `
  }

  // probabilities
  const renderBars = (list: ReturnType<typeof getOutputDistribution>, accentClass: string) =>
    list
      .map((c, idx) => {
        const pct = (c.prob * 100).toFixed(1)
        return `<div class="bar-row"><span>"${escapeHtml(c.token)}"</span><div class="bar-track"><div class="bar-fill ${idx === 0 ? accentClass : 'is-ochre'}" style="width:${pct}%"></div></div><span>${pct}%</span></div>`
      })
      .join('')

  if (mode === 'compare') {
    const denseDist = getOutputDistribution(pass, 'dense')
    const moeDist = getOutputDistribution(pass, 'moe')
    return `
      <div class="mech-box">
        <div class="mono" style="margin-bottom:5px;color:var(--ink)">Dense track</div>
        <div class="bar-list" style="margin-bottom:12px">${renderBars(denseDist, '')}</div>
        <div class="mono" style="margin-bottom:5px;color:var(--ink)">MoE track</div>
        <div class="bar-list">${renderBars(moeDist, 'is-teal')}</div>
        <p class="mech-caption">Both tracks show the five most likely tokens from the default synthetic Lab run.</p>
      </div>
    `
  }

  const dist = getOutputDistribution(pass, mode)
  return `
    <div class="mech-box">
      <div class="bar-list">${renderBars(dist, '')}</div>
      <p class="mech-caption">The default synthetic Lab run scores all 16 tokens. Only the five highest probabilities appear here.</p>
    </div>
  `
}
