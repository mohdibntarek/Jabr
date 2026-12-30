// Benchmark summary widget for the docs Benchmarking page.
// Data: window.JABR_BENCH (benchmark/compare/results/summary.json, inlined by
// scripts/build_docs.jl): the latest run of every machine that recorded one. Every value is speed relative to the suite's
// reference library on the same case (OpenBLAS for BLAS-3, LAPACK for the
// factorizations; > 1 = faster than the reference).
(function () {
  const D = window.JABR_BENCH;
  const root = document.getElementById('bench-widget');
  if (!D || !root) return;

  const OPNAMES = {
    gemm_nn: 'gemm', gemm_nt: 'gemm Bᵀ', gemm_tn: 'gemm Aᵀ', gemm_tt: 'gemm AᵀBᵀ',
    syrk_lower: 'syrk', syrk_upper: 'syrk U', trsm_lower: 'trsm L', trsm_upper: 'trsm U',
    cholesky: 'Cholesky', ldlt: 'LDLᵀ', lu: 'LU', qr: 'QR', qr_pivot: 'pivoted QR', lq: 'LQ',
  };
  const opname = (o) => OPNAMES[o] || o;
  const fmt = (r) => (r >= 10 ? r.toFixed(0) : r.toFixed(2)) + '×';
  const geomean = (xs) => Math.exp(xs.reduce((s, x) => s + Math.log(x), 0) / xs.length);
  const color = (lib) => D.colors[lib] || '#8b949e';
  const el = (tag, attrs, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === 'style') e.style.cssText = v;
      else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v);
    }
    for (const k of kids) e.append(k);
    return e;
  };

  const REPO = 'https://github.com/mohdibntarek/Jabr';
  const state = { machine: D.default, suite: 'blas', threads: null, type: 'all' };
  const M = () => D.machines.find((m) => m.machine === state.machine) || D.machines[0];

  // ---- controls (one row) --------------------------------------------------
  const controls = el('div', { class: 'bw-controls' });
  const chart = el('div', { class: 'bw-chart', role: 'list' });
  const heatTitle = el('h4', { class: 'bw-h' });
  const heat = el('div', { class: 'bw-heat-wrap' });
  const tip = el('div', { class: 'bw-tip', role: 'tooltip' });
  const note = el('p', { class: 'bw-note' });
  const barTitle = el('h4', { class: 'bw-h' });
  const runInfo = el('p', { class: 'bw-run' });
  root.append(controls, runInfo, barTitle, chart, heatTitle, heat, note, tip);

  function group(label, options, key) {
    const g = el('div', { class: 'bw-group', role: 'radiogroup', 'aria-label': label }, el('span', { class: 'bw-label' }, label));
    for (const [value, text] of options) {
      const b = el('button', {
        type: 'button', role: 'radio', 'aria-checked': String(state[key] === value),
        onclick: () => { state[key] = value; if (key === 'suite') normalize(); render(); },
      }, text);
      g.append(b);
    }
    return g;
  }

  function machineSelect() {
    const g = el('div', { class: 'bw-group' }, el('label', { class: 'bw-label', for: 'bw-machine' }, 'Machine'));
    const sel = el('select', { id: 'bw-machine', onchange: (ev) => { state.machine = ev.target.value; normalize(); render(); } });
    for (const m of D.machines) {
      const o = el('option', { value: m.machine }, `${m.label} · ${m.run_date}`);
      if (m.machine === state.machine) o.selected = true;
      sel.append(o);
    }
    if (D.machines.length < 2) sel.disabled = true;
    g.append(sel);
    return g;
  }

  function normalize() {
    const suites = M().suites;
    if (!suites[state.suite]) state.suite = Object.keys(suites)[0];
    const S = suites[state.suite];
    if (!S.threads.includes(state.threads)) state.threads = S.threads[S.threads.length - 1];
    if (state.type !== 'all' && !S.types.includes(state.type)) state.type = 'all';
  }

  // ---- tooltip --------------------------------------------------------------
  function showTip(ev, html) {
    tip.innerHTML = html;
    tip.style.display = 'block';
    const r = root.getBoundingClientRect();
    let x = ev.clientX - r.left + 14, y = ev.clientY - r.top + 14;
    const w = tip.offsetWidth;
    if (x + w > r.width) x = Math.max(0, ev.clientX - r.left - w - 14);
    tip.style.left = x + 'px';
    tip.style.top = y + 'px';
  }
  const hideTip = () => { tip.style.display = 'none'; };
  const hover = (node, html) => {
    node.addEventListener('mousemove', (ev) => showTip(ev, html()));
    node.addEventListener('mouseleave', hideTip);
    node.addEventListener('focus', (ev) => { const b = node.getBoundingClientRect(); showTip({ clientX: b.right, clientY: b.top }, html()); });
    node.addEventListener('blur', hideTip);
    node.tabIndex = 0;
  };

  // ---- render ---------------------------------------------------------------
  const scope = (lib) => (M().suites[state.suite].scope || {})[lib] || '';
  const label = (lib) => lib + (scope(lib) ? '†' : '');

  function render() {
    const m = M();
    const S = m.suites[state.suite];
    const SUITES = { blas: 'BLAS-3', fact: 'Factorizations' };
    controls.replaceChildren(
      machineSelect(),
      group('Suite', Object.keys(m.suites).map((k) => [k, SUITES[k] || k]), 'suite'),
      group('Threads', S.threads.map((t) => [t, String(t)]), 'threads'),
      group('Type', [['all', 'All'], ...S.types.map((t) => [t, t])], 'type'),
    );
    const commit = el('a', { href: `${REPO}/commit/${m.commit}` }, m.commit.slice(0, 7));
    const join = (xs) => xs.filter(Boolean).join(' · ');
    const SIMD = { sse4_2: 'SSE4.2', avx: 'AVX', avx2: 'AVX2', fma: 'FMA', avx512f: 'AVX-512F', avx512vl: 'AVX-512VL',
      avx512_fp16: 'AVX-512 FP16', amx_tile: 'AMX', neon: 'NEON', sve: 'SVE', sve2: 'SVE2' };
    const cores = m.physical_cores ? `${m.physical_cores} cores / ${m.hardware_threads} threads` : `${m.hardware_threads} hardware threads`;
    const caches = join([m.l1d_cache && `L1d ${m.l1d_cache}`, m.l2_cache && `L2 ${m.l2_cache}`, m.l3_cache && `L3 ${m.l3_cache}`]);
    const line = (label, ...kids) => el('span', { class: 'bw-run-line' }, el('b', {}, label + ' '), ...kids);
    runInfo.replaceChildren(
      line('Hardware', join([m.cpu + (m.cpu_target ? ` (${m.cpu_target})` : ''), cores,
        m.sockets > 1 && `${m.sockets} sockets`, m.max_mhz && `up to ${(m.max_mhz / 1000).toFixed(1)} GHz`, caches,
        m.simd && m.simd.length && m.simd.map((f) => SIMD[f] || f).join(', '), m.memory_gb && `${m.memory_gb} GiB RAM`])),
      line('System', join([m.os_version || m.os, m.kernel && `${m.os} ${m.kernel}`, m.arch,
        `Julia ${m.julia}`, m.zig && `Zig ${m.zig}`, m.rustc && m.rustc.split(' (')[0]])),
      line('Code', 'commit ', commit, ` of ${m.commit_date.slice(0, 10)}` + (m.dirty ? ' (with local changes)' : '') +
        ` · run ${m.run_date}` + (m.notes ? ` · ${m.notes}` : '')));
    barTitle.textContent = `Geometric-mean speed relative to ${S.baseline}`;
    const ti = state.type === 'all' ? -1 : S.types.indexOf(state.type);
    const rows = S.rows.filter((r) => r[1] === state.threads && (ti < 0 || r[2] === ti));

    // per-library headline
    const byLib = new Map();
    for (const r of rows) {
      const lib = S.libs[r[0]];
      if (!byLib.has(lib)) byLib.set(lib, []);
      byLib.get(lib).push(r);
    }
    const ranked = [...byLib.entries()]
      .map(([lib, rs]) => ({ lib, rs, g: geomean(rs.map((r) => r[5])), wins: rs.filter((r) => r[5] > 1).length }))
      .sort((a, b) => b.g - a.g);

    // shared symmetric log2 domain
    const maxabs = Math.max(1, ...ranked.map((d) => Math.abs(Math.log2(d.g))));
    const R = Math.min(4, Math.ceil(maxabs));
    const pos = (r) => 50 + 50 * Math.max(-R, Math.min(R, Math.log2(r))) / R; // percent

    chart.replaceChildren();
    const axis = el('div', { class: 'bw-row bw-axis', 'aria-hidden': 'true' }, el('span'), el('span', { class: 'bw-track' }), el('span'));
    for (let e = -R; e <= R; e++) {
      const p = pos(2 ** e);
      axis.children[1].append(el('span', { class: 'bw-tick', style: `left:${p}%` }, e >= 0 ? `${2 ** e}×` : `1/${2 ** -e}×`));
    }
    for (const d of ranked) {
      const subject = D.subjects.includes(d.lib);
      const a = Math.min(pos(1), pos(d.g)), b = Math.max(pos(1), pos(d.g));
      const track = el('span', { class: 'bw-track' });
      for (let e = -R; e <= R; e++) track.append(el('span', { class: e === 0 ? 'bw-grid bw-one' : 'bw-grid', style: `left:${pos(2 ** e)}%` }));
      track.append(el('span', { class: 'bw-bar', style: `left:${a}%;width:${Math.max(b - a, 0.4)}%;background:${color(d.lib)}` }));
      const row = el('div', { class: 'bw-row' + (subject ? ' bw-subject' : ''), role: 'listitem',
        'aria-label': `${d.lib}: ${fmt(d.g)} ${S.baseline} speed, faster in ${d.wins} of ${d.rs.length} cases` },
        el('span', { class: 'bw-name' }, label(d.lib)), track,
        el('span', { class: 'bw-val' }, fmt(d.g), el('small', {}, ` · ${d.rs.length}`)));
      hover(row, () => {
        const best = d.rs.reduce((x, y) => (y[5] > x[5] ? y : x));
        const worst = d.rs.reduce((x, y) => (y[5] < x[5] ? y : x));
        const c = (r) => `${opname(S.ops[r[3]])} ${S.types[r[2]]} ${r[4]}`;
        return `<b>${d.lib}</b>` + (scope(d.lib) ? ` (${scope(d.lib)})` : '') + `<br>${fmt(d.g)} ${S.baseline} speed (geometric mean)<br>` +
          `faster in <b>${d.wins}</b> of ${d.rs.length} cases<br>` +
          `best ${fmt(best[5])} (${c(best)})<br>worst ${fmt(worst[5])} (${c(worst)})`;
      });
      chart.append(row);
    }
    chart.append(axis);

    // heatmap: library × kernel, geometric mean over sizes (and types)
    heatTitle.textContent = 'Per kernel (geometric mean over sizes' + (ti < 0 ? ' and types' : '') + ')';
    const ops = S.ops.map((_, i) => i).filter((i) => rows.some((r) => r[3] === i));
    const table = el('table', { class: 'bw-heat' });
    table.append(el('thead', {}, el('tr', {}, el('th', {}, ''), ...ops.map((i) => el('th', { scope: 'col' }, opname(S.ops[i]))))));
    const tb = el('tbody');
    for (const d of ranked) {
      const tr = el('tr', {}, el('th', { scope: 'row', class: D.subjects.includes(d.lib) ? 'bw-subject' : '' },
        el('span', { class: 'bw-swatch', style: `background:${color(d.lib)}` }), label(d.lib)));
      for (const i of ops) {
        const rs = d.rs.filter((r) => r[3] === i);
        if (!rs.length) { tr.append(el('td', { class: 'bw-na' }, '–')); continue; }
        const g = geomean(rs.map((r) => r[5]));
        const td = el('td', { style: `background:${diverge(g)}` }, fmt(g));
        hover(td, () => `<b>${d.lib}</b> · ${opname(S.ops[i])}<br>` +
          rs.map((r) => `${S.types[r[2]]} ${r[4]}: <b>${fmt(r[5])}</b>`).join('<br>'));
        tr.append(td);
      }
      tb.append(tr);
    }
    table.append(tb);
    heat.replaceChildren(table);
    const partial = ranked.filter((d) => scope(d.lib)).map((d) => `${d.lib}: ${scope(d.lib)}`);
    note.textContent = (partial.length ? `† Partial coverage, averaged over its own cases only: ${partial.join('; ')}. ` : '') + `Speed relative to ${S.baseline === 'LAPACK' ? "LAPACK (LinearAlgebra's default, bundled with OpenBLAS)" : S.baseline} on the same case (higher is better; ${S.unit === 'ms' ? 'from wall time' : 'from GFLOP/s'}). ` +
      `The number after each value is how many cases the library ran; libraries that support only a few kernels or types are averaged over those alone. ` +
      `Hover a bar or cell for details.`;
  }

  // Diverging fill on log2(speed), clipped at 4× either way:
  // slower = red, parity = neutral gray, faster = blue.
  function diverge(r) {
    const t = Math.max(-1, Math.min(1, Math.log2(r) / 2));
    const mid = [0x38, 0x38, 0x38], fast = [0x23, 0x70, 0xcd], slow = [0xc0, 0x39, 0x2b];
    const to = t >= 0 ? fast : slow, k = Math.abs(t);
    const c = mid.map((m, i) => Math.round(m + (to[i] - m) * k));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }

  normalize();
  render();
})();
