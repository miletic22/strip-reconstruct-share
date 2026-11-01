// Scroll-driven replay of one real reconstruction run (data/run.json, written by
// model1_reassembly/demos/export_demo.py). Every strip's position is a function of scroll
// position: page grid -> cut -> pile -> solver's chains.

const PHASES = ["intro", "grid", "cut", "mix", "extract", "pixels", "lm", "assemble", "result"];
const P = Object.fromEntries(PHASES.map((p, i) => [p, i]));

const ease = x => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const fmt = (x, d = 3) => (x == null ? "–" : Number(x).toFixed(d));
const pct = x => (x == null ? "–" : (100 * x).toFixed(1) + "%");

function rng(seed) {            // deterministic pile, same on every load
  return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
}

let D, strips = [], seams = [], blades = [], layouts = {}, sections = [];

async function main() {
  D = await (await fetch("data/run.json")).json();
  bindText();
  buildStrips();
  buildPanels();
  window.addEventListener("resize", () => { computeLayouts(); measureSections(); frame(); });
  window.addEventListener("scroll", () => requestAnimationFrame(frame), { passive: true });
  computeLayouts();
  measureSections();
  frame();
}

function bindText() {
  const v = {
    n_pages: D.n_pages, n_pieces: D.n_pieces.toLocaleString(),
    n_pairs: D.example ? D.example.n_pairs_total.toLocaleString() : "",
    lm: D.model.lm,
  };
  document.querySelectorAll("[data-bind]").forEach(el => { el.textContent = v[el.dataset.bind] ?? ""; });
}

// ---------- elements ----------
function buildStrips() {
  const board = document.getElementById("board");
  const joinOk = new Map(D.joins.map(j => [j.a + ">" + j.b, j.correct]));
  D.pages.forEach((pg, pi) => {
    pg.strips.forEach((s, k) => {
      if (!s) return;
      const el = document.createElement("div");
      el.className = "strip";
      el.style.backgroundImage = `url(data/${pg.img})`;
      board.appendChild(el);
      const meta = D.pieces[s.id];
      strips.push({ id: s.id, el, page: pi, k, y0: s.y0, y1: s.y1, meta });
    });
    const b = document.createElement("div");
    b.className = "blade";
    document.getElementById("blades").appendChild(b);
    blades.push(b);
  });
  const byId = new Map(strips.map(s => [s.id, s]));
  D.byId = byId;
  for (const chain of D.chains) {
    for (let i = 1; i < chain.length; i++) {
      const el = document.createElement("div");
      const ok = joinOk.get(chain[i - 1] + ">" + chain[i]);
      el.className = "seam " + (ok ? "ok" : "bad");
      board.appendChild(el);
      seams.push({ el, a: chain[i - 1], b: chain[i] });
    }
  }
}

// ---------- layouts ----------
function area() {
  const W = innerWidth, H = innerHeight;
  if (W < 760) return { x: 12, y: 12, w: W - 24, h: H * 0.55 };
  const left = Math.min(620, W * 0.46);
  return { x: left, y: 24, w: W - left - 24, h: H - 48 };
}

function gridFit(n, pw, ph, a, gap) {
  let best = { s: 0, cols: 1 };
  for (let c = 1; c <= n; c++) {
    const r = Math.ceil(n / c);
    const s = Math.min((a.w - (c - 1) * gap) / c / pw, (a.h - (r - 1) * gap) / r / ph);
    if (s > best.s) best = { s, cols: c, rows: r };
  }
  return best;
}

function computeLayouts() {
  const a = area();
  const pw = D.pages[0].w, ph = D.pages[0].h, n = D.pages.length;
  const gap = 10;
  const g = gridFit(n, pw, ph, a, gap);
  const gx0 = a.x + (a.w - (g.cols * pw * g.s + (g.cols - 1) * gap)) / 2;
  const gy0 = a.y + (a.h - (g.rows * ph * g.s + (g.rows - 1) * gap)) / 2;
  const pagePos = D.pages.map((_, i) => ({
    x: gx0 + (i % g.cols) * (pw * g.s + gap),
    y: gy0 + Math.floor(i / g.cols) * (ph * g.s + gap),
  }));
  // intro: first page large and centred
  const si = Math.min(a.w / pw, a.h / ph) * 0.92;
  const ix = a.x + (a.w - pw * si) / 2, iy = a.y + (a.h - ph * si) / 2;

  const r = rng(7);
  const solved = solvedLayout(a, g.s);
  layouts = { gs: g.s, si, pagePos, solved };
  for (const s of strips) {
    const pg = D.pages[s.page], p = pagePos[s.page];
    s.grid = { x: p.x, y: p.y + s.y0 * g.s, s: g.s, rot: 0 };
    s.intro = s.page === 0 ? { x: ix, y: iy + s.y0 * si, s: si, rot: 0 } : { ...s.grid, s: g.s };
    s.pile = {
      x: a.x + r() * (a.w - pw * g.s), y: a.y + r() * (a.h - (s.y1 - s.y0) * g.s), s: g.s,
      rot: (r() - 0.5) * 30 + (s.meta.truly_flipped ? 180 : 0),
    };
    s.solved = solved.get(s.id);
    s.delay = r() * 0.35;
    s.el.style.width = pg.w + "px";
    s.el.style.height = (s.y1 - s.y0) + "px";
    s.el.style.backgroundSize = `${pg.w}px ${pg.h}px`;
    s.el.style.backgroundPosition = `0 ${-s.y0}px`;
  }
}

function solvedLayout(a, s0) {
  const pw = D.pages[0].w;
  const chains = [...D.chains].sort((x, y) => y.length - x.length);
  const h = id => { const s = D.byId.get(id); return s ? s.y1 - s.y0 : 0; };
  for (let f = 1; f > 0.2; f *= 0.92) {
    const s = s0 * f, gap = 8;
    const cols = Math.max(1, Math.floor((a.w + gap) / (pw * s + gap)));
    const out = new Map();
    let col = 0, y = 0, ok = true;
    for (const chain of chains) {
      const ch = chain.reduce((t, id) => t + h(id) * s, 0);
      if (y > 0 && y + ch > a.h) { col++; y = 0; }
      if (col >= cols) { ok = false; break; }
      const x = a.x + col * (pw * s + gap);
      for (const id of chain) {
        const st = D.byId.get(id);
        if (!st) continue;
        const wrongWay = st.meta.truly_flipped !== st.meta.flipped_by_solver;
        out.set(id, { x, y: a.y + y, s, rot: wrongWay ? 180 : 0 });
        y += h(id) * s;
      }
      y += gap;
    }
    if (ok) return out;
  }
  return new Map();
}

// ---------- scroll -> time ----------
function measureSections() {
  sections = [...document.querySelectorAll(".step")].map(el => {
    const r = el.getBoundingClientRect();
    return { top: r.top + scrollY, h: r.height };
  });
}

function timeline() {
  const c = scrollY + innerHeight / 2;
  for (let i = 0; i < sections.length; i++) {
    const s = sections[i];
    if (c < s.top + s.h || i === sections.length - 1) return i + clamp((c - s.top) / s.h);
  }
  return 0;
}

// ---------- frame ----------
function place(s, st, opacity = 1) {
  const pg = D.pages[s.page];
  const w = pg.w * st.s, h = (s.y1 - s.y0) * st.s;
  // the element is page-width wide at scale 1; scale it about its centre
  s.el.style.transform =
    `translate(${st.x + w / 2 - pg.w / 2}px, ${st.y + h / 2 - (s.y1 - s.y0) / 2}px) rotate(${st.rot}deg) scale(${st.s})`;
  s.el.style.opacity = opacity;
}

function mix(a, b, t) {
  return { x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t), s: lerp(a.s, b.s, t), rot: lerp(a.rot, b.rot, t) };
}

function frame() {
  if (!D) return;
  const t = timeline();
  const gs = layouts.gs;
  const zoom = ease(clamp((t - 0.55) / 0.9));          // intro -> grid
  const cut = clamp((t - P.cut - 0.1) / 0.7);          // blade sweep
  const scatter = clamp((t - P.mix - 0.05) / 0.8);     // grid -> pile
  const solve = clamp((t - P.assemble - 0.05) / 0.75); // pile -> chains
  const focus = t >= P.pixels - 0.3 && t < P.assemble;
  const ex = D.example, cand = new Set(ex ? ex.candidates.map(c => c.id) : []);

  D.pages.forEach((pg, i) => {
    const b = blades[i], p = layouts.pagePos[i];
    const on = cut > 0 && cut < 1 && scatter === 0;
    b.style.opacity = on ? 1 : 0;
    b.style.width = pg.w * gs + "px";
    b.style.transform = `translate(${p.x}px, ${p.y + cut * pg.h * gs}px)`;
  });

  for (const s of strips) {
    const pg = D.pages[s.page];
    let st = mix(s.intro, s.grid, zoom);
    let op = s.page === 0 ? 1 : zoom;
    // cut: once the blade passes a strip's bottom edge, it drops a little
    const passed = clamp((cut * pg.h - s.y1) / (pg.h * 0.08));
    st.y += passed * s.k * 3;
    if (scatter > 0) {
      const u = ease(clamp((scatter - s.delay) / (1 - 0.35)));
      st = mix({ ...s.grid, y: s.grid.y + s.k * 3 }, s.pile, u);
    }
    if (solve > 0 && s.solved) {
      const u = ease(clamp((solve - s.delay) / (1 - 0.35)));
      st = mix(s.pile, s.solved, u);
    }
    if (focus) op = s.id === ex?.anchor || cand.has(s.id) ? 1 : 0.25;
    s.el.classList.toggle("anchor", focus && s.id === ex?.anchor);
    s.el.classList.toggle("hl", focus && cand.has(s.id));
    place(s, st, op);
  }

  const seamOn = clamp((solve - 0.85) / 0.15);
  for (const m of seams) {
    const b = D.byId.get(m.b), st = b && b.solved;
    if (!st) continue;
    m.el.style.width = D.pages[b.page].w * st.s + "px";
    m.el.style.transform = `translate(${st.x}px, ${st.y - 1}px)`;
    m.el.style.opacity = seamOn;
  }
}

// ---------- explanation panels ----------
function buildPanels() {
  const ex = D.example;
  if (ex) {
    document.getElementById("extract-demo").innerHTML = `
      <figure><img src="data/scans/${ex.anchor}.jpg" alt="raw scan"><figcaption>Raw scan, as the solver receives it</figcaption></figure>
      <figure><img src="data/strips/${ex.anchor}.jpg" alt="extracted strip"><figcaption>Extracted: deskewed, cropped, turned upright</figcaption></figure>`;
    const maxP1 = Math.max(...ex.candidates.map(c => c.p1));
    document.getElementById("cands-pixels").innerHTML = ex.candidates.map(c => `
      <div class="cand ${c.true ? "true" : ""}">
        <div class="imgs">${seamImgs(ex.anchor, c.id)}</div>
        <div><div class="bar"><i style="width:${(100 * c.p1 / maxP1).toFixed(0)}%"></i></div>
          <div class="val">stage 1 ${fmt(c.p1)}<br>strokes ${fmt(c.ncc, 2)} · words ${fmt(c.ncc_words, 2)}</div>
          ${c.true ? '<span class="tag">true next strip</span>' : ""}</div>
      </div>`).join("");
    const pmis = ex.candidates.map(c => c.lm_pmi ?? 0), maxPmi = Math.max(1, ...pmis);
    document.getElementById("cands-lm").innerHTML = ex.candidates.map(c => `
      <div class="cand ${c.true ? "true" : ""}">
        <div class="lines">${c.upper_line ? `<div class="up">… ${esc(tail(c.upper_line))}</div><div class="down">${esc(head(c.lower_line))} …</div>` : "<em>no complete line to compare</em>"}</div>
        <div><div class="bar"><i style="width:${(100 * Math.max(0, c.lm_pmi ?? 0) / maxPmi).toFixed(0)}%"></i></div></div>
        <div class="val">PMI ${fmt(c.lm_pmi, 1)} nats · stage 2 ${fmt(c.p2)} ${c.true ? '<span class="tag">true</span>' : ""}</div>
      </div>`).join("");
    const top = [...ex.candidates].sort((a, b) => (b.lm_pmi ?? -1e9) - (a.lm_pmi ?? -1e9))[0];
    const best2 = [...ex.candidates].sort((a, b) => b.p2 - a.p2)[0];
    document.getElementById("lm-note").textContent =
      (top.true ? "Here the language model ranks the true continuation first. " :
        "Here the language model prefers a wrong candidate: several continuations read naturally. ") +
      (best2.true ? "After combining it with the edge evidence, the true strip comes out on top."
        : "Even combined with the edge evidence, a wrong strip comes out on top for this one.");
  }
  const m = D.metrics, a = m.with_lm, b = m.without_lm;
  const rows = [
    ["Neighbour accuracy", "neighbor_accuracy"], ["Join precision", "join_precision"],
    ["Perfect pages", "perfect_page_rate"], ["Orientation", "flip_accuracy"], ["Page grouping (ARI)", "page_ari"],
  ];
  const cuts = Object.keys(a.neighbor_accuracy_by_cut);
  document.getElementById("metrics").innerHTML = `
    <div class="big">${pct(a.neighbor_accuracy)}</div>
    <p class="note">of true neighbouring strips joined correctly, on ${D.n_pieces.toLocaleString()} strips from ${D.n_pages} unseen pages</p>
    <table><tr><th></th><th>edges only</th><th>+ language model</th></tr>
      ${rows.map(([n, k]) => `<tr><td>${n}</td><td>${pct(b[k])}</td><td>${pct(a[k])}</td></tr>`).join("")}
      ${cuts.map(c => `<tr><td>… cut ${c.replace("_", " ")} (n=${a.neighbor_accuracy_by_cut[c].n})</td>
        <td>${pct(b.neighbor_accuracy_by_cut[c]?.accuracy)}</td><td>${pct(a.neighbor_accuracy_by_cut[c].accuracy)}</td></tr>`).join("")}
    </table>`;
  document.getElementById("trained").textContent =
    `Trained on: ${D.model.trained_on.map(p => p.split("/").pop()).join(", ")}. OCR: ${D.model.ocr}. LM: ${D.model.lm}. Dataset: ${D.dataset}.`;
}

// Bottom of the anchor strip over the top of a candidate, at the seam. Images
// are exported 640px wide; vertical margins in % are relative to width, so the
// crop scales with the card.
function seamImgs(a, b) {
  const A = D.pieces[a], B = D.pieces[b], H = 40, W = A.strip[0];
  const crop = (id, y, cls) => `<div class="${cls}" style="position:relative;overflow:hidden;padding-top:${(100 * H / W).toFixed(2)}%">
      <img src="data/strips/${id}.jpg" alt="" style="position:absolute;left:0;top:0;width:100%;margin-top:${(-100 * y / W).toFixed(2)}%"></div>`;
  return crop(a, Math.max(0, A.bottom - H), "anchor-img") + crop(b, B.top, "");
}
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const tail = s => (s.length > 70 ? s.slice(-70) : s);
const head = s => (s.length > 70 ? s.slice(0, 70) : s);

main();
