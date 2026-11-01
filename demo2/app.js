// Scroll-driven replay of a real shredder run on Serbian pages (data/run.json,
// written by model1_reassembly/demos/export_demo2.py). Page copy is Serbian Latin; the toggle
// transliterates every text node to Cyrillic, except elements marked .nt.

const P = { intro: 0, grid: 1, cut: 2, mix: 3, edges: 4, order: 5, text: 6, assemble: 7, result: 8, findings: 9 };
const ease = x => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const pct = x => (x == null ? "–" : (100 * x).toFixed(1).replace(".", ",") + "%");
const num = (x, d = 1) => (x == null ? "–" : Number(x).toFixed(d).replace(".", ","));
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function rng(seed) { return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296); }

let D, strips = [], byId = new Map(), seams = [], blades = [], sections = [], L = {};

// ---------- transliteration ----------
const DIGRAPHS = [["Lj", "Љ"], ["LJ", "Љ"], ["lj", "љ"], ["Nj", "Њ"], ["NJ", "Њ"], ["nj", "њ"],
                  ["Dž", "Џ"], ["DŽ", "Џ"], ["dž", "џ"]];
const LETTERS = Object.fromEntries([..."ABVGDĐEŽZIJKLMNOPRSTĆUFHCČŠabvgdđežzijklmnoprstćufhcčš"]
  .map((c, i) => [c, "АБВГДЂЕЖЗИЈКЛМНОПРСТЋУФХЦЧШабвгдђежзијклмнопрстћуфхцчш"[i]]));
function toCyr(s) {
  for (const [a, b] of DIGRAPHS) s = s.split(a).join(b);
  return s.replace(/[A-Za-zĐđŽžĆćČčŠš]/g, c => LETTERS[c] ?? c);
}
const originals = new WeakMap();
let cyrillic = false;
function applyScript() {
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, {
    acceptNode: n => n.parentElement.closest(".nt, script, style, svg, #script-toggle")
      ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT });
  for (let n = walk.nextNode(); n; n = walk.nextNode()) {
    if (!originals.has(n)) originals.set(n, n.nodeValue);
    n.nodeValue = cyrillic ? toCyr(originals.get(n)) : originals.get(n);
  }
  document.documentElement.lang = cyrillic ? "sr-Cyrl" : "sr-Latn";
  document.getElementById("script-toggle").textContent = cyrillic ? "Latinica" : "Ћирилица";
  try { localStorage.setItem("script", cyrillic ? "cyr" : "lat"); } catch (e) {}
}

// ---------- setup ----------
async function main() {
  D = await (await fetch("data/run.json")).json();
  const bind = { n_pages: D.n_pages, n_pieces: D.n_pieces.toLocaleString("sr-RS"),
                 strip_mm: num(D.scenario.strip_mm ?? 4, 0), checkpoint: (D.checkpoint_step ?? "–").toLocaleString("sr-RS") };
  document.querySelectorAll("[data-bind]").forEach(el => (el.textContent = bind[el.dataset.bind] ?? ""));
  buildStrips();
  buildPanels();
  try { cyrillic = localStorage.getItem("script") === "cyr"; } catch (e) {}
  applyScript();
  document.getElementById("script-toggle").addEventListener("click", () => { cyrillic = !cyrillic; applyScript(); });
  addEventListener("resize", () => { layout(); measure(); frame(); });
  addEventListener("scroll", () => requestAnimationFrame(frame), { passive: true });
  layout(); measure(); frame();
}

function buildStrips() {
  const board = document.getElementById("board");
  D.pages.forEach((pg, pi) => {
    pg.strips.forEach((s, k) => {
      if (!s) return;
      const el = document.createElement("div");
      el.className = "strip";
      el.style.backgroundImage = `url(data/${pg.img})`;
      el.style.width = (s.x1 - s.x0) + "px";
      el.style.height = pg.h + "px";
      el.style.backgroundSize = `${pg.w}px ${pg.h}px`;
      el.style.backgroundPosition = `${-s.x0}px 0`;
      board.appendChild(el);
      const st = { id: s.id, el, page: pi, k, x0: s.x0, x1: s.x1, w: s.x1 - s.x0, h: pg.h };
      strips.push(st);
      byId.set(s.id, st);
    });
    const b = document.createElement("div");
    b.className = "blade";
    board.appendChild(b);
    blades.push(b);
  });
  D.sequence.forEach((s, i) => {
    if (!s.join) return;
    const el = document.createElement("div");
    el.className = "seam " + s.join;
    board.appendChild(el);
    seams.push({ el, a: D.sequence[i - 1].id, b: s.id });
  });
}

function area() {
  const W = innerWidth, H = innerHeight;
  if (W < 760) return { x: 10, y: 54, w: W - 20, h: H * 0.5 };
  const left = Math.min(660, W * 0.46);
  return { x: left, y: 60, w: W - left - 20, h: H - 80 };
}

function layout() {
  // pages share a width but not a height (some are landscape tables): size by the tallest
  const a = area(), pw = Math.max(...D.pages.map(p => p.w)), ph = Math.max(...D.pages.map(p => p.h));
  const n = D.pages.length, gap = 12;
  const intro = Math.max(0, D.pages.findIndex(p => p.h > p.w * 1.2));   // open on an ordinary portrait page
  const iph = D.pages[intro].h;
  let best = { s: 0 };
  const cells = n + 1;   // one spare cell: the solver's sequence can spill past n pages
  for (let c = 1; c <= cells; c++) {
    const r = Math.ceil(cells / c);
    const s = Math.min((a.w - (c - 1) * gap) / c / pw, (a.h - (r - 1) * gap) / r / ph);
    if (s > best.s) best = { s, c, r };
  }
  const { s, c, r } = best;
  const x0 = a.x + (a.w - (c * pw * s + (c - 1) * gap)) / 2, y0 = a.y + (a.h - (r * ph * s + (r - 1) * gap)) / 2;
  const cell = i => ({ x: x0 + (i % c) * (pw * s + gap), y: y0 + Math.floor(i / c) * (ph * s + gap) });
  const si = Math.min(a.w / pw, a.h / iph) * 0.92;
  const ix = a.x + (a.w - pw * si) / 2, iy = a.y + (a.h - iph * si) / 2;
  const R = rng(11);
  for (const st of strips) {
    const p = cell(st.page);
    st.grid = { x: p.x + st.x0 * s, y: p.y, s, r: 0 };
    st.intro = st.page === intro ? { x: ix + st.x0 * si, y: iy, s: si, r: 0 } : { ...st.grid };
    st.pile = { x: a.x + R() * (a.w - st.w * s), y: a.y + R() * (a.h - st.h * s), s, r: (R() - 0.5) * 50 };
    st.delay = R() * 0.35;
  }
  // The solver's sequence, flowed left to right into page-sized cells
  let ci = 0, cx = 0;
  for (const q of D.sequence) {
    const st = byId.get(q.id);
    if (!st) continue;
    if (cx + st.w > pw && cx > 0) { ci++; cx = 0; }
    const p = cell(ci);
    st.solved = { x: p.x + cx * s, y: p.y, s, r: 0 };
    st.solvedCell = ci;
    cx += st.w;
  }
  L = { s, si, cell, pw, ph, intro };
}

function measure() {
  sections = [...document.querySelectorAll(".step")].map(el => {
    const r = el.getBoundingClientRect();
    return { top: r.top + scrollY, h: r.height };
  });
}
function timeline() {
  const c = scrollY + innerHeight / 2;
  for (let i = 0; i < sections.length; i++)
    if (c < sections[i].top + sections[i].h || i === sections.length - 1) return i + clamp((c - sections[i].top) / sections[i].h);
  return 0;
}

const mix = (a, b, t) => ({ x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t), s: lerp(a.s, b.s, t), r: lerp(a.r, b.r, t) });
function place(st, v, op) {
  // element is w x h at scale 1; position its scaled box at (v.x, v.y)
  st.el.style.transform = `translate(${v.x + (st.w * v.s - st.w) / 2}px, ${v.y + (st.h * v.s - st.h) / 2}px) rotate(${v.r}deg) scale(${v.s})`;
  st.el.style.opacity = op;
}

function frame() {
  if (!D) return;
  const t = timeline();
  const zoom = ease(clamp((t - 0.55) / 0.9));
  const cut = clamp((t - P.cut - 0.1) / 0.6);
  const spread = ease(clamp((t - P.cut - 0.55) / 0.35));
  const scatter = clamp((t - P.mix - 0.05) / 0.8);
  const solve = clamp((t - P.assemble - 0.05) / 0.75);
  const focus = t >= P.edges - 0.3 && t < P.order;
  const ex = D.example, cand = new Set(ex ? ex.candidates.map(c => c.id) : []);

  D.pages.forEach((pg, i) => {
    const b = blades[i], p = L.cell(i);
    b.style.opacity = cut > 0 && cut < 1 && scatter === 0 ? 1 : 0;
    b.style.width = pg.w * L.s + "px";
    b.style.transform = `translate(${p.x}px, ${p.y + cut * pg.h * L.s}px)`;
  });

  for (const st of strips) {
    let v = mix(st.intro, st.grid, zoom);
    let op = st.page === L.intro ? 1 : zoom;
    v.x += spread * (st.k - 23) * 1.6;                       // strips part after the cut
    if (scatter > 0) v = mix({ ...st.grid, x: st.grid.x + (st.k - 23) * 1.6 }, st.pile, ease(clamp((scatter - st.delay) / 0.65)));
    if (solve > 0 && st.solved) v = mix(st.pile, st.solved, ease(clamp((solve - st.delay) / 0.65)));
    if (focus) op = st.id === ex?.anchor || cand.has(st.id) ? 1 : 0.2;
    st.el.classList.toggle("anchor", focus && st.id === ex?.anchor);
    st.el.classList.toggle("hl", focus && cand.has(st.id));
    place(st, v, op);
  }
  const on = clamp((solve - 0.85) / 0.15);
  for (const m of seams) {
    const a = byId.get(m.a), b = byId.get(m.b);
    if (!a?.solved || !b?.solved) continue;
    const same = a.solvedCell === b.solvedCell;
    m.el.style.height = (b.h * b.solved.s) + "px";
    m.el.style.transform = `translate(${b.solved.x - 1}px, ${b.solved.y}px)`;
    m.el.style.opacity = same ? on : 0;
  }
}

// ---------- panels ----------
function buildPanels() {
  const ex = D.example;
  if (ex) {
    const top = Math.max(...ex.candidates.map(c => c.score)), bottom = Math.min(...ex.candidates.map(c => c.score));
    document.getElementById("cands").innerHTML = ex.candidates.map((c, i) => `
      <div class="cand ${c.true ? "true" : ""}">
        <img src="data/${c.img}" alt="">
        <div class="val">#${i + 1} · ${num(c.score, 0)}</div>
        ${c.true ? '<span class="tag">pravi sused</span>' : ""}
      </div>`).join("");
  }
  const f = D.findings;
  const ex2 = f.lm_examples;
  if (ex2) {
    document.getElementById("lm-examples").innerHTML = ex2.foreign.slice(0, 3).map(([good, bad]) => {
      let i = 0; while (i < good.length && good[i] === bad[i]) i++;
      let j = 0; while (j < good.length - i && good[good.length - 1 - j] === bad[bad.length - 1 - j]) j++;
      const hl = s => esc(s.slice(0, i)) + "<mark>" + esc(s.slice(i, s.length - j)) + "</mark>" + esc(s.slice(s.length - j));
      return `<div class="lm"><div class="row"><span class="lbl">ispravno</span><span>${hl(good)}</span></div>
              <div class="row"><span class="lbl">tuđa traka</span><span>${hl(bad)}</span></div></div>`;
    }).join("") + `<p class="note">Na 400 ovakvih stvarnih redova iz državnih dokumenata, <span class="nt">Vrabac</span> je u 100% slučajeva izabrao ispravan red.</p>`;
  }

  const m = D.metrics, cal = m.join_calibration || {};
  const hi = cal["0.8-1.0"];
  document.getElementById("metrics").innerHTML = `
    <div class="big">${pct(m.neighbor_accuracy)}</div>
    <p>susednih traka spojeno tačno, na ${D.n_pieces.toLocaleString("sr-RS")} traka sa ${D.n_pages} neviđenih stranica.</p>
    <table>
      <tr><td>Tačni susedi</td><td>${pct(m.neighbor_accuracy)}</td></tr>
      <tr><td>Preciznost spojeva</td><td>${pct(m.join_precision)}</td></tr>
      <tr><td>Metrika iz literature</td><td>${pct(m.literature_accuracy)}</td></tr>
      <tr><td>Potpuno tačne stranice</td><td>${pct(m.perfect_page_rate)}</td></tr>
      ${hi ? `<tr><td>Spojevi sa poverenjem iznad 0,8 (n=${hi.n})</td><td>${pct(hi.accuracy)} tačno</td></tr>` : ""}
    </table>
    <p>Od 76 pogrešnih spojeva, 28 je između dve potpuno prazne trake (margine): takve trake su zamenljive i greška ne kvari čitljiv sadržaj. Preostalih 48 su prave greške.</p>
    <p class="note">Iskreno: trake su simulirane; model ivica je tek na pola učenja; tekstualna provera nije uključena; prazne margine su slične pa rešavač nadovezuje stranice jednu na drugu (zato grupisanje po stranicama još ne radi).</p>`;

  // Findings
  const tr = f.training || { loss: [], val: [] };
  const lastVal = tr.val.length ? tr.val[tr.val.length - 1] : null;
  const lit = (f.literature || []).map(r => `<tr><td class="nt">${esc(r.m)}</td><td>${num(r.d1)}%</td><td>${num(r.d2)}%</td></tr>`).join("");
  const lm = (f.lm_bakeoff || []).map(r => `<tr><td class="nt">${esc(r.m)}</td><td>${r.foreign}%</td><td>${r.next == null ? "–" : r.next + "%"}</td></tr>`).join("");
  const jev = f.jev ? `<p class="note">Hostovani <span class="nt">TypeSafe Jev</span> na istim stavkama: sledeći red ${pct(f.jev.jev?.next)} prema ${pct(f.jev.vrabac?.next)} za lokalni <span class="nt">Vrabac</span>.</p>` : "";
  document.getElementById("findings").innerHTML = `
    <div class="fcard"><h3>Učenje modela ivica</h3>
      ${sparkSVG(tr.loss, tr.val.map(v => v.same_page))}
      <p class="note">Gubitak (plavo) pada; tačnost na validaciji (zeleno) ${lastVal ? "je " + pct(lastVal.same_page) + " posle " + lastVal.step + " koraka" : "još nije izmerena"}. Validacija je na simuliranim srpskim stranicama.</p></div>
    <div class="fcard"><h3>Najbolji objavljeni rezultati (stvarno isečeni dokumenti)</h3>
      <table><tr><th>Metoda</th><th>Portugalski</th><th>Engleski</th></tr>${lit}</table>
      <p class="note">Od 2020. nema boljeg rezultata. Ništa nije objavljeno za ćirilicu, niti sa neuronskim jezičkim modelom.</p></div>
    <div class="fcard"><h3>Koji jezički model</h3>
      <table><tr><th>Model</th><th>Tuđa traka</th><th>Sledeći red (1 od 20)</th></tr>${lm}</table>${jev}</div>
    <div class="fcard"><h3>Rešavač</h3>
      <p>Za 95% ukupne tačnosti model ivica treba da pogodi pravog suseda u ≈95% slučajeva (≈90% ako su ocene kalibrisane). Kada je pola traka naopako, trgovački putnik daje 95% prema 71% za pohlepni metod. 50.000 traka se slaže za oko minut. Pregled 25% najnesigurnijih spojeva podiže tačnost sa 53% na 71% (stvarni podaci, ručno pravljene ivice).</p></div>
    <div class="fcard"><h3>Stvarni uslovi koje dodajemo</h3>
      <p>Trake koje nedostaju, presavijene i pocepane trake, okrugli pečati i potpisi preko više traka, više kopija istog dokumenta, stranice ubačene bočno, mrlje i gužvanje, skeniranje telefonom, tuđi papir u vreći.</p></div>
    <div class="fcard"><h3>Sledeći koraci</h3>
      <p>Završiti učenje modela ivica i kalibrisati ocene; poređenje sa objavljenim rezultatima na stvarnim trakama; uključiti tekstualnu proveru; grupisanje traka po stranicama; oštećeni test skup.</p></div>
    <p class="note">Skup podataka: ${D.corpus.train_pages} stranica za učenje, ${D.corpus.test_pages} zamrznutih za test, odvojenih po dokumentu. Sve radi lokalno.</p>`;
}

function sparkSVG(loss, val) {
  if (!loss.length) return "";
  const W = 520, H = 60;
  const pts = (arr, lo, hi) => arr.map((v, i) => `${(i / Math.max(1, arr.length - 1)) * W},${H - 4 - ((v - lo) / ((hi - lo) || 1)) * (H - 8)}`).join(" L");
  const lo = Math.min(...loss), hi = Math.max(...loss);
  const v = val.length > 1 ? `<path class="val" d="M${pts(val, Math.min(...val) - 0.02, 1)}"/>` : "";
  return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><path d="M${pts(loss, lo, hi)}"/>${v}</svg>`;
}

main();
