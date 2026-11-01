// "Isečeno nije uništeno": scroll story. Two layers share one timeline:
// the desk (DOM: typeset law excerpts, a camera that zooms to each article, a
// highlighter that marks it) and the canvas (real strips from data/story.json,
// written by model1_reassembly/demos/export_demo3.py: shredded, bagged, poured, scanned and
// reassembled in the solver's real order, every seam checked against truth).
// Copy is Serbian Latin; the toggle transliterates text nodes (default Cyrillic).

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const easeOut = t => 1 - Math.pow(1 - t, 3);
const span = (t, a, b) => clamp((t - a) / (b - a));
function rng(seed) { return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296); }
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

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
let cyrillic = true;
const T = s => (cyrillic ? toCyr(s) : s);
function applyScript() {
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, {
    acceptNode: n => n.parentElement.closest(".nt, script, style, #script-toggle")
      ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT });
  for (let n = walk.nextNode(); n; n = walk.nextNode()) {
    if (!originals.has(n)) originals.set(n, n.nodeValue);
    n.nodeValue = cyrillic ? toCyr(originals.get(n)) : originals.get(n);
  }
  document.documentElement.lang = cyrillic ? "sr-Cyrl" : "sr-Latn";
  document.getElementById("script-toggle").textContent = cyrillic ? "Latinica" : "Ћирилица";
  try { localStorage.setItem("script", cyrillic ? "cyr" : "lat"); } catch (e) {}
  measureDesk();
}

// ---------- state ----------
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
const world = document.getElementById("world");
const steps = [...document.querySelectorAll(".step")];
const SCENES = steps.map(s => s.dataset.scene);
const LAW = ["ustav", "arhiv16", "arhiv65", "kz328", "kz336"];
const HL_TIMING = { kz328b: ["kz328", 0.6, 0.85], kz336b: ["kz336", 0.6, 0.85], arhiv16b: ["arhiv16", 0.58, 0.85] };          // a second mark later in the same scene
let D, imgs = [], pageD = null, pileAtlas = null, his = [], hiClean = [], intacts = [], strips = [], W = 0, H = 0, dpr = 1, A = {}, G = {}, camKeys = {};

async function main() {
  try { cyrillic = localStorage.getItem("script") !== "lat"; } catch (e) {}
  document.getElementById("script-toggle").addEventListener("click", () => { cyrillic = !cyrillic; applyScript(); });
  D = await (await fetch("data/story.json")).json();
  const load = src => new Promise(r => { const im = new Image(); im.onload = () => r(im); im.src = src; });
  imgs = await Promise.all(D.pages.map(p => load(p.sprite)));
  intacts = await Promise.all(D.pages.map(p => load(p.intact)));
  his = await Promise.all(D.pages.map(p => load(p.hi)));
  hiClean = await Promise.all(D.pages.map(p => load(p.hiclean)));
  pageD = await load("data/page0_damaged.jpg");
  if (D.seam) seamImg = await load(D.seam.img);
  if (D.pile) pileAtlas = await load(D.pile.atlas);
  fillText();
  buildStrips();
  applyScript();
  addEventListener("resize", resize);
  resize();
  document.fonts && document.fonts.ready.then(resize);
  requestAnimationFrame(loop);
}

// "od 121 spoja", "od 124 spoja", "od 125 spojeva"
const spojGen = n => ((n % 10 >= 1 && n % 10 <= 4) && !(n % 100 >= 11 && n % 100 <= 14) ? "spoja" : "spojeva");

function fillText() {
  const pct = x => (100 * x).toFixed(1).replace(".", ",").replace(",0", "") + "%";
  document.getElementById("doc-list").textContent = D.pages.map(p => p.label).join("; ") + ".";
  document.getElementById("n-strips").textContent = D.pages.reduce((a, p) => a + p.strips.length, 0);
  document.getElementById("page-results").innerHTML = D.pages.map(p => {
    const wrong = p.seam_ok.filter(o => !o).length;
    return `<li><span>${p.label}</span><b class="nt">${pct(p.accuracy)}${wrong ? ` (${wrong} ✕)` : ""}</b></li>`;
  }).join("");
  document.getElementById("set-stats").textContent =
    "Na 59 simuliranih test stranica: prosečno 93,5% tačnih spojeva; nešto više od polovine stranica složeno je bez ijedne greške.";
  // the review claim is computed, not written by hand: is the least sure join (over all pages) a wrong one?
  const joins = D.pages.flatMap((p, pi) => p.margin.map((m, k) => ({ m, ok: p.seam_ok[k], pi, k })));
  joins.sort((a, b) => a.m - b.m);
  const wrong = joins.filter(j => !j.ok), first = wrong.length ? joins.indexOf(wrong[0]) + 1 : 0;
  const w0 = wrong[0], pg = w0 && D.pages[w0.pi];
  const what = w0 && pg.solved[w0.k] === pg.strips.length - 1 && pg.solved[w0.k + 1] === 0
    ? " Program je poslednju traku stranice stavio na početak." : "";
  document.getElementById("review-text").innerHTML = !wrong.length ? "Na ove tri stranice nema nijednog pogrešnog spoja."
    : `Na ove tri stranice od ${joins.length} ${spojGen(joins.length)} ${wrong.length === 1 ? "jedan je pogrešan" : wrong.length + " su pogrešna"}.${what} <b>${first === 1 ? "Taj spoj je prvi na listi za proveru." : `Prvi pogrešan je ${first}. na listi za proveru${first <= Math.ceil(joins.length * 0.1) ? ", među prvih 10% spojeva" : ""}.`}</b>`;
  G.review = w0 || joins[0];
  G.reviewRank = first || 1;
  if (D.pile) {                                                 // the scale card reads the run's own numbers
    const S = D.pile.stats;
    document.getElementById("pile-n").textContent = S.strips.toLocaleString("sr-RS");
    document.getElementById("pile-min").textContent = S.minutes;
    document.getElementById("pile-acc").textContent = (100 * S.true_joins_recovered_inked).toFixed(1).replace(".", ",") + "%";
  }
  const M = D.match, owner = [];
  D.pages.forEach((p, pi) => p.strips.forEach(() => owner.push(pi)));
  const links = M.nn.flatMap((row, i) => row.map(j => owner[i] === owner[j]));
  document.getElementById("web-stat").textContent =
    `Od ${links.length} veza između najsličnijih otisaka, ${Math.round(100 * links.filter(Boolean).length / links.length)}% spaja trake iste stranice.`;
}

function buildStrips() {
  const r = rng(7);
  D.pages.forEach((p, pi) => {
    const pos = new Array(p.strips.length);
    p.solved.forEach((i, k) => { pos[i] = k; });
    p.strips.forEach(([sx, w, h], i) => strips.push({
      p: pi, i, sx, w, h, k: pos[i], r1: r(), r2: r(), r3: r(), r4: r(), flip: r() < 0.45 }));
  });
  const order = strips.map((_, j) => j).sort(() => r() - 0.5);
  order.forEach((j, n) => { strips[j].slot = n; });
  // sort scene: each strip's fingerprint as a 1-px-wide image, its best right-hand neighbour,
  // a spot in its page's pile (a permutation, no overlaps), and when its link lights up (strongest first)
  const M = D.match;
  strips.forEach((s, j) => {
    Object.assign(s, { j, grp: M.grp[j], nx: M.nx[j], pn: M.pn[j], psim: M.psim[j] });
    const f = M.fp[j], c = document.createElement("canvas"); c.width = 1; c.height = f.length;
    const g = c.getContext("2d"), im = g.createImageData(1, f.length);
    for (let b = 0; b < f.length; b++) im.data.set([255, 238, 180, parseInt(f[b], 16) * 17], b * 4);
    g.putImageData(im, 0, 0); s.fpc = c;
  });
  D.pages.forEach((_, pi) => strips.filter(s => s.p === pi).sort(() => r() - 0.5).forEach((s, m) => { s.m = m; }));
  [...strips].sort((a, b) => b.pn - a.pn).forEach((s, i) => { s.la = 0.68 + 0.12 * i / strips.length; });
}

// ---------- desk camera ----------
function measureDesk() {
  if (!W) return;
  world.style.transform = "none";
  const wr = world.getBoundingClientRect();
  const rectOf = el => { const b = el.getBoundingClientRect();
    return { x: b.left - wr.left, y: b.top - wr.top, w: b.width, h: b.height }; };
  const wide = W > 820;
  const focus = { x: wide ? W * 0.68 : W * 0.5, y: wide ? H * 0.46 : H * 0.34, w: wide ? W * 0.5 : W * 0.92 };
  const all = [...document.querySelectorAll(".sheet")].map(rectOf);
  const bx = Math.min(...all.map(b => b.x)), by = Math.min(...all.map(b => b.y));
  const bw = Math.max(...all.map(b => b.x + b.w)) - bx, bh = Math.max(...all.map(b => b.y + b.h)) - by;
  const zAll = Math.min(W * (wide ? 0.62 : 0.95) / bw, H * (wide ? 0.86 : 0.36) / bh);
  camKeys.intro = { cx: bx + bw / 2, cy: by + bh / 2, z: zAll, r: 0, sx: wide ? W * 0.64 : W / 2, sy: wide ? H * 0.5 : H * 0.24 };
  camKeys.docs = { ...camKeys.intro, z: zAll * 0.8, sy: H * 0.56 };
  for (const s of steps) {
    if (!s.dataset.target) continue;
    const el = document.getElementById(s.dataset.target);
    const b = rectOf(el), sheet = el.closest(".sheet");
    const rot = -parseFloat(sheet.style.getPropertyValue("--r")) * Math.PI / 180;
    let z = Math.min(focus.w / b.w, H * 0.5 / b.h, 2.4), c = b;
    if (!wide) {                                                // phones: aim at the marked words, keep text legible
      const hl = el.querySelector(".hl");
      if (hl) c = rectOf(hl);
      z = Math.max(z, 0.95);
    }
    camKeys[s.dataset.scene] = { cx: c.x + c.w / 2, cy: c.y + c.h / 2, r: rot, sheet: sheet.id, z, sx: focus.x, sy: focus.y };
  }
}
function camAt(a, b, t) {
  const k = ease(t);
  return { cx: lerp(a.cx, b.cx, k), cy: lerp(a.cy, b.cy, k), r: lerp(a.r, b.r, k),
           z: Math.exp(lerp(Math.log(a.z), Math.log(b.z), k)), sx: lerp(a.sx, b.sx, k), sy: lerp(a.sy, b.sy, k) };
}

// ---------- layout of the strip scenes ----------
// centre of grid position k (0 = first inked strip) on page pi, in sprite pixels
const colX = (pi, k) => G.ml[pi] + (k + 0.5) * G.pitch;

function resize() {
  W = innerWidth; H = innerHeight; dpr = Math.min(2, devicePixelRatio || 1);
  cv.width = W * dpr; cv.height = H * dpr;
  const wide = W > 820;
  A = wide ? { x0: Math.max(W * 0.38, Math.min(W * 0.5, 520)), x1: W * 0.97, y0: H * 0.07, y1: H * 0.95 } : { x0: W * 0.04, x1: W * 0.96, y0: H * 0.05, y1: H * 0.6 };
  A.w = A.x1 - A.x0; A.h = A.y1 - A.y0; A.cx = (A.x0 + A.x1) / 2; A.cy = (A.y0 + A.y1) / 2;
  const P = D.pages, maxH = Math.max(...P.map(p => p.height));
  // pages are drawn as whole A4 sheets: width from the height (210 x 297 mm); the inked
  // strips sit on the shredder's 4 mm grid inside the page margins, so the paper shows
  // through where the cut took material from the strips' edges
  const pw = P.map(p => p.height * 210 / 297);
  G.pw = pw; G.maxH = maxH;
  G.pitch = 4 * 300 / 25.4 * 0.25;                               // 4 mm in sprite pixels
  G.ml = P.map((p, pi) => p.page_margin[0] * pw[pi]);
  // shredder scenes
  G.mouth = A.y0 + A.h * 0.7;
  G.kD = Math.min(A.h * 0.62 / maxH, A.w * 0.55 / Math.max(...pw));
  G.shredW = Math.max(...pw) * G.kD + 70;
  // pile
  const r = rng(11);
  for (const s of strips) {
    const gx = (r() + r() + r() - 1.5) / 1.5, gy = Math.abs(r() + r() - 1);      // a heap: dense middle, low and wide
    s.pile = { x: A.cx + gx * A.w * 0.4, y: A.y1 - A.h * 0.18 - gy * A.h * 0.42 * (1 - Math.abs(gx) * 0.6),
               r: (r() - 0.5) * 2.6 + (s.flip ? Math.PI : 0) };
  }
  G.kP = G.kD * 0.9;
  // scanner bed: two rows
  const N = strips.length, perRow = Math.ceil(N / 2), mw = Math.max(...strips.map(s => s.w));
  G.kS = Math.min((A.h * 0.84 / 2 - 16) / maxH, (A.w * 0.92) / (perRow * (mw + 3)));
  const rowW = perRow * (mw * G.kS + 3);
  G.bed = { x: A.cx - rowW / 2 - 14, y: A.cy - maxH * G.kS - 22, w: rowW + 28, h: 2 * maxH * G.kS + 44 };
  for (const s of strips) {
    const row = s.slot < perRow ? 0 : 1, col = s.slot % perRow;
    s.scan = { x: G.bed.x + 14 + col * (mw * G.kS + 3) + mw * G.kS / 2,
               y: G.bed.y + 14 + row * (maxH * G.kS + 16) + s.h * G.kS / 2, r: 0 };
  }
  // final pages side by side
  const gap = 24, total = pw.reduce((a, b) => a + b, 0);
  G.kF = Math.min(A.h * 0.84 / maxH, (A.w - 2 * gap) / total);
  let x = A.cx - (total * G.kF + 2 * gap) / 2;
  G.slots = P.map((p, pi) => { const o = { x, y: A.cy - maxH * G.kF / 2, w: pw[pi] * G.kF, h: p.height * G.kF };
                               x += o.w + gap; return o; });
  for (const s of strips) {
    const p = P[s.p], sl = G.slots[s.p];
    s.final = { x: sl.x + colX(s.p, s.k) * G.kF, y: sl.y + (p.dy_solved[s.k] + s.h / 2) * G.kF, r: 0 };
    const n = p.strips.length;                                 // its page's pile, lines at the solver's heights
    s.match = { x: sl.x + (s.m + 0.5) * sl.w / n, y: sl.y + (p.dy_solved[s.k] + s.h / 2) * G.kF, r: 0 };
    s.fpPose = s.match;
    if (s.grp < 0) s.match = s.fpPose = { x: A.cx, y: A.cy + maxH * G.kF / 2 + 16, r: Math.PI / 2 };  // no fingerprint: lies aside
    else if (s.grp !== s.p) { const o = G.slots[s.grp]; s.fpPose = { x: o.x + o.w + 9, y: s.match.y, r: 0.05 }; }
  }
  G.top = A.cy - maxH * G.kF / 2; G.base = A.cy + maxH * G.kF / 2;
  pileLayout();
  webLayout();
  measureDesk();
  measureSteps();
}

// ---------- drawing helpers ----------
function strip(s, x, y, r, k, a = 1, img = imgs[s.p]) {
  if (a <= 0) return;
  ctx.save(); ctx.globalAlpha = a; ctx.translate(x, y); ctx.rotate(r);
  ctx.fillStyle = "rgba(0,0,0,.28)"; ctx.fillRect(-s.w * k / 2 + 1, -s.h * k / 2 + 1.5, s.w * k, s.h * k);   // cheap shadow
  ctx.drawImage(img, s.sx, 0, s.w, s.h, -s.w * k / 2, -s.h * k / 2, s.w * k, s.h * k);
  ctx.restore();
}
function lerpPose(a, b, t) { return { x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t), r: lerp(a.r, b.r, t) }; }

function bagPath(w, h, tie) {
  // a bin bag: wide, slightly lumpy body sagging at the bottom; the neck gathers as `tie` goes to 1
  const neck = lerp(w * 0.46, w * 0.13, tie), top = -h * 0.5, shoulder = top + lerp(h * 0.04, h * 0.1, tie);
  const p = new Path2D();
  p.moveTo(-neck, top);
  p.bezierCurveTo(-neck - w * 0.02, shoulder, -w * 0.5, shoulder, -w * 0.52, top + h * 0.38);
  p.bezierCurveTo(-w * 0.56, top + h * 0.62, -w * 0.5, top + h * 0.9, -w * 0.3, top + h * 0.97);
  p.bezierCurveTo(-w * 0.12, top + h * 1.02, w * 0.14, top + h * 1.01, w * 0.32, top + h * 0.96);
  p.bezierCurveTo(w * 0.52, top + h * 0.88, w * 0.57, top + h * 0.6, w * 0.53, top + h * 0.36);
  p.bezierCurveTo(w * 0.5, shoulder, neck + w * 0.02, shoulder, neck, top);
  p.closePath();
  return p;
}
function drawBag(x, y, w, h, rot, tie, a = 1, tag = 0) {
  if (a <= 0) return;
  ctx.save(); ctx.globalAlpha = a; ctx.translate(x, y); ctx.rotate(rot);
  const g = ctx.createLinearGradient(-w * .6, 0, w * .6, 0);
  g.addColorStop(0, "#111215"); g.addColorStop(.35, "#1f2125"); g.addColorStop(.5, "#25272b");
  g.addColorStop(.7, "#1a1b1e"); g.addColorStop(1, "#0e0f11");
  const path = bagPath(w, h, tie);
  ctx.shadowColor = "rgba(0,0,0,.6)"; ctx.shadowBlur = 30; ctx.shadowOffsetY = 14;
  ctx.fillStyle = g; ctx.fill(path); ctx.shadowColor = "transparent";
  ctx.save(); ctx.clip(path);                                  // plastic: pleats from the neck, soft sheen
  const neckX = lerp(w * 0.46, w * 0.13, tie);
  for (let i = 0; i < 11; i++) {
    const f = i / 10 - 0.5, x0 = f * 2 * neckX, x1 = f * w * 1.05;
    ctx.strokeStyle = i % 2 ? "rgba(255,255,255,.035)" : "rgba(0,0,0,.22)"; ctx.lineWidth = i % 2 ? 1.6 : 2.6;
    ctx.beginPath(); ctx.moveTo(x0, -h * .5);
    ctx.bezierCurveTo(x0 + f * 30, -h * .2, x1 - f * 40, h * .1, x1 + Math.sin(i * 3.1) * 14, h * .48); ctx.stroke();
  }
  const sh = ctx.createRadialGradient(-w * .18, -h * .05, 4, -w * .18, -h * .05, w * .45);
  sh.addColorStop(0, "rgba(255,255,255,.05)"); sh.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = sh; ctx.fill(path);
  ctx.restore();
  if (tie < 0.9) {                                            // open mouth
    ctx.fillStyle = "#050506"; ctx.beginPath();
    ctx.ellipse(0, -h * 0.5, lerp(w * 0.46, w * 0.13, tie), 9 * (1 - tie) + 1, 0, 0, Math.PI * 2); ctx.fill();
  }
  if (tie > 0.5) {                                            // the knot
    const k = (tie - 0.5) * 2;
    const kg = ctx.createLinearGradient(-w * 0.2, -h * 0.5 - 40, w * 0.2, -h * 0.5);
    kg.addColorStop(0, "#5b6068"); kg.addColorStop(0.5, "#2c2f35"); kg.addColorStop(1, "#15171a");
    ctx.fillStyle = kg; ctx.beginPath();
    ctx.ellipse(-w * 0.09 * k, -h * 0.5 - 22 * k, w * 0.1 * k, 14 * k, -0.7, 0, Math.PI * 2);
    ctx.ellipse(w * 0.1 * k, -h * 0.5 - 20 * k, w * 0.09 * k, 13 * k, 0.8, 0, Math.PI * 2);
    ctx.ellipse(0, -h * 0.5 - 6 * k, w * 0.1 * k, 10 * k, 0, 0, Math.PI * 2); ctx.fill();
  }
  if (tag > 0) drawTag(w * 0.12, -h * 0.5 - 6, tag);
  ctx.restore();
}
function drawTag(x, y, a) {
  ctx.save(); ctx.globalAlpha *= a; ctx.translate(x, y); ctx.rotate(0.18);
  ctx.strokeStyle = "#c9b98f"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(26, 40); ctx.stroke();
  ctx.translate(26, 40); ctx.rotate(-0.1);
  ctx.fillStyle = "#efe2bf"; ctx.shadowColor = "rgba(0,0,0,.45)"; ctx.shadowBlur = 12; ctx.shadowOffsetY = 5;
  ctx.beginPath(); ctx.roundRect(0, 0, 190, 128, 6); ctx.fill(); ctx.shadowColor = "transparent";
  ctx.fillStyle = "#c8372d"; ctx.fillRect(0, 0, 190, 30);
  ctx.fillStyle = "#fff"; ctx.font = "700 15px 'IBM Plex Sans', sans-serif"; ctx.fillText(T("UZORAK · SIMULACIJA"), 12, 20);
  ctx.fillStyle = "#3b352a"; ctx.font = "500 12.5px 'IBM Plex Mono', monospace";
  [T("Stranica: 3"), T("Traka: 4 mm"), T("Izvor: javni"), T("dokumenti")]
    .forEach((s, i) => ctx.fillText(s, 12, 52 + i * 19));
  ctx.restore();
}
function drawShredder(x, y, w, a) {
  if (a <= 0) return;
  ctx.save(); ctx.globalAlpha = a;
  const g = ctx.createLinearGradient(0, y - 30, 0, y + 24);
  g.addColorStop(0, "#3a3e45"); g.addColorStop(.45, "#5a5f68"); g.addColorStop(.5, "#1a1c20"); g.addColorStop(1, "#2a2d33");
  ctx.shadowColor = "rgba(0,0,0,.55)"; ctx.shadowBlur = 20; ctx.shadowOffsetY = 8;
  ctx.fillStyle = g; ctx.beginPath(); ctx.roundRect(x - w / 2, y - 30, w, 54, 10); ctx.fill();
  ctx.shadowColor = "transparent";
  ctx.fillStyle = "#050506"; ctx.fillRect(x - w / 2 + 22, y - 2, w - 44, 4);          // the slot
  ctx.fillStyle = "#4ade80"; ctx.beginPath(); ctx.arc(x + w / 2 - 18, y - 16, 3.2, 0, 7); ctx.fill();
  ctx.fillStyle = "rgba(255,255,255,.12)"; ctx.fillRect(x - w / 2 + 10, y - 27, w - 20, 2);
  ctx.restore();
}

// ---------- the magnifier: real damaged strips under a lens ----------
const DAMAGE_TEXT = {
  wrinkle: ["izgužvana", "ivice su i dalje tu"],
  stain: ["umrljana kafom", "ivice su i dalje tu"],
  stamp: ["pečat preko traka", "i pomaže: nastavlja se s trake na traku"],
};
const BED_BLUE = "#2a568c";
function drawMagnified(lx, ly, R, M, target) {
  // a real magnifier: the strips on the bed under the lens, drawn M times larger from
  // the high-resolution sprites (page 0 shows its simulated damage here, as on the bed)
  ctx.save(); ctx.beginPath(); ctx.arc(lx, ly, R, 0, 7); ctx.clip();
  ctx.fillStyle = BED_BLUE; ctx.fillRect(lx - R, ly - R, 2 * R, 2 * R);
  const k = G.kS;
  for (const s of strips) {
    const q = s.scan, hw = s.w * k * M / 2, hh = s.h * k * M / 2;
    const cx = lx + (q.x - lx) * M, cy = ly + (q.y - ly) * M;
    if (cx + hw < lx - R || cx - hw > lx + R || cy + hh < ly - R || cy - hh > ly + R) continue;
    const [hx, w, h] = D.pages[s.p].hi_strips[s.i];
    ctx.drawImage(his[s.p], hx, 0, w, h, cx - hw, cy - hh, 2 * hw, 2 * hh);
    if (s === target) {                                                     // the strip we are looking at
      ctx.strokeStyle = "rgba(255,225,77,.9)"; ctx.lineWidth = 2.5;
      ctx.strokeRect(cx - hw - 2, cy - hh - 2, 2 * hw + 4, 2 * hh + 4);
    }
  }
  const gl = ctx.createRadialGradient(lx - R * 0.45, ly - R * 0.5, 1, lx - R * 0.3, ly - R * 0.35, R * 1.1);
  gl.addColorStop(0, "rgba(255,255,255,.28)"); gl.addColorStop(0.35, "rgba(255,255,255,.04)"); gl.addColorStop(1, "rgba(0,0,0,.2)");
  ctx.fillStyle = gl; ctx.fillRect(lx - R, ly - R, 2 * R, 2 * R);
  ctx.restore();
}
function drawLensFrame(x, y, R) {
  ctx.save(); ctx.translate(x, y); ctx.rotate(Math.PI * 0.25);              // handle
  const hg = ctx.createLinearGradient(0, -R * 0.13, 0, R * 0.13);
  hg.addColorStop(0, "#3b2a1e"); hg.addColorStop(0.5, "#6b4b33"); hg.addColorStop(1, "#2a1d14");
  ctx.fillStyle = "rgba(0,0,0,.35)"; ctx.beginPath(); ctx.roundRect(R * 1.06, -R * 0.08, R * 1.15, R * 0.24, R * 0.1); ctx.fill();
  ctx.fillStyle = hg; ctx.beginPath(); ctx.roundRect(R * 1.02, -R * 0.12, R * 1.15, R * 0.24, R * 0.1); ctx.fill();
  ctx.fillStyle = "#9a9ea6"; ctx.fillRect(R * 0.92, -R * 0.14, R * 0.16, R * 0.28);
  ctx.restore();
  const rg = ctx.createLinearGradient(x - R, y - R, x + R, y + R);
  rg.addColorStop(0, "#e4e6ea"); rg.addColorStop(0.5, "#5d6169"); rg.addColorStop(1, "#c3c7cd");
  ctx.lineWidth = R * 0.09; ctx.strokeStyle = rg; ctx.beginPath(); ctx.arc(x, y, R * 1.03, 0, 7); ctx.stroke();
}
function drawDamageTour(t) {
  const stops = (D.damage || []).map(d => {
    const s = strips.find(o => o.p === 0 && o.i === d.i), k = G.kS;
    return { x: s.scan.x, y: s.scan.y - s.h * k / 2 + d.y * s.h * k, kind: d.kind, s };
  });
  if (!stops.length) return;
  const b = G.bed, m = stops.length, R = Math.min(A.w, A.h) * (W > 820 ? 0.19 : 0.23);
  const f = clamp(t / 0.75) * m, i = Math.min(m - 1, Math.floor(f)), u = f - i;
  const to = stops[i], from = i ? stops[i - 1] : { x: b.x + b.w + R * 1.5, y: b.y - R };
  const mv = ease(clamp(u / 0.3));
  const x = lerp(from.x, to.x, mv), y = lerp(from.y, to.y, mv);
  const lensA = 1 - span(t, 0.75, 0.8);
  if (lensA > 0) {
    ctx.save(); ctx.globalAlpha = lensA;
    ctx.fillStyle = "rgba(10,12,16,.35)"; ctx.fillRect(b.x, b.y, b.w, b.h);
    drawMagnified(x, y, R, 5, mv > 0.95 ? to.s : null);
    drawLensFrame(x, y, R);
    ctx.restore();
    const [title, sub] = DAMAGE_TEXT[to.kind] || ["", ""];
    const la = span(u, 0.3, 0.45) * lensA, left = x > A.cx;
    if (la > 0) {
      ctx.save(); ctx.globalAlpha = la; ctx.textAlign = left ? "right" : "left";
      const tx = left ? x - R * 1.2 : x + R * 1.2;
      ctx.fillStyle = "rgba(10,12,16,.75)";
      ctx.font = `italic 700 ${Math.round(R * 0.22)}px 'Playfair Display', serif`;
      const w1 = ctx.measureText(T(title)).width;
      ctx.font = `500 ${Math.round(R * 0.12)}px 'IBM Plex Sans', sans-serif`;
      const w2 = ctx.measureText(T(sub)).width, bw = Math.max(w1, w2) + R * 0.24;
      ctx.beginPath(); ctx.roundRect(left ? tx - bw + R * 0.12 : tx - R * 0.12, y - R * 0.3, bw, R * 0.56, 8); ctx.fill();
      ctx.fillStyle = "#fff"; ctx.font = `italic 700 ${Math.round(R * 0.22)}px 'Playfair Display', serif`;
      ctx.fillText(T(title), tx, y - R * 0.05);
      ctx.fillStyle = "#ffe14d"; ctx.font = `500 ${Math.round(R * 0.12)}px 'IBM Plex Sans', sans-serif`;
      ctx.fillText(T(sub), tx, y + R * 0.16);
      ctx.restore();
    }
  }
  const sa = span(t, 0.8, 0.86);                                            // the rubber stamp
  if (sa > 0) {
    ctx.save(); ctx.fillStyle = `rgba(8,9,12,${0.6 * sa})`; ctx.fillRect(b.x - 16, b.y - 16, b.w + 32, b.h + 32); ctx.restore();
    const sc = reduced ? 1 : lerp(1.7, 1, easeOut(sa));
    ctx.font = "900 100px 'Playfair Display', serif";
    const fs = Math.min(130, 100 * b.w * 0.78 / (ctx.measureText(T("NEMA VEZE.")).width + 90));   // fits the bed
    ctx.save(); ctx.globalAlpha = Math.min(1, sa * 2); ctx.translate(b.x + b.w / 2, b.y + b.h / 2);
    ctx.rotate(-0.1); ctx.scale(sc, sc);
    ctx.font = `900 ${fs}px 'Playfair Display', serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    const label = T("NEMA VEZE."), w = ctx.measureText(label).width + fs * 0.9, h = fs * 1.55;
    ctx.fillStyle = "rgba(255,80,60,.12)"; ctx.fillRect(-w / 2, -h / 2, w, h);
    ctx.strokeStyle = "#ff5a45"; ctx.lineWidth = fs * 0.09; ctx.strokeRect(-w / 2, -h / 2, w, h);
    ctx.lineWidth = fs * 0.03; ctx.strokeRect(-w / 2 + fs * 0.16, -h / 2 + fs * 0.16, w - fs * 0.32, h - fs * 0.32);
    ctx.fillStyle = "#ff5a45"; ctx.fillText(label, 0, fs * 0.05);
    ctx.globalCompositeOperation = "destination-out";                      // a little worn ink
    const r = rng(5);
    for (let k = 0; k < 70; k++) { ctx.globalAlpha = 0.18 * r(); ctx.fillRect((r() - .5) * w, (r() - .5) * h, 2 + r() * 4, 1 + r() * 2); }
    ctx.restore();
  }
}

function drawRead(t, fade) {
  // the law page grows from its slot, its seams fade, and a curtain reveals the
  // original page (before shredding) under the reassembled one
  const P0 = D.pages[0], hi = hiClean[0], hs = P0.hi_strips;
  const tw = G.pw[0] * 2, th = hi.height;                                // hi sprites are 2x
  const kb = Math.min(A.h * 0.9 / th, A.w * 0.92 / tw);
  const big = { x: A.cx - tw * kb / 2, y: A.cy - th * kb / 2, k: kb };
  const sl = G.slots[0], from = { x: sl.x, y: sl.y, k: G.kF / 2 };      // hi sprites are 2x the slot sprites
  const u = ease(span(t, 0, 0.25)), c = { x: lerp(from.x, big.x, u), y: lerp(from.y, big.y, u), k: lerp(from.k, big.k, u) };
  ctx.save(); ctx.globalAlpha = fade;
  for (const s of strips) if (s.p !== 0) strip(s, s.final.x, s.final.y, 0, G.kF, 1 - u);
  ctx.fillStyle = `rgba(10,11,14,${0.6 * u})`; ctx.fillRect(0, 0, W, H);
  ctx.shadowColor = "rgba(0,0,0,.55)"; ctx.shadowBlur = 40 * u; ctx.shadowOffsetY = 16 * u;
  ctx.fillStyle = "#fbfaf6"; ctx.fillRect(c.x, c.y, tw * c.k, th * c.k); ctx.shadowColor = "transparent";
  const seams = [];
  P0.solved.forEach((i, k) => {
    const [hx, w, h] = hs[i], cx = c.x + colX(0, k) * 2 * c.k;
    ctx.drawImage(hi, hx, 0, w, h, cx - w * c.k / 2, c.y + P0.dy_solved[k] * 2 * c.k, w * c.k, h * c.k);
    seams.push(c.x + (G.ml[0] + (k + 1) * G.pitch) * 2 * c.k);
  });
  const seamA = 1 - span(t, 0.3, 0.45);                                   // the seam marks go away
  if (seamA > 0) {
    ctx.fillStyle = `rgba(56,178,106,${seamA})`;
    seams.slice(0, -1).forEach(sx => ctx.fillRect(sx - 1, c.y - 12, 2, 8));
  }
  const wipe = ease(span(t, 0.5, 0.85));                                  // the original, under a curtain
  const pw = tw * c.k, ph = th * c.k, dx = c.x + pw * (1 - wipe);
  if (wipe > 0) {
    ctx.save(); ctx.beginPath(); ctx.rect(dx, c.y - 2, c.x + pw - dx, ph + 4); ctx.clip();
    ctx.fillStyle = "#fff"; ctx.fillRect(c.x, c.y, pw, ph);
    ctx.drawImage(intacts[0], c.x, c.y, pw, ph);
    ctx.restore();
    ctx.fillStyle = "#ffe14d"; ctx.fillRect(dx - 1.5, c.y - 22, 3, ph + 44);
    const fs = Math.max(12, Math.round(Math.min(18, pw * 0.035)));
    ctx.font = `600 ${fs}px 'IBM Plex Sans', sans-serif`; ctx.textBaseline = "bottom";
    ctx.fillStyle = "#ffe14d";
    ctx.textAlign = "right"; ctx.fillText(T("← složeno iz traka"), dx - 10, c.y - 6);
    ctx.textAlign = "left"; ctx.fillText(T("original →"), dx + 10, c.y - 6);
  }
  ctx.restore();
}

// ---------- the seam under the microscope (scene "match") ----------
// D.seam (export_demo3.py: seam_closeup): one real strip of page 1 with its left neighbour,
// then at its right edge the three best-scoring wrong candidates and the true neighbour,
// at scan resolution. Scores are the model's raw edge similarity (S_edge), unedited.
let seamImg = null;
const SEAM = { open: 0.04, c0: 0.14, dc: 0.15, out: 0.76 };          // beats in the scene's t
const backOut = u => 1 + 2.7 * Math.pow(u - 1, 3) + 1.7 * Math.pow(u - 1, 2);

function seamLayout() {
  const S = D.seam, cw = Math.max(...S.cands.map(c => c.w)), wide = W > 820, gap = wide ? 40 : 12;
  const mag = Math.min(A.h * 0.78 / S.h, A.w * 0.52 / (S.left_w + 1.5 * cw), 3.2);
  const fw = (S.left_w + 1.5 * cw) * mag, fh = S.h * mag, mw = Math.min(A.w - fw - gap, 300);
  const x = A.cx - (fw + gap + mw) / 2, y = A.cy - fh / 2 + (wide ? 0 : 8);
  return { mag, fw, fh, x, y, mx: x + fw + gap, mw, fs: wide ? 13 : 10.5 };
}
function outlineStrip(s, q, a, color = "#ffe14d") {
  if (a <= 0) return;
  ctx.save(); ctx.globalAlpha = a; ctx.translate(q.x, q.y); ctx.rotate(q.r);
  ctx.strokeStyle = color; ctx.lineWidth = 2;
  ctx.strokeRect(-s.w * q.k / 2 - 3, -s.h * q.k / 2 - 3, s.w * q.k + 6, s.h * q.k + 6);
  ctx.restore();
}
function label(text, x, y, size, color, align = "left", weight = 600, a = 1) {
  if (a <= 0) return;
  ctx.save(); ctx.globalAlpha *= a; ctx.textAlign = align; ctx.fillStyle = color;
  ctx.shadowColor = "rgba(0,0,0,.8)"; ctx.shadowBlur = 8;
  ctx.font = `${weight} ${size}px 'IBM Plex Sans', sans-serif`; ctx.fillText(T(text), x, y);
  ctx.restore();
}

function drawSeam(t, poseAt) {
  const S = D.seam;
  if (!S || !seamImg) return;
  const L = seamLayout(), sA = strips.find(s => s.p === 0 && s.i === S.k), sB = strips.find(s => s.p === 0 && s.i === S.k + 1);
  const open = reduced ? +(t > SEAM.open) : ease(span(t, SEAM.open, SEAM.open + 0.08));
  const vis = 1 - span(t, SEAM.out, SEAM.out + 0.07);
  // the chosen strip lights up on the bed; later it and its true neighbour are followed into the sort
  const qa = poseAt(sA);
  outlineStrip(sA, qa, span(t, 0, 0.04) * (1 - open * vis));
  if (t > SEAM.out) { const f = span(t, SEAM.out, SEAM.out + 0.04) * (1 - span(t, 0.96, 1));
                      outlineStrip(sA, qa, f); outlineStrip(sB, poseAt(sB), f); }
  if (open <= 0 || vis <= 0) return drawClusterLabels(t);
  ctx.save(); ctx.fillStyle = `rgba(12,13,16,${0.82 * open * vis})`; ctx.fillRect(0, 0, W, H); ctx.restore();
  // the frame grows out of the strip on the bed
  const fx = lerp(qa.x - sA.w * qa.k / 2, L.x, open), fy = lerp(qa.y - sA.h * qa.k / 2, L.y, open);
  const fw = lerp(sA.w * qa.k, L.fw, open), fh = lerp(sA.h * qa.k, L.fh, open), m = fh / S.h, seamX = fx + S.left_w * m;
  ctx.save(); ctx.globalAlpha = vis;
  ctx.shadowColor = "rgba(0,0,0,.6)"; ctx.shadowBlur = 30; ctx.shadowOffsetY = 12;
  ctx.fillStyle = "#26282d"; ctx.beginPath(); ctx.roundRect(fx, fy, fw, fh, 6); ctx.fill();
  ctx.shadowColor = "transparent";
  ctx.save(); ctx.clip(); ctx.imageSmoothingQuality = "high"; ctx.globalAlpha = vis * span(open, 0.5, 1);
  ctx.drawImage(seamImg, 0, 0, S.left_w, S.h, fx, fy, S.left_w * m, fh);
  const ticks = span(t, SEAM.open + 0.07, SEAM.open + 0.09) * (1 - span(t, SEAM.c0, SEAM.c0 + 0.02));
  ctx.fillStyle = `rgba(255,190,0,${0.85 * ticks})`;                    // where A's right edge cuts letters
  for (const [y0, y1] of S.a_runs) ctx.fillRect(seamX - 4, fy + y0 * m, 4, (y1 - y0) * m);
  let cur = null;                                                      // the candidate now at the edge
  S.cands.forEach((c, i) => {
    const b0 = SEAM.c0 + i * SEAM.dc, last = i === S.cands.length - 1;
    const inn = reduced ? +(t >= b0) : span(t, b0, b0 + 0.06);
    const out = last ? 0 : reduced ? +(t >= b0 + SEAM.dc) : span(t, b0 + SEAM.dc - 0.03, b0 + SEAM.dc);
    if (inn <= 0 || out >= 1) return;
    let dx = 0, dy = 0;
    if (!reduced) {
      dx = c.ok ? lerp(fw * 0.7, 10, ease(span(inn, 0, 0.7))) * (1 - backOut(span(inn, 0.8, 1)))   // waits, then clicks
                : (1 - ease(inn)) * fw * 0.7;
      const hunt = span(t, b0 + 0.05, b0 + 0.09);                      // the model tries it higher and lower
      dy = (hunt > 0 && hunt < 1 ? Math.sin(hunt * 14) * (1 - hunt) * 9 * m : 0) + ease(out) * fh * 0.15;
    }
    ctx.globalAlpha = vis * (1 - out);
    ctx.drawImage(seamImg, c.x, 0, c.w, S.h, seamX + dx, fy + dy, c.w * m, fh);
    if (inn >= 1 && out < 0.3) cur = { c, i, b0 };
  });
  if (cur && cur.c.ok && !reduced) {                                   // the click: a flash along the seam
    const f = 1 - span(t, cur.b0 + 0.06, cur.b0 + 0.1);
    ctx.globalAlpha = vis * f; ctx.fillStyle = "#fff"; ctx.shadowColor = "#ffe14d"; ctx.shadowBlur = 18;
    ctx.fillRect(seamX - 1.5, fy, 3, fh); ctx.shadowColor = "transparent";
  }
  ctx.restore();
  ctx.lineWidth = 7; ctx.strokeStyle = "#1b1d22"; ctx.beginPath(); ctx.roundRect(fx, fy, fw, fh, 6); ctx.stroke();
  ctx.restore();
  const la = vis * span(open, 0.8, 1);
  label(t < SEAM.c0 ? (W > 820 ? "Desna ivica jedne trake, uveličano" : "Desna ivica, uveličano") : "Koja traka ide desno?", fx, fy - 12, L.fs + 1, "#fff", "left", 600, la);
  if (t < SEAM.c0) label("žuto: presečena slova", fx, fy + fh + 20, L.fs, "#ffbe00", "left", 500, la * ticks);
  if (cur) {
    const ok = cur.c.ok, mark = ok ? "#38b26a" : "#d8423a";
    ctx.save(); ctx.globalAlpha = la; ctx.fillStyle = mark;            // seam marks above and below the frame
    ctx.beginPath(); ctx.moveTo(seamX - 6, fy - 4); ctx.lineTo(seamX + 6, fy - 4); ctx.lineTo(seamX, fy + 6); ctx.fill();
    ctx.beginPath(); ctx.moveTo(seamX - 6, fy + fh + 4); ctx.lineTo(seamX + 6, fy + fh + 4); ctx.lineTo(seamX, fy + fh - 6); ctx.fill();
    ctx.restore();
    label(ok ? "slova se spajaju" : "slova se ne nastavljaju", fx, fy + fh + 22, L.fs + 1, mark, "left", 700, la);
  }
  drawMeter(t, L, la * span(t, SEAM.c0, SEAM.c0 + 0.03));
}

function drawMeter(t, L, a) {
  const S = D.seam, fs = L.fs, rowH = Math.min(44, L.fh / 7), top = L.y + fs + 8;
  const max = Math.ceil(Math.max(...S.cands.map(c => c.score)) / 500) * 500;
  const bx = L.mx + fs * 2.6, bw = L.mw - fs * 6.4, X = v => bx + bw * v / max;
  ctx.save(); ctx.globalAlpha = a; ctx.fillStyle = "rgba(20,21,25,.92)";
  ctx.beginPath(); ctx.roundRect(L.mx - 12, L.y - fs - 14, L.mw + 24, top + 30 + (S.cands.length + 1.6) * rowH - L.y, 8); ctx.fill(); ctx.restore();
  label("Ocena programa", L.mx, L.y, fs + 1, "#fff", "left", 700, a);
  label("koliko se ivice poklapaju", L.mx, L.y + fs + 4, fs, "rgba(255,255,255,.6)", "left", 400, a);
  S.cands.forEach((c, i) => {
    const b0 = SEAM.c0 + i * SEAM.dc, fill = reduced ? +(t >= b0 + 0.06) : easeOut(span(t, b0 + 0.06, b0 + 0.1));
    if (fill <= 0) return;
    const y = top + 14 + i * rowH, now = t < b0 + SEAM.dc || i === S.cands.length - 1;
    const col = c.ok && fill >= 1 ? "#38b26a" : now ? "#ffe14d" : "rgba(255,255,255,.35)";
    ctx.save(); ctx.globalAlpha = a;
    ctx.fillStyle = "rgba(255,255,255,.08)"; ctx.fillRect(bx, y, bw, rowH * 0.45);
    ctx.fillStyle = col; ctx.fillRect(bx, y, (X(c.score) - bx) * fill, rowH * 0.45);
    ctx.restore();
    label(`#${c.rank}`, L.mx, y + rowH * 0.4, fs, col, "left", 700, a);
    label(Math.round(c.score * fill).toLocaleString("sr-Latn"), bx + bw + 6, y + rowH * 0.4, fs, col, "left", 500, a);
  });
  const ma = a * span(t, SEAM.c0 + 0.06, SEAM.c0 + 0.1), yb = top + 14 + S.cands.length * rowH;
  ctx.save(); ctx.globalAlpha = ma; ctx.strokeStyle = "rgba(255,255,255,.5)"; ctx.setLineDash([3, 4]);
  ctx.beginPath(); ctx.moveTo(X(S.median), top + 6); ctx.lineTo(X(S.median), yb); ctx.stroke(); ctx.restore();
  label(`prosek svih ${S.n_pool} traka`, X(S.median), yb + fs + 4, fs, "rgba(255,255,255,.6)", "center", 400, ma);
  const end = S.cands.length - 1, fa = a * span(t, SEAM.c0 + end * SEAM.dc + 0.1, SEAM.c0 + end * SEAM.dc + 0.13);
  label(S.rank_true === 1 ? `Prava je najbolja od ${S.n_pool}.` : `Prava je ${S.rank_true}. od ${S.n_pool}.`,
        L.mx, yb + 2.6 * fs + 10, fs + 2, "#38b26a", "left", 700, fa);
}

function drawClusterLabels(t) {
  const a = 0;                                                   // piles are named in the sort scene
  if (a <= 0) return;
  label("Isti redovi, ista stranica", A.cx, A.y0 + 18, W > 820 ? 16 : 13, "#fff", "center", 700, a);
  G.slots.forEach((sl, pi) => label(`stranica ${pi + 1}`, sl.x + sl.w / 2, sl.y - 44, W > 820 ? 13 : 11, "#ffe14d", "center", 600, a));
}

// ---------- sort: fingerprints and magnets ----------
function webLayout() {
  // where the strips settle when each is tied by springs to its most similar fingerprints
  // (real similarities, any page) and all strips push each other apart; deterministic,
  // starts from the scanner bed
  const M = D.match, n = strips.length;
  G.kW = G.kS * 0.85;
  const x = strips.map(s => s.scan.x), y = strips.map(s => s.scan.y), vx = new Float64Array(n), vy = new Float64Array(n);
  const cx = A.cx, cy = A.cy, R = Math.min(A.w, A.h);
  for (let it = 0; it < 360; it++) {
    const fx = new Float64Array(n), fy = new Float64Array(n);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {        // everyone pushes everyone
      const dx = x[i] - x[j], dy = (y[i] - y[j]) * 0.25, d2 = dx * dx + dy * dy + 25, f = R * R * 0.012 / d2;
      fx[i] += dx * f; fy[i] += dy * f; fx[j] -= dx * f; fy[j] -= dy * f;
    }
    for (let i = 0; i < n; i++) M.nn[i].forEach((j, r) => {               // similar fingerprints pull
      const w = Math.max(0, M.nw[i][r]); if (!w) return;
      const dx = x[j] - x[i], dy = y[j] - y[i];
      fx[i] += dx * 0.05 * w; fy[i] += dy * 0.05 * w; fx[j] -= dx * 0.05 * w; fy[j] -= dy * 0.05 * w;
    });
    for (let i = 0; i < n; i++) {
      fx[i] += (cx - x[i]) * 0.004; fy[i] += (cy - y[i]) * 0.03;   // groups spread sideways, not up
      vx[i] = (vx[i] + fx[i]) * 0.6; vy[i] = (vy[i] + fy[i]) * 0.6;
      x[i] += Math.max(-20, Math.min(20, vx[i])); y[i] += Math.max(-20, Math.min(20, vy[i]));
    }
  }
  // fit into the canvas area
  const minx = Math.min(...x), maxx = Math.max(...x), miny = Math.min(...y), maxy = Math.max(...y);
  const sx = A.w * 0.86 / (maxx - minx + 1), sy = Math.max(0, A.h * 0.84 - G.maxH * G.kW) / (maxy - miny + 1);
  strips.forEach((s, i) => { s.web = { x: A.cx + (x[i] - (minx + maxx) / 2) * sx, y: A.cy + (y[i] - (miny + maxy) / 2) * Math.min(sy, sx), r: 0 }; });
}

const GROUP_COL = ["#ffd84d", "#5fd1c0", "#ff8a6b"];
const probeOn = t => span(t, 0.12, 0.17) * (1 - span(t, 0.28, 0.33));
const win = (t, a, b) => span(t, a, a + 0.03) * (1 - span(t, b - 0.03, b));
function drawPrint(s, q, a) {                                  // the strip's ink profile as bars
  if (a <= 0) return;
  const w = Math.max(1.5, s.w * q.k * 0.75), h = s.h * q.k;
  ctx.save(); ctx.globalAlpha = a; ctx.translate(q.x, q.y); ctx.rotate(q.r);
  ctx.drawImage(s.fpc, -w / 2, -h / 2, w, h); ctx.restore();
}
function pill(txt, x, y, a, fs, align = "left", color = "#f3efe6") {   // text on a dark pill, no shadowBlur
  if (a <= 0) return;
  ctx.save(); ctx.globalAlpha = a; ctx.font = `600 ${fs}px 'IBM Plex Sans', sans-serif`; ctx.textAlign = align;
  const s = T(txt), w = ctx.measureText(s).width, x0 = align === "center" ? x - w / 2 : x;
  ctx.fillStyle = "rgba(12,13,16,.78)"; ctx.beginPath(); ctx.roundRect(x0 - 7, y - fs * 1.05, w + 14, fs * 1.5, 4); ctx.fill();
  ctx.fillStyle = color; ctx.fillText(s, x, y); ctx.restore();
}
function drawMatch(n, t, poseAt) {
  const M = D.match, m = n === "sort", fs = Math.round(clamp(W * 0.032, 12, 16));
  const capY = W > 820 ? Math.min(H - 8, A.y1 + fs) : A.y1 - 6;
  const cap = (txt, a, c) => pill(txt, A.x0 + 4, capY, a, fs, "left", c);
  if (m) {
    const pr = probeOn(t);
    if (pr > 0) {                                              // the probe strip, framed
      const s = strips[M.probe], q = poseAt(s), w = s.w * q.k, h = s.h * q.k;
      ctx.save(); ctx.globalAlpha = pr; ctx.strokeStyle = "#ffe14d"; ctx.lineWidth = 1.5;
      ctx.strokeRect(q.x - w / 2 - 4, q.y - h / 2 - 4, w + 8, h + 8); ctx.restore();
    }
    cap("Otisak trake: gde su redovi teksta", win(t, 0.03, 0.14));
    cap("Slični otisci se traže, preko cele gomile", win(t, 0.14, 0.32));
    cap("Grupe se izdvajaju same, bez ikakve oznake", win(t, 0.32, 0.56));
    cap("Tri grupe, tri stranice", win(t, 0.56, 0.68));
    cap("Ivica bira suseda: deblja linija, sigurniji spoj", win(t, 0.68, 1.1), "#ffe14d");
    G.slots.forEach((sl, pi) => pill(`gomila ${pi + 1}`, sl.x + sl.w / 2, G.top - 8, win(t, 0.6, 0.72), fs - 1, "center", "#cfc8b8"));
    // the web: every strip tied to its most similar fingerprints, across all pages
    const wa = span(t, 0.12, 0.26) * (1 - span(t, 0.56, 0.66));
    const gc = span(t, 0.4, 0.46);                           // groups the program found get a colour
    if (gc > 0 && t < 0.72) for (const s of strips) {
      if (s.grp < 0) continue;
      const q = poseAt(s);
      ctx.save(); ctx.globalAlpha = gc * (1 - span(t, 0.62, 0.72)); ctx.fillStyle = GROUP_COL[s.grp];
      ctx.beginPath(); ctx.arc(q.x, q.y - s.h * q.k / 2 - 5, 2.6, 0, 7); ctx.fill(); ctx.restore();
    }
    if (wa > 0) {
      ctx.save(); ctx.lineCap = "round";
      for (const s of strips) {
        const q = poseAt(s);
        M.nn[s.j].forEach((o, r) => {
          const w = M.nw[s.j][r];
          if (w <= 0.15) return;
          const q2 = poseAt(strips[o]), hot = s.j === M.probe || o === M.probe ? probeOn(t) : 0;
          ctx.globalAlpha = wa * (0.12 + 0.4 * w + 0.4 * hot);
          const g = s.grp >= 0 && strips[o].grp === s.grp && gc > 0.5 ? GROUP_COL[s.grp] : "#e8dcb6";
          ctx.strokeStyle = hot > 0.2 ? "#ffe14d" : g; ctx.lineWidth = 0.5 + 1.2 * w;
          ctx.beginPath(); ctx.moveTo(q.x, q.y); ctx.lineTo(q2.x, q2.y); ctx.stroke();
        });
      }
      ctx.restore();
    }
    for (const s of strips) {
      const q = poseAt(s);
      if (s.grp >= 0 && s.grp !== s.p) {                      // fingerprint said one pile, the edge says another
        const y = q.y - s.h * q.k / 2 - 10;
        pill("?", q.x, y, win(t, 0.44, 0.74), fs, "center", "#f08a24");
        pill("ivica ga vraća", q.x, y, win(t, 0.72, 0.92), fs - 1, "center", "#f08a24");
      }
      if (s.grp < 0) pill("skoro prazna traka", q.x, q.y + fs * 1.6, win(t, 0.6, 0.76), fs - 1, "center", "#9a9ea6");
    }
  }
  // magnets: each strip to its most likely right-hand neighbour; weight = calibrated probability
  const la = m ? 1 : 1 - span(t, 0.2, 0.55);
  if (la <= 0 || (m && t < 0.68)) return;
  const y0 = G.top - 4, room = Math.max(10, Math.min(90, y0 - 8));
  ctx.save(); ctx.strokeStyle = "#ffe14d"; ctx.lineCap = "round";
  for (const s of strips) {
    if (s.pn < 0.1) continue;                                  // page ends: nothing fits, no line
    const ap = m ? span(t, s.la, s.la + 0.03) : 1;
    if (ap <= 0) continue;
    const o = strips[s.nx], q1 = poseAt(s), q2 = poseAt(o);
    const x1 = q1.x + s.w * q1.k / 2, x2 = q2.x - o.w * q2.k / 2, d = Math.min(room, Math.abs(x2 - x1) * 0.35 + 2);
    ctx.globalAlpha = la * ap * (0.15 + 0.85 * s.pn); ctx.lineWidth = 0.6 + 2.4 * s.pn;
    ctx.beginPath(); ctx.moveTo(x1, y0); ctx.quadraticCurveTo((x1 + x2) / 2, y0 - 2 * d, x2, y0); ctx.stroke();
  }
  ctx.restore();
  // the pair from the microscope, found again among the magnets
  const S = D.seam, sA = S && strips.find(o => o.p === 0 && o.i === S.k), sB = S && strips.find(o => o.p === 0 && o.i === S.k + 1);
  const ha = m ? win(t, 0.74, 1.1) : 1 - span(t, 0, 0.3);
  if (sA && sB && ha > 0) {
    const q1 = poseAt(sA), q2 = poseAt(sB);
    const x1 = q1.x + sA.w * q1.k / 2, x2 = q2.x - sB.w * q2.k / 2, d = Math.min(room, Math.abs(x2 - x1) * 0.35 + 2);
    ctx.save(); ctx.globalAlpha = ha; ctx.strokeStyle = "#38b26a"; ctx.lineWidth = 3.5; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(x1, y0); ctx.quadraticCurveTo((x1 + x2) / 2, y0 - 2 * d - 6, x2, y0); ctx.stroke();
    ctx.restore();
    const ok = S.cands.find(c => c.ok);
    pill(`par iz mikroskopa · ${ok ? ok.score.toLocaleString("sr-RS") : ""}`, (x1 + x2) / 2, y0 - 2 * d - 16, ha, fs - 1, "center", "#7fd9a2");
  }
}

// ---------- the real bag: 10,648 strips from 193 pages ----------
// Data: story.json "pile" (model1_reassembly/demos/export_demo3.py from runs/scale/): per page one letter per
// strip in true order (b blank, set aside; g join to its right neighbour found; r missed;
// e last strip of the page), a thumbnail atlas of the pages, and the run's totals.
const PILE_COL = { g: "#38b26a", r: "#e0483e", e: "#d9d4c7", b: "#6b6f78" };
let PL = null;
function pileLayout() {
  if (!D || !D.pile) return;
  const P = D.pile, n = P.pages.length, band = A.h * 0.1, gap = Math.max(2, A.w * 0.006);
  let best = null;                                           // the grid with the largest tiles
  for (let c = 8; c <= 28; c++) {
    const r = Math.ceil(n / c);
    const k = Math.min((A.w - (c - 1) * gap) / (c * P.tw), (A.h - band - 14 - (r - 1) * gap) / (r * P.th));
    if (!best || k > best.k) best = { c, r, k };
  }
  const tw = P.tw * best.k, th = P.th * best.k;
  const gx = A.cx - (best.c * tw + (best.c - 1) * gap) / 2, gy = A.y0;
  const rnd = rng(23), lines = [];
  const order = P.pages.map((_, i) => i).sort((a, b) => (P.docs[a] < P.docs[b] ? -1 : P.docs[a] > P.docs[b] ? 1 : a - b));
  const tiles = order.map((i, slot) => {                     // pages of one document side by side
    const r = Math.floor(slot / best.c), c = slot % best.c;
    return { x: gx + c * (tw + gap), y: gy + r * (th + gap), w: tw, h: th, code: P.pages[i], i, slot, doc: P.docs[i] };
  });
  const heapH = A.h * 0.07;
  for (const tl of tiles) {
    const m = tl.code.length;
    for (let k = 0; k < m; k++) {
      const st = tl.code[k], gxv = (rnd() + rnd() + rnd() - 1.5) / 1.5, gyv = Math.abs(rnd() + rnd() - 1);
      const heap = { x: A.cx + gxv * A.w * 0.42, y: A.y1 - band - A.h * 0.05 - gyv * A.h * 0.55 * (1 - Math.abs(gxv) * 0.55),
                     a: (rnd() - 0.5) * Math.PI, len: heapH };
      const to = st === "b"
        ? { x: A.x0 + rnd() * A.w, y: A.y1 - rnd() * band * 0.8, a: Math.PI / 2 + (rnd() - 0.5) * 0.5, len: heapH * 0.8 }
        : { x: tl.x + (k + 0.5) / m * tl.w, y: tl.y + tl.h / 2, a: 0, len: tl.h * 0.94 };
      lines.push({ st, heap, to, tile: tl, k, m, d: 0.32 + 0.24 * tl.slot / tiles.length + rnd() * 0.04 });
    }
  }
  PL = { tiles, lines, band, tw, th };
}

function drawPile(t, fade) {
  if (!PL) pileLayout();
  if (!PL) return;
  const S = D.pile.stats, fs = Math.round(clamp(W * 0.032, 12, 16)), sr = n => n.toLocaleString("sr-RS");
  const pc = (x, d = 1) => (100 * x).toFixed(d).replace(".", ",") + "%";
  ctx.save(); ctx.globalAlpha = fade;
  // 1. the page we just read shrinks into the heap: it was one of many
  const P0 = D.pages[0], th0 = hiClean[0].height, tw0 = G.pw[0] * 2;
  const kb = Math.min(A.h * 0.9 / th0, A.w * 0.92 / tw0), u0 = reduced ? +(t > 0.08) : ease(span(t, 0, 0.16));
  const pw = tw0 * kb * lerp(1, 0.03, u0), ph = th0 * kb * lerp(1, 0.03, u0);
  const px = lerp(A.cx, A.cx, u0) - pw / 2, py = lerp(A.cy, A.y1 - PL.band - A.h * 0.2, u0) - ph / 2;
  if (u0 < 1) {
    ctx.save(); ctx.globalAlpha = fade * (1 - span(t, 0.1, 0.16));
    ctx.fillStyle = "#fff"; ctx.fillRect(px, py, pw, ph); ctx.drawImage(intacts[0], px, py, pw, ph); ctx.restore();
  }
  // 2. a page appears only as its strips land: each strip brings its own slice of the page
  if (pileAtlas) {
    ctx.save(); ctx.globalAlpha = fade * 0.9;
    const landed = new Map();
    for (const L of PL.lines) {
      if (L.st === "b" || t < L.d + 0.12 && !(reduced && t > L.d + 0.06)) continue;
      landed.set(L.tile, (landed.get(L.tile) || 0) + 1);
    }
    for (const L of PL.lines) {
      if (L.st === "b") continue;
      const tl = L.tile, done = landed.get(tl) || 0;
      if (!done) continue;
      const sx = (tl.i % D.pile.cols) * D.pile.tw, sy = Math.floor(tl.i / D.pile.cols) * D.pile.th;
      const inked = tl.code.length - (tl.code.match(/b/g) || []).length;
      if (done >= inked) {                                     // the whole page is in: draw it once
        if (L.k !== tl.code.search(/[^b]/)) continue;
        ctx.drawImage(pileAtlas, sx, sy, D.pile.tw, D.pile.th, tl.x, tl.y, tl.w, tl.h);
        continue;
      }
      if (t < L.d + 0.12) continue;
      const f0 = L.k / L.m, f1 = (L.k + 1) / L.m;
      ctx.drawImage(pileAtlas, sx + f0 * D.pile.tw, sy, (f1 - f0) * D.pile.tw, D.pile.th,
                    tl.x + f0 * tl.w, tl.y, (f1 - f0) * tl.w, tl.h);
    }
    ctx.restore();
  }
  // 3. 10,648 strips: heap -> pages (or aside, if blank); colours once they have landed
  const heapA = span(t, 0.08, 0.2), col = span(t, 0.68, 0.78);
  const paths = { paper: new Path2D(), g: new Path2D(), r: new Path2D(), e: new Path2D(), b: new Path2D() };
  for (const L of PL.lines) {
    const u = reduced ? +(t > L.d + 0.06) : ease(span(t, L.d, L.d + 0.12));
    const x = lerp(L.heap.x, L.to.x, u), y = lerp(L.heap.y, L.to.y, u), a = lerp(L.heap.a, L.to.a, u);
    const len = lerp(L.heap.len, L.to.len, u) / 2, dx = Math.sin(a) * len, dy = Math.cos(a) * len;
    const key = u >= 1 && col > 0 ? L.st : "paper";
    paths[key].moveTo(x - dx, y - dy); paths[key].lineTo(x + dx, y + dy);
  }
  ctx.lineWidth = Math.max(0.6, Math.min(1.4, PL.tw * 0.012));
  const paperA = 0.32;                                       // translucent, so 10,000 strips read as a heap, not a slab
  ctx.globalAlpha = fade * heapA * paperA; ctx.strokeStyle = "#e9e4d8"; ctx.stroke(paths.paper);
  for (const k of ["e", "b", "g", "r"]) {
    const ka = { g: 0.45, r: 0.95, e: 0.3, b: 0.5 }[k];      // missed joins stand out; found ones let the page show
    ctx.globalAlpha = fade * heapA * ka * col; ctx.strokeStyle = PILE_COL[k]; ctx.stroke(paths[k]);
    ctx.globalAlpha = fade * heapA * paperA * (1 - col); ctx.strokeStyle = "#e9e4d8"; ctx.stroke(paths[k]);
  }
  ctx.globalAlpha = fade;
  // 4. words: what the reader is looking at, then what the machine got right
  const capY = W > 820 ? Math.min(H - 8, A.y1 + fs) : A.y1 - 6, cap = (txt, a, c) => pill(txt, A.x0 + 4, capY, a * fade, fs, "left", c);
  cap("Ovo je bila jedna stranica.", win(t, 0.02, 0.14));
  cap(`Pravi džak: ${sr(S.strips)} traka sa ${D.pile.pages.length} stranice iz ${S.docs} dokumenata`, win(t, 0.14, 0.32));
  cap(`Prazne trake sa margina ne nose trag: ${sr(S.blank_strips)} ih ide u stranu`, win(t, 0.32, 0.5), "#c9ccd2");
  cap("Trake sa tekstom slažu se u stranice; stranice istog dokumenta su jedna do druge", win(t, 0.5, 0.68));
  cap(`Zeleno: spoj pronađen (${pc(S.true_joins_recovered_inked)} između traka sa tekstom) · crveno: promašen`, win(t, 0.68, 0.88), "#9fe3b8");
  cap(`Za 99,9% tačnosti čovek proverava oko ${pc(S.review_999, 0)} spojeva`, win(t, 0.88, 1.1), "#ffe14d");
  const clock = span(t, 0.3, 0.62);                          // the laptop's time for the whole bag
  if (clock > 0) pill(`laptop: ${Math.round(S.minutes * clock)} min`, A.x1 - 4, A.y1 - PL.band - 6, fade * win(t, 0.3, 0.98), fs - 1, "right", "#cfc8b8");
  ctx.restore();
}

// ---------- the timeline ----------
let stepTops = [];
function measureSteps() { stepTops = steps.map(s => ({ top: s.getBoundingClientRect().top + scrollY, h: s.offsetHeight })); }
function where() {
  const mid = scrollY + H * 0.5;
  let i = 0;
  for (let k = 0; k < stepTops.length; k++) if (stepTops[k].top <= mid) i = k;
  const b = stepTops[i];
  return { i, name: SCENES[i], t: clamp((mid - b.top) / b.h) };
}

function deskFrame(st) {
  const idx = st.i, name = st.name;
  // highlighter: each mark is drawn during its scene and stays drawn afterwards
  for (const el of document.querySelectorAll(".hl")) {
    const [scene, a, b] = HL_TIMING[el.dataset.scene] || [el.dataset.scene, 0.28, 0.62];
    const si = SCENES.indexOf(scene);
    const p = idx > si ? 1 : idx < si ? 0 : (reduced ? 1 : span(st.t, a, b));
    el.style.setProperty("--p", p.toFixed(3));
  }
  const prev = idx > 0 ? SCENES[idx - 1] : "intro";
  const key = n => camKeys[n] || camKeys.docs;
  let cam;
  if (name === "intro") cam = camKeys.intro;
  else if (LAW.includes(name)) cam = camAt(key(LAW.includes(prev) ? prev : "intro"), key(name), reduced ? 1 : span(st.t, 0, 0.42));
  else if (name === "docs") cam = camAt(key("kz336"), camKeys.docs, span(st.t, 0, 0.6));
  else cam = camKeys.docs;
  world.style.transform = `translate(${cam.sx}px, ${cam.sy}px) rotate(${cam.r}rad) scale(${cam.z}) translate(${-cam.cx}px, ${-cam.cy}px)`;
  const focusSheet = LAW.includes(name) ? key(name).sheet : null;
  for (const sh of document.querySelectorAll(".sheet")) sh.classList.toggle("dim", !!focusSheet && sh.id !== focusSheet);
  const after = SCENES.indexOf("docs");
  const fade = idx < after ? 1 : idx === after ? lerp(1, 0.05, ease(span(st.t, 0, 0.6))) : 0.05;
  const desk = document.getElementById("desk");
  desk.style.opacity = fade;
  desk.style.filter = fade < 1 ? `blur(${(1 - fade) * 3}px)` : "";
  desk.style.visibility = idx > after ? "hidden" : "visible";
}

function stackPose(s, n, slideIn) {
  const p = D.pages[s.p], k = G.kD;
  const left = A.cx - G.pw[s.p] * k / 2 + n * 18 + slideIn;
  const top = G.mouth - p.height * k - 8 - n * 12;
  return { left, top };
}

function drawPagesWhole(pi, left, top, k, a = 1, rot = 0) {
  const p = D.pages[pi];
  ctx.save(); ctx.globalAlpha = a;
  ctx.translate(left + G.pw[pi] * k / 2, top + p.height * k / 2); ctx.rotate(rot);
  ctx.shadowColor = "rgba(0,0,0,.5)"; ctx.shadowBlur = 24; ctx.shadowOffsetY = 10;
  ctx.fillStyle = "#fbfaf6"; ctx.fillRect(-G.pw[pi] * k / 2, -p.height * k / 2, G.pw[pi] * k, p.height * k);
  ctx.shadowColor = "transparent";
  ctx.drawImage(intacts[pi], -G.pw[pi] * k / 2, -p.height * k / 2, G.pw[pi] * k, p.height * k);
  ctx.restore();
}

function canvasFrame(st, now) {
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  // "sort" and "join" are one continuous scene with two cards: fingerprints sort the strips into
  // piles (sort t 0..0.68); then the microscope watches the first pair lock (join 0..0.6, piles
  // hold still), and the same happens to every strip at once (sort t 0.68..1)
  let n = st.name, t = st.t, seamT = -1;
  const P = D.pages;
  if (n === "sort") t = st.t * 0.68;
  else if (n === "join") {
    n = "sort";
    if (st.t < 0.6) { t = 0.68; seamT = st.t / 0.6 * 0.86; } else t = 0.68 + (st.t - 0.6) / 0.4 * 0.32;
  }
  const order = ["docs", "shred", "bag", "pour", "scan", "damage", "sort", "assemble", "review", "read", "pile", "sources"];
  const oi = order.indexOf(n);
  if (oi < 0) return;
  const mouthX = A.cx, bagW = G.shredW * 0.92, bagH = A.h * 0.62;

  if (n === "docs") {
    const k = ease(span(t, 0.2, 0.85));
    for (let pi = P.length - 1; pi >= 0; pi--) {
      const { left, top } = stackPose(strips.find(s => s.p === pi), pi, (1 - k) * (W * 0.5 + pi * 80));
      drawPagesWhole(pi, left, top, G.kD, k, (pi - 1) * 0.02 * (1 - k * 0.5));
    }
    drawShredder(mouthX, G.mouth, G.shredW, span(t, 0.55, 0.9));
    return;
  }

  if (n === "shred") {
    const k = G.kD, win = pi => [0.04 + pi * 0.3, 0.04 + pi * 0.3 + 0.36];
    // bag waiting under the shredder
    drawBag(mouthX, G.mouth + 30 + bagH / 2, bagW, bagH, 0, 0, 1);
    for (let pi = P.length - 1; pi >= 0; pi--) {
      const [a, b] = win(pi), u = span(t, a, b);
      if (u >= 1) continue;
      const toFront = pi === 0 ? 1 : ease(span(t, a - 0.12, a));
      const slot = lerp(pi, 0, toFront);
      const { left, top } = stackPose({ p: pi }, slot, 0);
      if (u <= 0) { drawPagesWhole(pi, left, top, k, 1, (slot - 1) * 0.01); continue; }
      const p = P[pi], drop = u * (p.height * k + 90);
      const whole = clamp((G.mouth - top - drop) / k, 0, p.height);   // page rows still above the blades
      if (whole > 0) {
        ctx.fillStyle = "#fbfaf6"; ctx.fillRect(left, top + drop, G.pw[pi] * k, whole * k);
        ctx.drawImage(intacts[pi], 0, 0, intacts[pi].width, whole * intacts[pi].height / p.height,
                      left, top + drop, G.pw[pi] * k, whole * k);
      }
      const below = top + drop + p.height * k - G.mouth;               // margins: blank strips
      ctx.save();                                                       // whatever leaves the blades goes into the bag
      ctx.beginPath(); ctx.rect(mouthX - bagW * 0.44, G.mouth, bagW * 0.88, H); ctx.clip();
      if (below > 0) {
        const m = clamp(below / 140), nGrid = Math.ceil(G.pw[pi] / G.pitch);
        for (let g = 0; g < nGrid; g++) {
          const gx = g * G.pitch;
          if (gx + G.pitch > G.ml[pi] && gx < G.ml[pi] + p.strips.length * G.pitch) continue;
          ctx.save(); ctx.translate(left + (gx + G.pitch / 2) * k + (g - nGrid / 2) * 0.6 * m, G.mouth);
          ctx.rotate(Math.sin(g * 1.7 + pi) * 0.05 * m);
          ctx.fillStyle = "#f4f2ec"; ctx.fillRect(-G.pitch * k * 0.42, 0, G.pitch * k * 0.84, Math.min(below, p.height * k));
          ctx.restore();
        }
      }
      p.strips.forEach(([sx, w, h], i) => {
        const x = left + colX(pi, i) * k - w * k / 2;
        const y0 = top + drop + p.dy_true[i] * k;
        const cut = clamp((G.mouth - y0) / k, 0, h);         // source rows still above the blades
        if (cut < h) {
          const out = (h - cut) * k, m = clamp(out / 140);
          const sway = Math.sin(i * 2.3 + pi) * 0.05 * m + (reduced ? 0 : Math.sin(now / 420 + i) * 0.015 * m);
          ctx.save(); ctx.translate(x + w * k / 2 + (i - p.strips.length / 2) * 0.6 * m, G.mouth); ctx.rotate(sway);
          ctx.drawImage(imgs[pi], sx, cut, w, h - cut, -w * k / 2, 0, w * k, (h - cut) * k);
          ctx.restore();
        }
      });
      ctx.restore();
    }
    // bag front hides what has fallen in; the shredder sits on top
    ctx.save(); ctx.translate(mouthX, G.mouth + 30 + bagH / 2);
    ctx.globalAlpha = 1; ctx.fillStyle = "#121316";
    ctx.fill(bagPath(bagW, bagH, 0)); ctx.restore();
    drawBag(mouthX, G.mouth + 30 + bagH / 2, bagW, bagH, 0, 0, 1);
    drawShredder(mouthX, G.mouth, G.shredW, 1);
    return;
  }

  if (n === "bag") {
    const u = ease(span(t, 0.05, 0.6));
    drawShredder(mouthX, lerp(G.mouth, A.y0 - 60, u), G.shredW, 1 - u);
    const y = lerp(G.mouth + 30 + bagH / 2, A.cy + 30, u);
    drawBag(mouthX, y, bagW, bagH, reduced ? 0 : Math.sin(now / 900) * 0.01, ease(span(t, 0.35, 0.8)), 1);
    return;
  }

  // from here on, strips are out of the bag
  const mv = (a, b) => reduced ? +(t >= (a + b) / 2) : ease(span(t, a, b));
  const poseAt = s => {
    if (n === "pour") {
      const bagRot = lerp(0, 1.9, ease(span(t, 0, 0.35)));
      const bx = lerp(mouthX, A.x0 + A.w * 0.12, ease(span(t, 0, 0.35))), by = lerp(A.cy + 30, A.y1 - bagH * 0.3, ease(span(t, 0, 0.35)));
      const mx = bx + Math.sin(bagRot) * bagH * 0.5, my = by - Math.cos(bagRot) * bagH * 0.5;   // the bag's mouth
      const u = easeOut(span(t, 0.28 + s.r1 * 0.4, 0.28 + s.r1 * 0.4 + 0.3));
      const from = { x: mx, y: my, r: s.r2 * 6 };
      const p = lerpPose(from, s.pile, u);
      p.y -= Math.sin(Math.PI * u) * 90 * (0.5 + s.r3);
      return { ...p, k: lerp(G.kP * 0.6, G.kP, u), a: u > 0 ? 1 : 0 };
    }
    if (n === "scan") {
      const u = ease(span(t, s.r1 * 0.3, s.r1 * 0.3 + 0.35));
      const p = lerpPose(s.pile, { ...s.scan, r: s.flip ? Math.PI : 0 }, u);
      const bar = lerp(G.bed.x, G.bed.x + G.bed.w, span(t, 0.5, 0.95));
      if (s.flip && bar > s.scan.x) p.r = lerp(Math.PI, 0, easeOut(clamp((bar - s.scan.x) / 60)));
      return { ...p, k: lerp(G.kP, G.kS, u), a: 1 };
    }
    if (n === "damage") return { ...s.scan, k: G.kS, a: 1 };
    if (n === "sort") {        // mixed on the bed -> pulled together by similar fingerprints -> piles -> strays home
      const u1 = mv(0.3 + s.r2 * 0.06, 0.48 + s.r2 * 0.06), u2 = mv(0.55 + s.r1 * 0.04, 0.66 + s.r1 * 0.04);
      let q = lerpPose(lerpPose(s.scan, s.web, u1), s.fpPose, u2);
      if (s.fpPose !== s.match) q = lerpPose(q, s.match, mv(0.74, 0.86));
      return { ...q, k: lerp(lerp(G.kS, G.kW, u1), G.kF, u2), a: 1 };
    }
    if (n === "assemble") {
      const u = ease(span(t, (s.k / 50) * 0.35, (s.k / 50) * 0.35 + 0.4));
      return { ...lerpPose(s.match, s.final, u), k: G.kF, a: 1 };
    }
    return { ...s.final, k: G.kF, a: 1 };
  };

  // camera for the review scene: zoom to the least sure join of the page with the error
  if (n === "read") { drawRead(t, 1); return; }
  if (n === "pile" || n === "sources") { drawPile(n === "pile" ? t : 1, n === "sources" ? 1 - 0.7 * span(t, 0, 0.4) : 1); return; }
  let zoom = null;
  if (n === "review") {
    const pi = G.review.pi, p = P[pi], m = G.review.k, sl = G.slots[pi];
    const x = sl.x + (G.ml[pi] + (m + 1) * G.pitch) * G.kF;
    const zk = ease(span(t, 0.05, 0.5));
    zoom = { x, y: sl.y + sl.h * 0.3, z: lerp(1, 2.2, zk), k: zk, page: pi };
  }
  ctx.save();
  if (zoom && zoom.z > 1.001) {
    ctx.translate(A.cx, A.cy); ctx.scale(zoom.z, zoom.z); ctx.translate(-zoom.x, -zoom.y);
  }
  if (n === "pour") {
    const bagRot = lerp(0, 1.9, ease(span(t, 0, 0.35)));
    const bx = lerp(mouthX, A.x0 + A.w * 0.12, ease(span(t, 0, 0.35))), by = lerp(A.cy + 30, A.y1 - bagH * 0.3, ease(span(t, 0, 0.35)));
    drawBag(bx, by, bagW, bagH, bagRot, lerp(1, 0, span(t, 0.12, 0.3)), 1 - span(t, 0.8, 1));
  }
  if (n === "scan" || n === "damage" || n === "sort") {
    const a = n === "damage" ? 1 : n === "sort" ? 1 - span(t, 0.26, 0.4) : ease(span(t, 0, 0.3));
    ctx.save(); ctx.globalAlpha = a;
    ctx.shadowColor = "rgba(0,0,0,.5)"; ctx.shadowBlur = 30; ctx.shadowOffsetY = 12;
    ctx.fillStyle = "#2a2c31"; ctx.beginPath(); ctx.roundRect(G.bed.x - 16, G.bed.y - 16, G.bed.w + 32, G.bed.h + 32, 14); ctx.fill();
    ctx.shadowColor = "transparent";
    const g = ctx.createLinearGradient(G.bed.x, G.bed.y, G.bed.x + G.bed.w, G.bed.y + G.bed.h);
    g.addColorStop(0, "#2f5f99"); g.addColorStop(1, "#244a7a");
    ctx.fillStyle = g; ctx.fillRect(G.bed.x, G.bed.y, G.bed.w, G.bed.h);
    ctx.restore();
  }
  const cardA = n === "assemble" ? span(t, 0.35, 0.7) : n === "review" ? 1 : 0;
  if (cardA > 0) {                                                        // the A4 sheets the strips belong on
    ctx.save(); ctx.globalAlpha = cardA; ctx.fillStyle = "#f6f4ee";
    G.slots.forEach(sl => ctx.fillRect(sl.x, sl.y, sl.w, sl.h));
    ctx.restore();
  }
  const dimOthers = zoom && n === "review" ? zoom.k : 0;
  const fpMix = n === "sort" ? ease(span(t, 0.02, 0.12)) : n === "assemble" ? 1 - ease(span(t, 0.1, 0.4)) : 0;
  const pOn = n === "sort" ? probeOn(t) : 0;
  for (const s of strips) {
    const q = poseAt(s);
    const a = q.a * (dimOthers && s.p !== zoom.page ? 1 - 0.75 * dimOthers : 1);
    strip(s, q.x, q.y, q.r, q.k, a * (1 - 0.82 * fpMix), (n === "scan" || n === "damage") && s.p === 0 ? pageD : imgs[s.p]);
    if (fpMix > 0) drawPrint(s, q, a * fpMix * (1 - pOn * 0.85 * (1 - clamp((s.psim - 0.15) / 0.5))));
  }
  if (n === "damage") drawDamageTour(t);
  if (n === "scan") {                                         // the scan light
    const bar = lerp(G.bed.x, G.bed.x + G.bed.w, span(t, 0.5, 0.95)), on = span(t, 0.48, 0.52) * (1 - span(t, 0.95, 1));
    if (on > 0) {
      const g = ctx.createLinearGradient(bar - 40, 0, bar + 8, 0);
      g.addColorStop(0, "rgba(160,220,255,0)"); g.addColorStop(.85, "rgba(190,235,255,.35)"); g.addColorStop(1, "rgba(235,250,255,.95)");
      ctx.save(); ctx.globalAlpha = on; ctx.fillStyle = g; ctx.fillRect(bar - 40, G.bed.y, 48, G.bed.h); ctx.restore();
    }
  }
  if (n === "sort" || n === "assemble") drawMatch(n, t, poseAt);
  if (seamT >= 0) drawSeam(seamT, poseAt);                      // the microscope opens over the piles
  const seamA = n === "assemble" ? span(t, 0.62, 0.85) : n === "review" ? 1 : 0;
  if (seamA > 0) {
    P.forEach((p, pi) => {
      const sl = G.slots[pi], nf = Math.max(1, Math.round(p.margin.length * 0.1));
      const flagged = new Set([...p.margin.keys()].sort((a, b) => p.margin[a] - p.margin[b]).slice(0, nf));
      p.seam_ok.forEach((ok, k) => {
        const x = sl.x + (G.ml[pi] + (k + 1) * G.pitch) * G.kF;
        ctx.save(); ctx.globalAlpha = seamA;
        ctx.fillStyle = ok ? "#38b26a" : "#d8423a";
        ctx.fillRect(x - 1, sl.y - 14, 2, 9);
        if (!ok) { ctx.fillRect(x - 0.75, sl.y, 1.5, sl.h); }
        if (flagged.has(k)) {
          ctx.fillStyle = "#f08a24"; ctx.beginPath();
          ctx.moveTo(x - 5, sl.y - 26); ctx.lineTo(x + 5, sl.y - 26); ctx.lineTo(x, sl.y - 17); ctx.fill();
        }
        ctx.restore();
      });
    });
  }
  if (zoom && n === "review" && zoom.k > 0.3) {               // "#1 on the review list"
    const a = span(zoom.k, 0.3, 0.8);
    ctx.save(); ctx.globalAlpha = a; ctx.strokeStyle = "#f08a24"; ctx.lineWidth = 2.2 / zoom.z;
    ctx.beginPath(); ctx.ellipse(zoom.x, zoom.y, 22 / zoom.z, 70 / zoom.z, 0, 0, 7); ctx.stroke();
    ctx.fillStyle = "#f08a24"; ctx.font = `700 ${16 / zoom.z}px 'IBM Plex Sans', sans-serif`;
    ctx.fillText(T(`#${G.reviewRank} na listi za proveru`), zoom.x + 30 / zoom.z, zoom.y - 74 / zoom.z);
    ctx.restore();
  }
  ctx.restore();

}

function loop(now) {
  if (W) {
    const st = where();
    deskFrame(st);
    canvasFrame(st, now);
  }
  requestAnimationFrame(loop);
}

main();
