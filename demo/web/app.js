"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const fmt = (n, d = 0) => Number(n).toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (n, d = 0) => `${fmt(100 * n, d)}%`;
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };

/* live when server.py is behind the page; otherwise (a static host such as GitHub Pages) static.js answers the same calls */
let MODE = "live";
async function detectMode() {
  if (new URLSearchParams(location.search).has("static") || location.hostname.endsWith("github.io")) return (MODE = "static");
  try { const r = await fetch("/api/health", { cache: "no-store" }); MODE = r.ok && (await r.json()).status === "ok" ? "live" : "static"; }
  catch { MODE = "static"; }
  return MODE;
}

async function api(path, body) {
  if (MODE === "static") return STATIC.api(path, body);
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(data.detail || r.statusText), { status: r.status });
  return data;
}

const CUISINE_ICON = { Biryani: "🍛", Chinese: "🥡", Desserts: "🍨", "North Indian": "🫓", Pizza: "🍕", "South Indian": "🥞" };
const icon = c => CUISINE_ICON[c] || "🍽️";
const clock = d => d.toLocaleTimeString("en-IN", { hour: "numeric", minute: "2-digit" });

/* ---------- theme ---------- */
const root = document.documentElement;
root.dataset.theme = localStorage.getItem("theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
$("#theme").onclick = () => { root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark"; localStorage.setItem("theme", root.dataset.theme); };

/* ---------- meta, hero figures ---------- */
let META;
async function loadMeta() {
  META = await api("/api/meta");
  const h = META.headline;
  const saved = h.cost_at_half - h.cost_at_threshold;
  const stats = [
    [fmt(h.eta_rmse, 1), "min", "Typical delivery-time error", `${pct(h.eta_improvement)} lower than a naive estimate`],
    [`${fmt(h.pr_auc / h.no_skill, 1)}×`, "", "Better than chance at spotting cancellations", `PR-AUC ${fmt(h.pr_auc, 3)} vs ${fmt(h.no_skill, 3)} by chance`],
    [`₹${fmt(saved)}`, "", "Saved per 1,000 orders", `cost-based threshold vs the default 0.5, ${fmt(h.test_orders)} test orders`],
    ["0", "", "Customer identifiers logged", "models and logs never see who ordered"],
  ];
  $("#stats").replaceChildren(...stats.map(([v, unit, title, sub]) => {
    const d = el("div", "stat"); const b = el("b", "", v); if (unit) b.append(el("small", "", unit));
    d.append(b, el("span", "", title), el("p", "", sub)); return d;
  }));
  $("#restaurant").replaceChildren(...META.restaurants.map(r =>
    Object.assign(el("option", "", `${icon(r.cuisine)}  #${r.restaurant_id} · ${r.cuisine} · ★ ${r.rating.toFixed(1)} · ${"₹".repeat(r.price_tier)}`), { value: r.restaurant_id })));
  $("#restaurant").value = 12;
  $("#city").replaceChildren(...META.cities.map(c => Object.assign(el("option", "", c), { value: c })));
  $("#city").value = "Pune";
  $("#foot-models").textContent = `ETA model: ${META.models.eta.name}, version ${META.models.eta.version} · Cancel-risk model: ${META.models.cancel.name}, version ${META.models.cancel.version} · Assistant: ${META.assistant.llm}`;
  $("#sim-thr").style.left = `${META.assistant.threshold * 100}%`;
  setAssistant(META.assistant.status);
}

function setAssistant(status) {
  const pill = $("#asst-status");
  pill.textContent = status === "recorded" ? "recorded runs" : status;
  pill.classList.toggle("ready", status === "ready" || status === "recorded");
  if (status === "warming up") setTimeout(async () => setAssistant((await api("/api/meta")).assistant.status), 4000);
}

/* ---------- order simulator ---------- */
const form = $("#order-form");
const PRESETS = {
  lunch: { restaurant_id: 2, city: "Bengaluru", order_ts: "2026-03-11T13:10", items: 2, order_value_inr: 380, distance_km: 2.4, rider_load: 1, weather: "clear", payment_mode: "upi", promo_used: 0 },
  storm: { restaurant_id: 12, city: "Mumbai", order_ts: "2026-07-18T21:40", items: 4, order_value_inr: 1350, distance_km: 9.5, rider_load: 4, weather: "heavy_rain", payment_mode: "cod", promo_used: 0 },
  long: { restaurant_id: 3, city: "Delhi", order_ts: "2026-03-14T19:30", items: 6, order_value_inr: 1900, distance_km: 14, rider_load: 6, weather: "rain", payment_mode: "card", promo_used: 1 },
};

function readOrder() {
  const f = new FormData(form);
  const seg = n => $(`.seg[data-name="${n}"] .on`).dataset.v;
  return { restaurant_id: +f.get("restaurant_id"), city: f.get("city"), order_ts: f.get("order_ts"), items: +f.get("items"),
    order_value_inr: +f.get("order_value_inr"), distance_km: +f.get("distance_km"), rider_load: +f.get("rider_load"),
    weather: seg("weather"), payment_mode: seg("payment_mode"), promo_used: f.get("promo_used") ? 1 : 0 };
}

function writeOrder(o) {
  for (const [k, v] of Object.entries(o)) {
    const seg = $(`.seg[data-name="${k}"]`);
    if (seg) $$("button", seg).forEach(b => b.classList.toggle("on", b.dataset.v === v));
    else if (k === "promo_used") form.elements[k].checked = !!v;
    else form.elements[k].value = v;
  }
  syncOutputs();
}

function syncOutputs() {
  $("#o-distance").textContent = `${(+form.elements.distance_km.value).toFixed(1)} km`;
  const load = +form.elements.rider_load.value;
  $("#o-load").textContent = `${load} order${load === 1 ? "" : "s"}`;
}

const scale = p => Math.sqrt(p);                                  // stretches the low-probability end, where decisions happen
function arc(cx, cy, r, a0, a1) {
  const pt = a => [cx + r * Math.cos(Math.PI * (1 - a)), cy - r * Math.sin(Math.PI * (1 - a))];
  const [x0, y0] = pt(a0), [x1, y1] = pt(a1);
  return `M${x0},${y0} A${r},${r} 0 0 1 ${x1},${y1}`;
}
function drawGauge(p) {
  const { confirm, call } = META.bands;
  const seg = (a, b, c) => `<path d="${arc(100, 100, 80, scale(a), scale(b))}" stroke="var(${c})" stroke-width="14" fill="none"/>`;
  const a = scale(p), nx = 100 + 66 * Math.cos(Math.PI * (1 - a)), ny = 100 - 66 * Math.sin(Math.PI * (1 - a));
  const tick = (v, lbl) => { const t = scale(v), x = 100 + 100 * Math.cos(Math.PI * (1 - t)), y = 100 - 100 * Math.sin(Math.PI * (1 - t));
    return `<text x="${x}" y="${y}" font-size="9" font-family="ui-monospace, Menlo, monospace" fill="var(--muted)" text-anchor="middle">${lbl}</text>`; };
  $("#gauge").innerHTML = seg(0, confirm, "--low-soft") + seg(confirm, call, "--mid-soft") + seg(call, 1, "--high-soft")
    + `<path d="${arc(100, 100, 80, 0, a)}" stroke="var(--ink)" stroke-width="3" fill="none" opacity=".35"/>`
    + `<line x1="100" y1="100" x2="${nx}" y2="${ny}" stroke="var(--ink)" stroke-width="3" stroke-linecap="round"/>`
    + `<circle cx="100" cy="100" r="6" fill="var(--ink)"/>` + tick(confirm, confirm) + tick(call, call);
}

/* placed -> kitchen (the restaurant's average prep time, from the data) -> on the way -> arrival (the model's ETA ± its error) */
function drawTracker(o, r) {
  const rest = META.restaurants.find(x => x.restaurant_id === o.restaurant_id), placed = new Date(o.order_ts);
  if (!rest || Number.isNaN(+placed)) return $("#tracker").replaceChildren();
  const at = m => new Date(+placed + m * 60000), prep = rest.avg_prep_min;
  const hi = r.eta_range[1], split = Math.min(Math.max(prep / hi, 0.1), 0.8) * 100;   // the bar spans placed -> latest likely arrival
  const stops = [["🧾", "Placed", clock(placed)], [icon(rest.cuisine), "Kitchen", `~${fmt(prep)} min avg`],
    ["🛵", "On the way", `${fmt(Math.max(r.eta_minutes - prep, 0))} min`], ["🏠", "Arrives", clock(at(r.eta_minutes))]];
  const bar = el("div", "trk-bar"), cook = el("div", "trk-cook"), ride = el("div", "trk-ride"), band = el("div", "trk-band");
  cook.style.width = `${split}%`; ride.style.left = `${split}%`;
  band.style.left = `${Math.max(r.eta_range[0] / hi * 100, split)}%`;                // the arrival window
  const scooter = el("span", "trk-scooter", "🛵"); scooter.style.left = `${split}%`;
  bar.append(cook, ride, band, scooter);
  const row = el("div", "trk-stops");
  stops.forEach(([i, t, v]) => { const s = el("div", "trk-stop"); s.append(el("span", "trk-ico", i), el("b", "", t), el("small", "", v)); row.append(s); });
  $("#tracker").replaceChildren(bar, row,
    el("p", "trk-note", `Arrival window ${clock(at(r.eta_range[0]))}–${clock(at(r.eta_range[1]))}. Kitchen time is this restaurant's average; the model predicts the total only.`));
}

const predict = debounce(async () => {
  try {
    const r = await api("/api/order", readOrder());
    $("#eta").textContent = fmt(r.eta_minutes);
    $("#eta-range").textContent = `Likely ${fmt(r.eta_range[0])}–${fmt(r.eta_range[1])} min (± the model's typical error at this distance)`;
    drawTracker(readOrder(), r);
    $("#risk").textContent = fmt(100 * r.cancel_probability, 1);
    $("#risk-base").textContent = `Reference order (all factors average): ${pct(r.baseline_probability, 1)}`;
    drawGauge(r.cancel_probability);
    const act = $("#action");
    act.className = `action ${r.band}`;
    act.querySelector("strong").textContent = r.action;
    act.querySelector("p").textContent = r.band === "low" ? "Risk below the confirmation threshold" :
      `${r.band === "high" ? "High" : "Medium"} band · costs about ₹${r.action_cost} per order`;
    const max = Math.max(1.5, ...r.drivers.map(d => Math.abs(d.effect)));
    $("#drivers").replaceChildren(...r.drivers.map(d => {
      const row = el("div", "driver"), track = el("div", "track"), fill = el("div", `fill ${d.effect > 0 ? "up" : "down"}`);
      fill.style.width = `${50 * Math.abs(d.effect) / max}%`; track.append(fill);
      row.append(el("span", "", d.feature), track, el("b", "", `${d.effect > 0 ? "+" : ""}${d.effect.toFixed(2)}`)); return row;
    }));
    $("#versions").textContent = `Red raises the risk, green lowers it. Model versions: ETA ${r.versions.eta}, cancel-risk ${r.versions.cancel}.`;
  } catch (e) { $("#versions").textContent = `Could not score this order: ${e.message}`; }
}, 220);

form.addEventListener("input", () => { syncOutputs(); predict(); });
$$(".seg").forEach(seg => seg.addEventListener("click", e => {
  if (e.target.tagName !== "BUTTON") return;
  $$("button", seg).forEach(b => b.classList.toggle("on", b === e.target)); predict();
}));
$$(".presets button").forEach(b => b.onclick = () => { writeOrder(PRESETS[b.dataset.preset]); predict(); });

/* ---------- assistant ---------- */
const messages = $("#messages");
function say(text, cls, meta) {
  const m = el("div", `msg ${cls}`, text);
  if (meta) m.append(el("span", "meta", meta));
  messages.append(m); messages.scrollTop = messages.scrollHeight; return m;
}
const STEP_TEXT = Object.fromEntries($$(".steps li").map(li => [li.dataset.step, li.querySelector("p").textContent]));
function step(name, state, text) {
  const li = $(`.steps li[data-step="${name}"]`);
  li.className = state || "";
  li.querySelector("p").textContent = text || STEP_TEXT[name];
}
function resetTrace() {
  ["injection", "moderation", "retrieval", "generation", "output"].forEach(s => step(s, ""));
  $("#sim-bar").style.width = "0"; $("#sources").replaceChildren();
}

async function ask(q) {
  if (!q.trim()) return;
  say(q, "user"); resetTrace();
  const typing = say("", "bot typing");
  try {
    const r = await api("/api/ask", { question: q });
    typing.remove();
    const g = r.guardrails, sims = g.similarity;
    say(r.answer, `bot ${r.refused ? "refused" : ""}`,
      `${r.refused ? "refused" : r.sources.length ? `sources ${r.sources.join(", ")}` : "small talk"}${sims !== undefined ? ` · similarity ${sims.toFixed(2)}` : ""} · ${fmt(r.latency_ms)} ms${r.recorded ? " · recorded run" : ""}`);
    step("injection", g.injection.blocked ? "block" : "pass", g.injection.blocked ?
      `Blocked (${g.injection.keyword ? "known phrase" : g.injection.similarity ? "resembles known attacks" : "security model"})` : "No injection detected");
    if (g.injection.blocked) return ["moderation", "retrieval", "generation", "output"].forEach(s => step(s, "skip"));
    const mod = { allow: ["pass", "Allowed"], supportive: ["block", "Supportive reply with helpline information"], block: ["block", "Blocked as abusive"] }[g.moderation];
    step("moderation", mod[0], mod[1]);
    if (g.moderation !== "allow") return ["retrieval", "generation", "output"].forEach(s => step(s, "skip"));
    if (g.small_talk) return ["retrieval", "generation", "output"].forEach(s => step(s, "skip"));
    $("#sim-bar").style.width = `${Math.min(sims, 1) * 100}%`;
    step("retrieval", g.threshold_refused ? "block" : "pass",
      `Top similarity ${sims.toFixed(2)} ${g.threshold_refused ? "is below" : "clears"} the ${g.threshold} threshold`);
    if (g.threshold_refused) return ["generation", "output"].forEach(s => step(s, "skip"));
    step("generation", g.model_declined ? "block" : "pass",
      g.model_declined ? "The model found no answer in the retrieved policy and declined" : `Answered from ${r.sources.length} ${r.sources.length === 1 ? "policy" : "policies"}`);
    const red = g.output_redactions || [];
    step("output", "pass", red.length ? `Redacted: ${red.join(", ")}` : "Nothing to redact");
    $("#sources").replaceChildren(...Object.entries(r.source_texts).map(([id, text]) => {
      const d = el("details"); d.append(el("summary", "", id), el("p", "", text)); return d;
    }));
  } catch (e) {
    typing.remove();
    say(e.status === 404 ? e.message : e.status === 503 ? "I'm still warming up — the language model loads on first use. Please try again in a moment." : `Something went wrong: ${e.message}`, "bot refused");
  }
}
$("#composer").onsubmit = e => { e.preventDefault(); const q = $("#question").value; $("#question").value = ""; ask(q); };
$$("#chips button").forEach(b => b.onclick = () => ask(b.dataset.q));

/* ---------- operations ---------- */
function bars(target, rows) {
  $(target).replaceChildren(...rows.map(r => {
    const row = el("div", `bar ${r.dim ? "dim" : ""}`), track = el("div", "track"), fill = el("div", `fill ${r.cls || ""}`);
    fill.style.width = `${Math.max(1.5, Math.min(1, r.frac) * 100)}%`; track.append(fill);
    row.append(el("span", "", r.label), track, el("b", "", r.value)); return row;
  }));
}

const drift = debounce(async () => {
  const km = +$("#km").value, heavy = +$("#heavy").value;
  $("#o-km").textContent = `+${km} km`; $("#o-heavy").textContent = pct(heavy);
  const d = await api(`/api/drift?km=${km}&heavy=${heavy}`);
  const names = { order_value_inr: "order value", distance_km: "distance", prep_time_min: "prep time*", rider_load: "rider load", promo_used: "promo used" };
  bars("#drift", d.rows.map(r => ({
    label: r.input.startsWith("weather") ? "weather" : names[r.input] || r.input, frac: r.psi / 0.5, value: fmt(r.psi, 3), dim: !r.model_feature,
    cls: r.flag === "no drift" ? "" : r.flag === "monitor" ? "monitor" : "drift" })));
}, 120);
$("#km").oninput = drift; $("#heavy").oninput = drift;

function kpis(target, items) {
  $(target).replaceChildren(...items.map(([v, label, cls]) => { const k = el("div", `kpi ${cls || ""}`); k.append(el("b", "", v), el("span", "", label)); return k; }));
}
const fairness = debounce(async () => {
  const t = +$("#thr").value; $("#o-thr").textContent = t.toFixed(2);
  const f = await api(`/api/fairness?threshold=${t}`);
  kpis("#fair-kpis", [[`₹${fmt(f.cost_per_1000)}`, "cost per 1,000 orders"], [pct(f.recall), "cancellations caught"],
    [pct(f.flagged_share, 1), "orders flagged"], [fmt(f.selection_ratio, 2), f.selection_ratio < 0.8 ? "selection ratio · below 0.80" : "selection ratio · OK", f.selection_ratio < 0.8 ? "warn" : "ok"]]);
  const max = Math.max(...f.cities.map(c => c.selection_rate), 0.01);
  bars("#fair", f.cities.map(c => ({ label: c.city, frac: c.selection_rate / max * 0.95, value: pct(c.selection_rate, 1), cls: "neutral" })));
}, 120);
$("#thr").oninput = fairness;

async function ops() {
  try {
    const o = await api("/api/ops"), l = o.latency;
    kpis("#ops-kpis", [[fmt(o.predictions), o.predictions === 1 ? "request served" : "requests served"], [fmt(o.errors), "errors"],
      [l ? `${fmt(l.p50, 1)} ms` : "—", "P50 latency"], [l ? `${fmt(l.p99, 1)} ms` : "—", "P99 latency"],
      [pct(o.flagged_share), "flagged, last 100"], [o.assistant === "ready" ? "ready" : o.assistant === "recorded" ? "recorded" : "warming", "assistant"]]);
  } catch { /* keep the last values */ }
}

/* ---------- customers ---------- */
const SEG_COLORS = ["#e4572e", "#1f9d61", "#5b6fd8"];
async function customers() {
  const s = await api("/api/segments");
  const xs = s.points.map(p => p[0]), ys = s.points.map(p => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const X = x => 30 + (x - x0) / (x1 - x0) * 460, Y = y => 330 - (y - y0) / (y1 - y0) * 300;
  $("#scatter").innerHTML = `<line x1="30" y1="330" x2="490" y2="330" stroke="var(--line)"/><line x1="30" y1="30" x2="30" y2="330" stroke="var(--line)"/>`
    + `<text x="490" y="350" text-anchor="end" font-size="11" fill="var(--muted)" font-family="ui-monospace, Menlo, monospace">PC1</text>`
    + `<text x="12" y="30" font-size="11" fill="var(--muted)" font-family="ui-monospace, Menlo, monospace" transform="rotate(-90 12 30)" text-anchor="end">PC2</text>`
    + s.points.map(([x, y, g]) => `<circle cx="${X(x).toFixed(1)}" cy="${Y(y).toFixed(1)}" r="2.6" fill="${SEG_COLORS[g]}" opacity=".55"/>`).join("");
  $("#segs").replaceChildren(...s.segments.sort((a, b) => b.customers - a.customers).map(g => {
    const c = el("div", "seg-card"); c.style.setProperty("--c", SEG_COLORS[g.id]);
    const facts = el("div", "facts");
    [`${fmt(g.customers)} customers`, `${fmt(g.monthly_orders, 1)} orders/mo`, `₹${fmt(g.avg_order_value_inr)} basket`,
      `${pct(g.promo_share)} promo`, `${pct(g.late_night_share)} late-night`].forEach(t => facts.append(el("span", "", t)));
    c.append(el("h3", "", g.name), facts, el("p", "", g.action)); return c;
  }));
}

async function recommend(e) {
  e?.preventDefault();
  try {
    const r = await api(`/api/recommend?user_id=${+$("#user").value}`);
    $("#recs").replaceChildren(...r.recommendations.map(x => {
      const d = el("div", "rec"); d.append(el("span", "rec-ico", icon(x.cuisine)), el("b", "", x.cuisine), el("span", "", `#${x.restaurant_id} · ★ ${x.rating.toFixed(1)} · ${"₹".repeat(x.price_tier)}`),
        el("span", "", ` · predicted ${x.predicted_rating.toFixed(2)}`)); return d;
    }));
  } catch (err) { $("#recs").replaceChildren(el("p", "muted", err.message)); }
}
$("#rec-form").onsubmit = recommend;

/* ---------- start ---------- */
(async () => {
  if (await detectMode() === "static") {
    $("#asst-note").textContent = "Hosted copy · replays recorded runs of the real pipeline for the suggested questions";
    $("#ops-hint").textContent = "measured in your browser, this visit";
    $("#question").placeholder = "Pick a suggested question above…";
  }
  await loadMeta();
  syncOutputs(); predict(); drift(); fairness(); customers(); recommend(); ops();
  setInterval(ops, 5000);
})();
