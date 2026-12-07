"use strict";
/* Static mode: answers the same /api/* calls as server.py from files in data/, so the site runs on any static host.
   Both served models are linear, so the browser scores an order with the exact parameters of the saved pipelines
   (scripts/export_static.py writes them, plus reference predictions that check() compares against). */

const STATIC = (() => {
  const cache = {};
  const load = name => cache[name] ??= fetch(`data/${name}.json`).then(r => { if (!r.ok) throw new Error(`data/${name}.json: ${r.status}`); return r.json(); });
  const sigmoid = z => 1 / (1 + Math.exp(-z));

  function features(M, o) {
    const r = M.restaurants.find(x => x.restaurant_id === +o.restaurant_id);
    if (!r) throw Object.assign(new Error("Unknown restaurant"), { status: 422 });
    const hour = +String(o.order_ts).slice(11, 13);
    const rainy = o.weather === "rain" || o.weather === "heavy_rain" ? 1 : 0;
    const d = o.distance_km;
    const band = d == null || Number.isNaN(d) ? "unknown" : d <= M.band_cuts[0] ? "short" : d <= M.band_cuts[1] ? "medium" : "long";
    return {
      items: o.items, distance_km: d, rider_load: o.rider_load, promo_used: o.promo_used, log_order_value: Math.log1p(o.order_value_inr),
      avg_prep_min: r.avg_prep_min, rating: r.rating, price_tier: r.price_tier,
      hour_sin: Math.sin(2 * Math.PI * hour / 24), hour_cos: Math.cos(2 * Math.PI * hour / 24), is_peak: hour >= 19 && hour <= 21 ? 1 : 0,
      restaurant_freq: M.freq[String(o.restaurant_id)] ?? 0, dist_x_rain: d * rainy,
      city: o.city, weather: o.weather, payment_mode: o.payment_mode, cuisine: r.cuisine, distance_band: band,
    };
  }

  // impute -> scale (numeric), impute -> one-hot with the first category dropped (categorical): the fitted ColumnTransformer
  function transform(p, f) {
    const x = p.numeric.map((c, j) => { const v = f[c] == null || Number.isNaN(f[c]) ? p.median[j] : f[c]; return (v - p.mean[j]) / p.scale[j]; });
    p.categorical.forEach((c, j) => { const v = f[c] ?? p.fill[j]; p.kept[j].forEach(k => x.push(v === k ? 1 : 0)); });
    return x;
  }
  const linear = (p, x) => x.reduce((s, v, j) => s + v * p.coef[j], p.intercept);

  function score(M, o) {
    const f = features(M, o);
    const xe = transform(M.eta, f), xc = transform(M.cancel, f);
    const eta = linear(M.eta, xe), p = sigmoid(linear(M.cancel, xc));
    return { f, eta, p, xc };
  }

  // the same check server.py's Order model applies
  function validate(o) {
    const bad = [];
    if (!(o.items >= 1 && o.items <= 50 && Number.isInteger(o.items))) bad.push("items");
    if (!(o.order_value_inr > 0 && o.order_value_inr <= 50000)) bad.push("order value");
    if (!(o.distance_km > 0 && o.distance_km <= 30)) bad.push("distance");
    if (!(o.rider_load >= 0 && o.rider_load <= 10)) bad.push("rider load");
    if (!/^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}/.test(o.order_ts || "")) bad.push("order time");
    if (bad.length) throw Object.assign(new Error(`Check ${bad.join(", ")}`), { status: 422 });
  }

  /* in-browser monitor: the same fields the service logs, measured here */
  const mon = { n: 0, errors: 0, lat: [], flags: [] };
  const pctile = (a, q) => { const s = [...a].sort((x, y) => x - y), i = (s.length - 1) * q / 100, lo = Math.floor(i); return s[lo] + (s[Math.ceil(i)] - s[lo]) * (i - lo); };

  const routes = {
    async meta() {
      const [M, m] = await Promise.all([load("model"), load("meta")]);
      return { ...m, threshold: M.threshold, bands: M.bands, restaurants: M.restaurants,
        assistant: { ...m.assistant, status: "recorded" }, mode: "static" };
    },
    async order(_, o) {
      const t = performance.now();
      try {
        validate(o);
        const M = await load("model"), { f, eta, p, xc } = score(M, o);
        const band = p < M.bands.confirm ? "low" : p < M.bands.call ? "medium" : "high";
        const groups = new Map();
        xc.forEach((v, j) => { const k = M.cancel.labels[j]; groups.set(k, (groups.get(k) || 0) + v * M.cancel.coef[j]); });
        const drivers = [...groups].filter(([, v]) => Math.abs(v) > 0.02).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 6)
          .map(([feature, v]) => ({ feature, effect: Math.round(v * 1000) / 1000 }));
        const rmse = M.band_rmse[f.distance_band];
        const res = { eta_minutes: eta, eta_range: [Math.max(eta - rmse, 1), eta + rmse], cancel_probability: p,
          baseline_probability: sigmoid(M.cancel.intercept), band, action: M.actions[band],
          action_cost: { low: 0, medium: 15, high: 40 }[band], drivers, versions: M.versions };
        mon.n++; mon.flags.push(p >= M.threshold); mon.flags = mon.flags.slice(-100); mon.lat.push(performance.now() - t); mon.lat = mon.lat.slice(-1000);
        return res;
      } catch (e) { mon.errors++; throw e; }
    },
    async ask(_, q) {
      const runs = await load("assistant"), key = s => s.trim().toLowerCase().replace(/\s+/g, " ");
      const run = runs.find(r => key(r.question) === key(q.question));
      await new Promise(r => setTimeout(r, 700));
      if (!run) throw Object.assign(new Error("This hosted copy replays recorded runs of the suggested questions only. "
        + "Run the project locally (see the README) to ask anything."), { status: 404 });
      return { ...run, recorded: true };
    },
    async drift(params) {
      const g = await load("drift");
      const km = Math.min(Math.max(+params.get("km") || 0, 0), 8), heavy = Math.min(Math.max(+params.get("heavy") || 0.08, 0.08), 0.6);
      const k = `${(Math.round(km * 2) / 2).toFixed(1)}|${(Math.round(heavy * 50) / 50).toFixed(2)}`;
      return { km, heavy, rows: g[k].map(([input, model_feature, psi, flag]) => ({ input, model_feature, psi, flag })) };
    },
    async fairness(params) {
      const g = await load("fairness"), t = Math.min(Math.max(+params.get("threshold") || 0.13, 0.05), 0.6);
      return { threshold: t, ...g[(Math.round(t * 100) / 100).toFixed(2)] };
    },
    segments: () => load("segments"),
    async recommend(params) {
      const [R, M] = await Promise.all([load("recs"), load("model")]), u = +params.get("user_id");
      if (!(u >= 1 && u <= R.top.length && Number.isInteger(u))) throw Object.assign(new Error(`user_id must be between 1 and ${R.top.length}`), { status: 422 });
      return { user_id: u, rated: R.rated[u - 1], recommendations: R.top[u - 1].map(([id, pr]) =>
        ({ ...M.restaurants.find(r => r.restaurant_id === id), predicted_rating: pr })) };
    },
    async ops() {
      return { predictions: mon.n, errors: mon.errors, flagged_share: mon.flags.length ? mon.flags.filter(Boolean).length / mon.flags.length : 0,
        latency: mon.lat.length ? { p50: pctile(mon.lat, 50), p95: pctile(mon.lat, 95), p99: pctile(mon.lat, 99) } : null, assistant: "recorded" };
    },
    health: async () => ({ status: "ok", mode: "static" }),
  };

  async function api(path, body) {
    const url = new URL(path, location.origin), name = url.pathname.replace(/^\/api\//, "");
    if (!routes[name]) throw Object.assign(new Error(`Not found: ${path}`), { status: 404 });
    return routes[name](url.searchParams, body);
  }

  /* reproduces the saved pipelines' predictions on 300 test orders; returns the largest differences */
  async function check() {
    const M = await load("model");
    let de = 0, dp = 0;
    M.check.cases.forEach((c, i) => { const s = score(M, c); de = Math.max(de, Math.abs(s.eta - M.check.eta[i])); dp = Math.max(dp, Math.abs(s.p - M.check.p[i])); });
    return { cases: M.check.cases.length, max_eta_diff: de, max_p_diff: dp };
  }

  return { api, check, score, load };
})();
if (typeof module !== "undefined") module.exports = STATIC;
