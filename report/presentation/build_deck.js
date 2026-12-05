// Final presentation deck (MATH4999). Every number comes from deck_data.json, written by
// `python -m notebooks.presentation_data` from report/tables.
//
// Build:  NODE_PATH=<dir with pptxgenjs, react, react-dom, react-icons, sharp> \
//         node report/presentation/build_deck.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const Lu = require("react-icons/lu");

const HERE = __dirname;
const D = JSON.parse(fs.readFileSync(path.join(HERE, "deck_data.json"), "utf8"));
const OUT = path.join(HERE, "FinalPresentation_SaumikVij.pptx");
const APPLY_THEME = process.env.APPLY_THEME;
const BACKUP = process.env.BACKUP === "1";   // backup slides B1–B11 (off: the talk is 11 slides)

const THEME = {
  name: "Pine and Brass",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2421", lt1: "FFFFFF", dk2: "0E3B34", lt2: "EEF3F1",
    accent1: "1F6B5C", accent2: "B8862B", accent3: "8AA39B", accent4: "A8493B",
    accent5: "506A78", accent6: "D8C9A3", hlink: "1F6B5C", folHlink: "506A78",
  },
};
const HEX = THEME.colors;
const MIST = "C9D8D3";          // light text on dark pine (hex, used on dark slides only)

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";      // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Saumik Vij";
pres.title = "Steadier Portfolios from Noisy Forecasts";
pres.subject = "MATH4999 final presentation";
const C = pres.SchemeColor;
const MATH = "+mj-lt";            // theme heading font (Cambria) for formulas

// ------------------------------------------------------------------ helpers
const pct = (x, k = 0) => `${(100 * x).toFixed(k)}%`;
const f2 = (x) => x.toFixed(2);
const money = (x) => "$" + x.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const minus = (s) => String(s).replace(/^-/, "−");

async function icon(name, color = "FFFFFF") {
  const Comp = Lu[name];
  if (!Comp) throw new Error(`icon ${name} not found`);
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { size: 256, color: "#" + color }));
  const buf = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// Icon in a filled circle: the deck's one repeated motif.
async function badge(slide, name, x, y, d, fill = C.accent1, color = "FFFFFF", id = name) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: `badge ${id}` });
  const s = d * 0.52;
  slide.addImage({ data: await icon(name, color), x: x + (d - s) / 2, y: y + (d - s) / 2, w: s, h: s, objectName: `icon ${id}` });
}

function tag(slide, label, x, y, d, fill = C.accent1, color = C.background1) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: `tag ${label}` });
  slide.addText(label, { x, y, w: d, h: d, align: "center", valign: "middle", margin: 0, fontSize: 13, bold: true, color, isTextBox: true });
}

function card(slide, x, y, w, h, fill = C.background2, name = "card") {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
}

function text(slide, t, opts) {
  slide.addText(t, { isTextBox: true, margin: 0, valign: "top", fontSize: 14, color: C.text1, ...opts });
}

// ------------------------------------------------------------------ layouts
const W = 13.333;
const footer = [
  { text: { text: "Saumik Vij  ·  Risk-aware portfolio recommendation  ·  MATH4999", options: { x: 0.6, y: 6.98, w: 8, h: 0.3, fontSize: 10, color: C.accent5 } } },
];
pres.defineSlideMaster({
  title: "Dark Title", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.8, y: 1.3, w: 8.0, h: 0.4, fontSize: 13, bold: true, color: C.accent2, charSpacing: 2 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.75, w: 8.2, h: 2.45, fontSize: 34, bold: true, color: C.background1, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.35, w: 7.8, h: 0.75, fontSize: 18, color: C.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Content", background: { color: C.background1 },
  objects: [
    ...footer,
    { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.42, w: 9, h: 0.32, fontSize: 12, bold: true, color: C.accent2, charSpacing: 2 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.74, w: 12.13, h: 0.78, fontSize: 30, bold: true, color: C.text2, valign: "top", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.23, y: 6.98, w: 0.5, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
});
pres.defineSlideMaster({
  title: "Dark Divider", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.8, y: 0.9, w: 9, h: 0.4, fontSize: 13, bold: true, color: C.accent2, charSpacing: 2 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.3, w: 11.7, h: 0.95, fontSize: 38, bold: true, color: C.background1, valign: "top", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.23, y: 6.98, w: 0.5, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
});

function content(section, kicker, title) {
  const s = pres.addSlide({ masterName: "Content", sectionTitle: section });
  s.addText(kicker, { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  return s;
}

// Chart text styling shared by every chart
const AX = { catAxisLabelColor: HEX.accent5, valAxisLabelColor: HEX.accent5, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 12, legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.dk1 };

// =================================================================== MAIN
async function build() {
  const T = D.table;
  const FIN = T["Final design (EN + LightGBM, ML risk)"];
  const HEAD = D.pull["Headline S6 (elastic net, sample Σ)"];
  const FPULL = D.pull["Final design (EN + LightGBM, ML Σ)"];
  const TU = D.turnover;
  const R = D.risk;
  const cut = 1 - TU["Elastic net"].s6 / TU["Elastic net"].s5;
  const nudgeRatio = Math.round(D.sensitivity.error_sd / 0.0025);
  const volCut = 1 - R.mse_en / R.mse_trailing;
  const overSample = Math.exp(R.final_bias_sample) - 1, overML = Math.exp(R.final_bias_ml) - 1;
  const SS = D.sim_stats;
  const EX = D.example;
  const exDate = (d) => new Date(d + "T00:00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  const usd = (x) => "$" + Math.round(x).toLocaleString("en-US");

  // ---------------------------------------------------------------- 1. title
  pres.addSection({ title: "Talk" });
  let s = pres.addSlide({ masterName: "Dark Title", sectionTitle: "Talk" });
  s.addText("MATH4999 FINAL YEAR PROJECT  ·  HKUST", { placeholder: "kicker" });
  s.addText("Risk-Aware Portfolio Recommendation via Mean–Variance Optimization with ML-Informed Black–Litterman Views", { placeholder: "title" });
  s.addText("Steady portfolios matched to the investor's risk tolerance, built from noisy machine-learning forecasts", { placeholder: "body" });
  text(s, [
    { text: "Saumik Vij", options: { bold: true, color: C.background1, breakLine: true } },
    { text: "BSc Mathematics  ·  Supervisor: Prof. Shingyu Leung", options: { color: C.accent3, breakLine: true } },
    { text: "1 December 2026", options: { color: C.accent3 } },
  ], { x: 0.8, y: 5.45, w: 7.4, h: 1.1, fontSize: 15 });
  const ms = [], vols = [];
  for (let m = -0.6; m <= 1.81; m += 0.06) { ms.push(+m.toFixed(3)); vols.push(+Math.sqrt(0.35 + 0.9 * (m - 0.35) ** 2).toFixed(4)); }
  s.addChart(pres.charts.SCATTER, [{ name: "risk", values: vols }, { name: "Efficient frontier", values: ms }], {
    x: 9.15, y: 1.05, w: 3.8, h: 5.2, objectName: "frontier motif",
    lineSize: 3, lineDataSymbol: "none", chartColors: [HEX.accent2], showLegend: false,
    valAxisHidden: true, catAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    valAxisLineShow: false, catAxisLineShow: false, plotArea: { fill: { color: HEX.dk2 } },
  });
  s.addShape(pres.shapes.OVAL, { x: 11.75, y: 1.86, w: 0.2, h: 0.2, fill: { color: C.background1 }, line: { color: C.background1 }, objectName: "portfolio dot" });
  s.addNotes(`[0:00–0:27]  Good morning, everyone. I'm Saumik, and my project, supervised by Professor Leung, is about risk-aware portfolio recommendation. I built a tool that takes an amount of money and the level of risk someone is comfortable with, and turns it into a steady stock portfolio, by combining classic portfolio optimization with machine learning through the Black–Litterman model. Let me start with why that's harder than it sounds.`);

  // ---------------------------------------------------------------- 2. problem
  s = content("Talk", "THE PROBLEM", "Textbook optimization overreacts to tiny forecast changes");
  text(s, "The task: split $10,000 across 51 stocks.", { x: 0.6, y: 1.8, w: 6.1, h: 0.5, fontSize: 22, italic: true, color: C.text2, fontFace: MATH });
  const defs = [["Weights  w", "the share of the money in each stock"], ["Expected return  μ", "what each stock should earn next month"], ["Risk  Σ", "volatility (how much each stock swings) and how stocks move together"]];
  for (let i = 0; i < 3; i++) {
    const y = 2.45 + i * 0.45;
    text(s, defs[i][0], { x: 0.6, y, w: 2.15, h: 0.4, fontSize: 14, bold: true, color: C.accent1, fontFace: MATH });
    text(s, defs[i][1], { x: 2.75, y, w: 3.95, h: 0.42, fontSize: 13.5 });
  }
  card(s, 0.6, 3.95, 6.1, 1.4, C.background2, "Markowitz card");
  text(s, [
    { text: "Markowitz (1952): choose the weights to", options: { fontSize: 13, color: C.accent5, breakLine: true } },
    { text: "maximize   μᵀw  −  (γ/2) wᵀΣw", options: { fontSize: 22, fontFace: MATH, color: C.text2, breakLine: true } },
    { text: "expected return minus risk, weighted by γ = how risk-averse the investor is (10 / 5 / 2 for low / medium / high risk tolerance)", options: { fontSize: 12, color: C.accent5 } },
  ], { x: 0.85, y: 4.05, w: 5.7, h: 1.25 });
  text(s, [
    { text: "The catch: ", options: { bold: true } },
    { text: "expected returns are the hardest input to estimate, and the optimizer amplifies any error in them (theorem T5)." },
  ], { x: 0.6, y: 5.55, w: 6.1, h: 0.8, fontSize: 14.5 });
  card(s, 7.15, 1.8, 5.58, 4.6, C.text2, "experiment card");
  text(s, "EXPERIMENT ON OUR DATA", { x: 7.55, y: 2.05, w: 4.8, h: 0.3, fontSize: 11, bold: true, color: C.accent2, charSpacing: 2 });
  text(s, "Shift every stock's expected return by a tiny random amount (about ±0.25% a month) and re-run the optimizer:", { x: 7.55, y: 2.4, w: 4.8, h: 0.85, fontSize: 14, color: C.background1 });
  text(s, pct(D.sensitivity.markowitz), { x: 7.55, y: 3.2, w: 4.8, h: 1.25, fontSize: 76, bold: true, color: C.accent2, fontFace: MATH });
  text(s, "of the portfolio gets reshuffled", { x: 7.55, y: 4.45, w: 4.8, h: 0.45, fontSize: 18, color: C.background1 });
  text(s, `For scale: forecasts are typically off by ${pct(D.sensitivity.error_sd, 1)} a month, so the shift is about ${nudgeRatio}× smaller than a normal forecast error.`,
    { x: 7.55, y: 5.15, w: 4.8, h: 0.9, fontSize: 12, color: MIST });
  s.addNotes(`[0:27–1:21]  Imagine you have ten thousand dollars and fifty-one stocks. To split the money, you need three things: the weights, meaning the share of money in each stock; each stock's expected return for next month; and the risk, which is volatility, how much a stock swings, plus how stocks move together.
Markowitz's classic answer is to maximize expected return minus risk, where gamma measures how risk-averse you are.
The trouble is that expected returns are very hard to estimate, and the optimizer magnifies any mistake in them. On our data, I shifted every expected return by a tiny random amount, about a quarter of a percent a month, ${nudgeRatio} times smaller than a normal forecast error, and ${pct(D.sensitivity.markowitz)} of the portfolio changed. That sensitivity is what I set out to fix.`);

  // ---------------------------------------------------------------- 3. approach
  s = content("Talk", "OUR APPROACH", "The idea: trust each forecast only as far as it has earned");
  const steps = [
    ["LuDatabase", "01", "Data", "51 large US stocks, 4–6 in each of the 11 sectors, so the whole economy is covered. SPY = the market benchmark; T-bills = the risk-free rate."],
    ["LuBrainCircuit", "02", "ML forecasts", "Two models forecast each stock's next-month return; a third forecasts its volatility (risk)."],
    ["LuScale", "03", "Black–Litterman blend", "Start from what market prices imply; move toward the ML views only as far as their past accuracy allows."],
    ["LuShieldCheck", "04", "Optimize → shares", "Long-only (no short selling); ≤ 10% per stock and ≤ 25% per sector, so no single bet dominates."],
  ];
  for (let i = 0; i < 4; i++) {
    const [ic, num, head, body] = steps[i];
    const x = 0.6 + i * (2.8 + 0.31);
    card(s, x, 1.85, 2.8, 3.25, C.background2, `step ${num}`);
    await badge(s, ic, x + 0.28, 2.1, 0.72, C.accent1, "FFFFFF", `step ${num}`);
    text(s, num, { x: x + 1.7, y: 2.18, w: 0.85, h: 0.5, fontSize: 22, bold: true, color: C.accent2, align: "right", fontFace: MATH });
    text(s, head, { x: x + 0.28, y: 3.0, w: 2.3, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
    text(s, body, { x: x + 0.28, y: 3.45, w: 2.3, h: 1.6, fontSize: 13 });
    if (i < 3) s.addShape(pres.shapes.CHEVRON, { x: x + 2.85, y: 3.3, w: 0.2, h: 0.32, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: `arrow ${i}` });
  }
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.35, w: 12.13, h: 1.2, rectRadius: 0.08, fill: { color: C.background1 }, line: { color: C.accent3, width: 1 }, objectName: "analogy" });
  await badge(s, "LuLightbulb", 0.9, 5.58, 0.75, C.accent2, "FFFFFF", "analogy");
  text(s, [
    { text: "Analogy  ", options: { bold: true, color: C.accent2 } },
    { text: "A weather app blends the long-run climate average (the market prior) with today's forecaster (the ML model), and listens to the forecaster only as much as their past hit rate deserves." },
  ], { x: 1.9, y: 5.4, w: 10.6, h: 1.1, fontSize: 15, valign: "middle", italic: true });
  s.addNotes(`[1:21–2:20]  My idea is to trust each forecast only as much as it has earned. The data are 51 large US stocks, four to six from each of the 11 standard sectors, so the whole economy is represented, with the S&P 500 fund as the benchmark and Treasury bills as the risk-free rate.
Two machine-learning models forecast each stock's return for next month, and a third forecasts its volatility. Rather than feeding those forecasts straight into the optimizer, Black–Litterman starts from what market prices already imply, and moves towards the forecasts only as far as their track record justifies. The optimizer then builds a long-only portfolio, with at most 10% in any stock and 25% in any sector, so no single bet dominates.
It's a bit like a weather app that listens to today's forecaster only as much as their past accuracy deserves.`);

  // ---------------------------------------------------------------- 4. BL maths on one stock
  s = content("Talk", "THE KEY MATHS", "Black–Litterman: a Bayesian blend of market and model");
  const rowsBL = [
    ["Prior", "μ ~ N(Π, τΣ),   Π = δΣw_mkt", "Π: the returns that make today's market weights w_mkt optimal; τΣ: how uncertain this prior is."],
    ["Views", "Q = μ + ε,   ε ~ N(0, Ω)", "The ML forecast, with uncertainty Ω taken from the model's past errors."],
    ["Posterior", "μ_BL = Π + τΣ(τΣ + Ω)⁻¹(Q − Π)", "Bayes' rule: a precision-weighted blend (precision = 1 / uncertainty), theorem T6."],
  ];
  for (let i = 0; i < 3; i++) {
    const [head, f, body] = rowsBL[i];
    const y = 1.72 + i * 1.32;
    const dark = i === 2;
    card(s, 0.6, y, 7.0, 1.18, dark ? C.text2 : C.background2, `BL ${head}`);
    text(s, head.toUpperCase(), { x: 0.85, y: y + 0.12, w: 2, h: 0.3, fontSize: 11, bold: true, color: C.accent2, charSpacing: 2 });
    text(s, f, { x: 0.85, y: y + 0.4, w: 6.6, h: 0.42, fontSize: 18, bold: true, color: dark ? C.background1 : C.text2, fontFace: MATH });
    text(s, body, { x: 0.85, y: y + 0.82, w: 6.65, h: 0.32, fontSize: 12, color: dark ? MIST : C.text1 });
  }
  text(s, [{ text: "τ = 0.05: prior uncertainty", options: { breakLine: true } }, { text: "δ = 2.5: market risk aversion" }],
    { x: 4.75, y: 2.1, w: 2.7, h: 0.5, fontSize: 11, align: "right", color: C.accent5 });
  card(s, 7.85, 1.72, 4.88, 3.82, C.background2, "Apple card");
  text(s, `WORKED EXAMPLE  ·  APPLE, ${exDate(EX.t0).toUpperCase()}`, { x: 8.1, y: 1.87, w: 4.5, h: 0.3, fontSize: 11, bold: true, color: C.accent2, charSpacing: 1 });
  const apple = [["Market prior  Π", EX.pi, C.accent1], ["Model's view  Q", EX.q, C.accent5], ["Blend  μ_BL", EX.mu_bl, C.accent2]];
  for (let i = 0; i < 3; i++) {
    const y = 2.27 + i * 0.5;
    text(s, apple[i][0], { x: 8.1, y, w: 2.6, h: 0.42, fontSize: 14, color: C.text1, fontFace: MATH, valign: "middle" });
    text(s, pct(apple[i][1], 2), { x: 10.6, y, w: 1.9, h: 0.42, fontSize: 20, bold: true, color: apple[i][2], align: "right", fontFace: MATH, valign: "middle" });
  }
  const trust = (EX.mu_bl - EX.pi) / (EX.q - EX.pi);
  s.addShape(pres.shapes.LINE, { x: 8.1, y: 3.88, w: 4.4, h: 0, line: { color: C.accent3, width: 1 }, objectName: "divider" });
  text(s, `${pct(EX.mu_bl, 2)} = ${pct(EX.pi, 2)} + ${pct(trust)} × (${pct(EX.q, 2)} − ${pct(EX.pi, 2)})`, { x: 8.1, y: 4.0, w: 4.45, h: 0.45, fontSize: 16, bold: true, color: C.text2, fontFace: MATH });
  text(s, `The blend moved ${pct(trust)} of the way to the model. That share is set by the model's past accuracy (Ω) and by what correlated stocks' forecasts say.`,
    { x: 8.1, y: 4.5, w: 4.45, h: 0.95, fontSize: 12.5 });
  card(s, 0.6, 5.75, 12.13, 0.9, C.background2, "pull band");
  await badge(s, "LuScale", 0.85, 5.88, 0.62, C.accent1, "FFFFFF", "pull");
  text(s, `Across all stocks and 128 months the blend moves ${pct(FPULL.pull)} of the way toward the model (median): enough to use the signal, not enough to chase noise.`,
    { x: 1.7, y: 5.75, w: 10.85, h: 0.9, fontSize: 14, valign: "middle", color: C.text2 });
  s.addNotes(`[2:20–3:09]  Here is how Black–Litterman blends the two. It's a Bayesian model: the prior centres expected returns on Pi, the returns that would make today's market weights optimal, and the machine-learning forecasts, Q, arrive as noisy measurements whose uncertainty, Omega, comes from the model's past errors. Bayes' rule combines them into mu-BL, the prior plus a trust factor times the gap between forecast and prior. That's theorem T6.
Take Apple at the end of February 2026: the market implied ${pct(EX.pi, 2)}, the model forecast ${pct(EX.q, 2)}, and the blend came out at ${pct(EX.mu_bl, 2)}, ${pct(trust)} of the way towards the model. Across all stocks and months it typically moves about ${pct(FPULL.pull)}: enough to use the signal, but not enough to chase noise.`);

  // ---------------------------------------------------------------- 5. theorems
  s = content("Talk", "THE MATHEMATICS", "Why we can trust each step: seven proved results");
  const small = [["T1", "One best portfolio", "always exactly one"], ["T2", "Efficient frontier", "least risk per return"],
    ["T3", "Best return per risk", "w ∝ Σ⁻¹μ"], ["T7", "Tail risk (CVaR)", "never penalizes diversification"]];
  for (let i = 0; i < 4; i++) {
    const [tg, head, line] = small[i];
    const x = 0.6 + i * (2.85 + 0.243);
    card(s, x, 1.72, 2.85, 0.95, C.background2, `theorem ${tg}`);
    tag(s, tg, x + 0.18, 1.92, 0.55);
    text(s, [{ text: head, options: { bold: true, color: C.text2, breakLine: true } }, { text: line, options: { fontSize: 12, color: C.accent1 } }],
      { x: x + 0.88, y: 1.8, w: 1.9, h: 0.8, fontSize: 13.5, valign: "middle" });
  }
  const big = [
    ["T4", "When a portfolio is optimal", "Held stocks earn equal marginal benefit within a sector. ν, λ, η, ρ: the prices of the budget, the zero floor, the 10% cap and the 25% sector cap.", "μᵢ − γ(Σw)ᵢ = ν − λᵢ + ηᵢ + ρ_k(i)", "Proof idea: convex problem, so the KKT (first-order optimality) conditions are enough"],
    ["T5", "Why raw optimization is unstable", "Forecast errors can move the weights a lot, because λ_min(Σ), the smallest eigenvalue of the risk matrix, is tiny.", "‖Δw*‖ ≤ ‖Δμ‖ / (γ λ_min(Σ))", "Proof idea: strong concavity + Cauchy–Schwarz"],
    ["T6", "The Black–Litterman blend", "Bayes' rule and weighted least squares give the same μ_BL.", "μ_BL = [(τΣ)⁻¹+Ω⁻¹]⁻¹[(τΣ)⁻¹Π+Ω⁻¹Q]", "Proof idea: complete the square = weighted least squares"],
  ];
  for (let i = 0; i < 3; i++) {
    const [tg, head, body, f, idea] = big[i];
    const x = 0.6 + i * (3.88 + 0.245);
    card(s, x, 2.9, 3.88, 3.05, C.text2, `theorem ${tg}`);
    tag(s, tg, x + 0.25, 3.1, 0.65, C.accent2, C.background1);
    text(s, head, { x: x + 1.05, y: 3.08, w: 2.7, h: 0.7, fontSize: 16, bold: true, color: C.background1, valign: "middle" });
    text(s, body, { x: x + 0.25, y: 3.92, w: 3.4, h: 0.85, fontSize: 12.5, color: MIST });
    text(s, f, { x: x + 0.25, y: 4.8, w: 3.45, h: 0.45, fontSize: 14, bold: true, color: C.accent2, fontFace: MATH });
    text(s, idea, { x: x + 0.25, y: 5.32, w: 3.4, h: 0.55, fontSize: 12, italic: true, color: C.background1 });
  }
  card(s, 0.6, 6.1, 12.13, 0.68, C.background2, "verified band");
  await badge(s, "LuCircleCheck", 0.78, 6.19, 0.5, C.accent1, "FFFFFF", "status");
  text(s, "Proved on paper, then verified in code on our real data: e.g. in the worked example the optimality conditions hold to within 10⁻⁹, and the two Black–Litterman derivations agree to within 10⁻¹⁰.",
    { x: 1.45, y: 6.1, w: 11.1, h: 0.68, fontSize: 12.5, valign: "middle", color: C.text2 });
  s.addNotes(`[3:09–4:09]  Because this is a maths project, every step is backed by a proof. The top row covers the basics: one best portfolio always exists, the efficient frontier gives the least risk for each level of return, the best return-per-risk portfolio has a closed form, and CVaR, the average loss in the worst 5% of months, never penalizes diversification.
The bottom three carry the argument. T4 says exactly when a portfolio is optimal: stocks held inside their limits earn the same marginal benefit within a sector, and the sector cap gets a price. T5 explains the instability we just saw: the weights can move by up to one over gamma times the smallest eigenvalue of the risk matrix, which is tiny on real data. And T6 proves the Black–Litterman formula in two independent ways. Each result is proved on paper and checked in code on our data.`);

  // ---------------------------------------------------------------- 6. method
  s = content("Talk", "HOW WE TESTED", "A walk-forward backtest: every decision uses only the past");
  const tx0 = 0.9, tx1 = 12.43, yrs = 16 + 8 / 12;
  const tSplit = tx0 + (6 - 1 / 12) / yrs * (tx1 - tx0);
  s.addShape(pres.shapes.RECTANGLE, { x: tx0, y: 1.85, w: tSplit - tx0, h: 0.55, fill: { color: C.accent3 }, line: { color: C.accent3 }, objectName: "timeline train" });
  s.addShape(pres.shapes.RECTANGLE, { x: tSplit, y: 1.85, w: tx1 - tSplit, h: 0.55, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "timeline test" });
  text(s, "Training history", { x: tx0 + 0.15, y: 1.85, w: tSplit - tx0 - 0.3, h: 0.55, fontSize: 14, bold: true, color: C.background1, valign: "middle" });
  text(s, "128 monthly decisions on unseen data (out of sample)", { x: tSplit + 0.2, y: 1.85, w: tx1 - tSplit - 0.4, h: 0.55, fontSize: 14, bold: true, color: C.background1, valign: "middle" });
  for (const [x, lab, al] of [[tx0, "Jan 2010", "left"], [tSplit, "Dec 2015", "center"], [tx1, "Aug 2026", "right"]]) {
    text(s, lab, { x: al === "left" ? x : al === "right" ? x - 1.4 : x - 0.7, y: 2.48, w: 1.4, h: 0.3, fontSize: 12, color: C.accent5, align: al });
  }
  text(s, "EVERY MONTH", { x: 0.6, y: 2.98, w: 4, h: 0.3, fontSize: 11, bold: true, color: C.accent2, charSpacing: 2 });
  const flow = ["Only data up to that month", "Forecast", "Blend + optimize", "Pay 0.10% to trade", "Hold one month"];
  for (let i = 0; i < 5; i++) {
    const x = 0.6 + i * (2.2 + 0.283);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 3.32, w: 2.2, h: 0.75, rectRadius: 0.08, fill: { color: C.background1 }, line: { color: C.accent1, width: 1.25 }, objectName: `flow ${i}` });
    text(s, flow[i], { x: x + 0.1, y: 3.32, w: 2.0, h: 0.75, fontSize: 14, align: "center", valign: "middle", color: C.text2 });
    if (i < 4) s.addShape(pres.shapes.CHEVRON, { x: x + 2.24, y: 3.55, w: 0.18, h: 0.3, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: `flow arrow ${i}` });
  }
  const tiles6 = [
    ["LuChartColumn", "Benchmarks", "Equal weight, the S&P 500 fund, Markowitz"],
    ["LuScale", "Sharpe ratio", "Return per unit of risk"],
    ["LuRefreshCw", "Turnover", "Share of the portfolio traded each month"],
  ];
  for (let i = 0; i < 3; i++) {
    const [ic, head, body] = tiles6[i];
    const x = 0.6 + i * (3.88 + 0.245);
    card(s, x, 4.5, 3.88, 1.95, C.background2, `tile ${head}`);
    await badge(s, ic, x + 0.28, 4.75, 0.68, C.accent1, "FFFFFF", head);
    text(s, head, { x: x + 1.15, y: 4.75, w: 2.6, h: 0.68, fontSize: 17, bold: true, color: C.text2, valign: "middle" });
    text(s, body, { x: x + 0.28, y: 5.6, w: 3.35, h: 0.7, fontSize: 14 });
  }
  s.addNotes(`[4:09–4:48]  To test all of this, I ran a walk-forward backtest. The models are first trained on 2010 to 2015 and then retrained every year. In each of the next 128 months, the tool decides using only the information available at the time, pays a 0.1% trading cost and holds for a month, and automated tests prove it never peeks ahead. I compare it with equal weighting, the S&P 500 fund and Markowitz, using the Sharpe ratio, which is return per unit of risk, and turnover, the share of the portfolio traded each month.`);

  // ---------------------------------------------------------------- 7. ML models
  s = content("Talk", "THE ML MODELS", "What the models predict, and why they need Black–Litterman");
  const models = [
    ["LuSlidersHorizontal", "Elastic net", "predicts next-month return", "A linear model on 13 price signals (momentum, volatility, …) that shrinks weak signals to zero: simple and hard to overfit."],
    ["LuGitBranch", "LightGBM", "predicts next-month return", "Hundreds of small decision trees, each correcting the last: picks up non-linear patterns."],
    ["LuActivity", "Volatility model", "predicts next-month risk", "An elastic net on past volatility (1 week to 1 year) and daily price ranges; its forecasts build the risk matrix Σ."],
  ];
  for (let i = 0; i < 3; i++) {
    const [ic, head, what, body] = models[i];
    const x = 0.6 + i * (3.88 + 0.245);
    card(s, x, 1.72, 3.88, 2.35, C.background2, `model ${head}`);
    await badge(s, ic, x + 0.25, 1.92, 0.62, C.accent1, "FFFFFF", head);
    text(s, [{ text: head, options: { bold: true, fontSize: 16, color: C.text2, breakLine: true } }, { text: what, options: { fontSize: 12, color: C.accent2, bold: true } }],
      { x: x + 1.02, y: 1.9, w: 2.75, h: 0.7, valign: "middle" });
    text(s, body, { x: x + 0.25, y: 2.75, w: 3.4, h: 1.25, fontSize: 13 });
  }
  const ev = [
    ["≈ 0", "Ranking skill for returns", "The optimizer cares which stocks beat others, so we score how well forecasts rank them (0 = random, 1 = perfect)."],
    ["1,100+", "Model versions tested", "Different models, training windows and signals: monthly returns stay hard to predict for all of them."],
    [`−${pct(volCut)}`, "Volatility-forecast error", "compared with the standard estimate, last 3 months' volatility (significant in both halves of the test)."],
  ];
  for (let i = 0; i < 3; i++) {
    const [num, head, body] = ev[i];
    const x = 0.6 + i * (3.88 + 0.245);
    const good = i === 2;
    card(s, x, 4.25, 3.88, 1.6, good ? C.text2 : C.background1, `evidence ${i}`);
    if (!good) s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 4.25, w: 3.88, h: 1.6, rectRadius: 0.08, fill: { color: C.background1 }, line: { color: C.accent3, width: 1 }, objectName: `evidence frame ${i}` });
    text(s, num, { x: x + 0.25, y: 4.35, w: 1.6, h: 0.6, fontSize: 28, bold: true, color: good ? C.accent2 : C.accent1, fontFace: MATH });
    text(s, head, { x: x + 1.75, y: 4.4, w: 2.0, h: 0.55, fontSize: 13, bold: true, color: good ? C.background1 : C.text2, valign: "middle" });
    text(s, body, { x: x + 0.25, y: 4.98, w: 3.45, h: 0.82, fontSize: 11.5, color: good ? MIST : C.text1 });
  }
  card(s, 0.6, 6.02, 12.13, 0.68, C.background2, "takeaway band");
  await badge(s, "LuArrowRight", 0.78, 6.11, 0.5, C.accent2, "FFFFFF", "takeaway");
  text(s, "Noisy return forecasts → used carefully, through Black–Litterman.    Accurate risk forecasts → used directly, in Σ.",
    { x: 1.45, y: 6.02, w: 11.1, h: 0.68, fontSize: 14, bold: true, valign: "middle", color: C.text2 });
  s.addNotes(`[4:48–5:42]  As for the models themselves, the elastic net is a linear model on 13 price signals, such as momentum and volatility, that shrinks weak signals to zero, so it stays simple and hard to overfit. LightGBM combines many small decision trees, each correcting the last, so it can catch non-linear patterns. Both forecast next month's return, and the third model forecasts volatility.
We judge the return forecasts by ranking skill, since the optimizer needs to know which stocks will beat others, and that skill is close to zero across more than 1,100 versions I tested. Monthly returns are mostly noise, which is exactly why the forecasts go through Black–Litterman. The volatility model is a different story: it cuts forecast error by ${pct(volCut)} against the standard three-month estimate, so we use it directly.`);

  // ---------------------------------------------------------------- 8. steadier and more accurate
  s = content("Talk", "THE RESULTS", "A steadier portfolio with more accurate risk");
  s.addChart(pres.charts.BAR, [
    { name: "ML forecasts → Markowitz directly", labels: ["Elastic net", "LightGBM", "MLP"], values: ["Elastic net", "LightGBM", "MLP"].map((m) => Math.round(100 * TU[m].s5)) },
    { name: "ML forecasts → Black–Litterman", labels: ["Elastic net", "LightGBM", "MLP"], values: ["Elastic net", "LightGBM", "MLP"].map((m) => Math.round(100 * TU[m].s6)) },
  ], {
    x: 0.6, y: 1.75, w: 6.9, h: 4.55, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.accent3, HEX.accent1],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0"%"', dataLabelColor: HEX.dk1,
    valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, valAxisMinVal: 0,
    showLegend: true, legendPos: "b", showTitle: true, title: "Share of the portfolio traded per month", titleFontSize: 14, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
    ...AX, objectName: "turnover chart",
  });
  text(s, `Jan 2016 – Aug 2026, medium risk, same forecasts in both bars. With the ML risk model added, the tool trades ${pct(FIN.turnover)} a month, still well below ${pct(TU["Elastic net"].s5)}.`, { x: 0.6, y: 6.3, w: 6.9, h: 0.45, fontSize: 11, color: C.accent5 });
  const call8 = [
    [`−${pct(cut)}`, `less trading (${pct(TU["Elastic net"].s5)} → ${pct(TU["Elastic net"].s6)} of the portfolio a month)`],
    [`${pct(D.sensitivity.markowitz)} → ${pct(D.sensitivity.bl)}`, "of the portfolio reshuffled by the same tiny forecast shift"],
    [`${pct(overSample)} → ${pct(overML)}`, "average overstatement of the portfolio's risk: standard estimate vs our model"],
  ];
  for (let i = 0; i < 3; i++) {
    const y = 1.8 + i * 1.55;
    const dark = i === 1;
    card(s, 7.85, y, 4.88, 1.38, dark ? C.text2 : C.background2, `callout ${i}`);
    text(s, call8[i][0], { x: 8.1, y: y + 0.12, w: 4.4, h: 0.7, fontSize: 32, bold: true, color: dark ? C.accent2 : C.accent1, fontFace: MATH });
    text(s, call8[i][1], { x: 8.1, y: y + 0.85, w: 4.4, h: 0.4, fontSize: 13, color: dark ? C.background1 : C.text1 });
  }
  s.addNotes(`[5:42–6:31]  This is where the approach pays off. The grey bars feed the forecasts straight into Markowitz, and the green bars pass them through Black–Litterman first. Trading drops sharply for all three models: with the elastic net, from ${pct(TU["Elastic net"].s5)} to ${pct(TU["Elastic net"].s6)} of the portfolio a month, a ${pct(cut)} cut that is strongly significant, which means fewer trades, lower costs and a calmer portfolio. With the ML risk model added, the full tool trades ${pct(FIN.turnover)}, still well below ${pct(TU["Elastic net"].s5)}.
The same tiny forecast shift from the start reshuffles ${pct(D.sensitivity.markowitz)} of a Markowitz portfolio, but only ${pct(D.sensitivity.bl)} of this one. And on average, the standard estimate overstates the portfolio's risk by ${pct(overSample)}, while our risk model is off by only ${pct(overML)}.`);

  // ---------------------------------------------------------------- 9. what an investor gets
  s = content("Talk", "WHAT AN INVESTOR GETS", "Growth that matches the risk you choose");
  const SIM = D.sim, REF = D.ref;
  const lines = [
    ["Low risk", SIM["Bot, low risk"], HEX.accent3],
    ["Medium risk", SIM["Bot, medium risk"], HEX.accent1],
    ["High risk", SIM["Bot, high risk"], HEX.accent2],
    ["Markowitz (medium)", REF.series["Markowitz, medium risk"], "1B2421"],
    ["Equal weight", REF.series["Equal weight (1/N)"], HEX.accent5],
    ["SPY index fund", SIM["Market (SPY, buy once)"], HEX.accent4],
  ];
  s.addChart(pres.charts.LINE, lines.map(([lab, vals]) => ({ name: lab, labels: SIM.dates, values: vals })), {
    x: 0.6, y: 1.7, w: 7.6, h: 3.95, chartColors: lines.map((l) => l[2]), lineSize: 2, lineDataSymbol: "none",
    catAxisLabelFrequency: 24, valAxisLabelFormatCode: '"$"#,##0', valGridLine: { color: "E3E8E6", size: 0.5 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "b", showTitle: true, title: "Value of $10,000, followed every month (Dec 2015 – Aug 2026)", titleFontSize: 13, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
    ...AX, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, legendFontSize: 10.5, objectName: "growth chart",
  });
  const rowsI = [
    ["Low risk", SS["Bot, low risk"], HEX.accent1, false],
    ["Medium risk", SS["Bot, medium risk"], HEX.accent2, true],
    ["High risk", SS["Bot, high risk"], HEX.accent1, false],
    ["Markowitz (medium)", REF.stats["Markowitz, medium risk"], "1B2421", false],
    ["Equal weight", REF.stats["Equal weight (1/N)"], HEX.accent5, false],
    ["SPY index fund", SS["Market (SPY, buy once)"], HEX.accent4, false],
  ];
  for (let i = 0; i < rowsI.length; i++) {
    const [lab, st, col, hi] = rowsI[i];
    const y = 1.72 + i * 0.66;
    card(s, 8.5, y, 4.23, 0.58, hi ? C.text2 : C.background2, `result ${lab}`);
    text(s, lab, { x: 8.68, y: y + 0.04, w: 2.4, h: 0.26, fontSize: 12, bold: true, color: hi ? C.background1 : C.text2 });
    text(s, `${pct(st.ann, 1)} a year · vol ${pct(st.vol, 1)} · worst ${minus(pct(st.worst, 1))}`, { x: 8.68, y: y + 0.3, w: 2.95, h: 0.25, fontSize: 10.5, color: hi ? MIST : C.text1 });
    text(s, usd(st.end), { x: 11.15, y: y + 0.04, w: 1.45, h: 0.5, fontSize: 17, bold: true, align: "right", valign: "middle", fontFace: MATH, color: hi ? C.accent2 : col });
  }
  const TL = D.tool;
  card(s, 0.6, 5.8, 12.13, 0.9, C.background2, "example strip");
  await badge(s, "LuCircleCheck", 0.82, 5.95, 0.6, C.accent1, "FFFFFF", "example");
  text(s, [
    { text: "Latest example (data to 31 Aug 2026), $10,000 at medium risk:  ", options: { bold: true, color: C.text2 } },
    { text: `a ${TL.n_target}-stock target bought as ${TL.n_holdings} whole-share holdings, ${money(TL.cash)} left in cash; long-only, ≤ 10% per stock, ≤ 25% per sector, all checked.` },
  ], { x: 1.6, y: 5.8, w: 11.0, h: 0.9, fontSize: 13.5, valign: "middle" });
  {
    const med = SS["Bot, medium risk"], spyS = SS["Market (SPY, buy once)"], mkS = REF.stats["Markowitz, medium risk"], ewS = REF.stats["Equal weight (1/N)"];
    s.addNotes(`[6:31–7:20]  Here's what that means for an investor. Ten thousand dollars invested at the end of 2015, following the tool every month with whole shares and trading costs, grows steadily at whichever risk level you choose. At medium risk it reaches about ${usd(SS["Bot, medium risk"].end)}, with volatility of ${pct(SS["Bot, medium risk"].vol, 1)} and a worst fall of ${pct(-SS["Bot, medium risk"].worst, 0)}, calmer than the S&P 500 fund's ${pct(SS["Market (SPY, buy once)"].vol, 1)} and ${pct(-SS["Market (SPY, buy once)"].worst, 0)}; at high risk, it reaches about ${usd(SS["Bot, high risk"].end)}. Equal weighting and Markowitz grew a little faster, at ${pct(REF.stats["Equal weight (1/N)"].ann, 1)} and ${pct(REF.stats["Markowitz, medium risk"].ann, 1)} a year, but Markowitz had a worst fall of ${pct(-REF.stats["Markowitz, medium risk"].worst, 0)}.
With the latest data, ten thousand dollars at medium risk becomes a ${TL.n_target}-stock target, bought as ${TL.n_holdings} whole-share holdings with ${money(TL.cash)} left in cash, and every rule checked.`);
  }

  // ---------------------------------------------------------------- 10. conclusion
  s = pres.addSlide({ masterName: "Dark Divider", sectionTitle: "Talk" });
  s.addText("CONCLUSION", { placeholder: "kicker" });
  s.addText("Steady, risk-matched portfolios", { placeholder: "title" });
  text(s, "Not built to beat the market: built to give steady returns for the risk you choose.", { x: 0.8, y: 2.25, w: 11.7, h: 0.45, fontSize: 18, color: MIST });
  const concl = [
    ["LuShieldCheck", "Advantage 1: steadier", `Black–Litterman cuts trading by ${pct(cut)}, and a tiny forecast change moves ${pct(D.sensitivity.bl)} of the portfolio instead of ${pct(D.sensitivity.markowitz)}.`, C.accent2],
    ["LuActivity", "Advantage 2: honest risk", `The ML risk model cuts volatility-forecast error by ${pct(volCut)} and the average overstatement of portfolio risk from ${pct(overSample)} to ${pct(overML)}.`, C.accent2],
    ["LuTriangleAlert", "Limitation", "Monthly return forecasts carry little signal, so the tool targets steady, risk-matched returns rather than market-beating ones.", C.accent3],
  ];
  for (let i = 0; i < 3; i++) {
    const [ic, head, body, col] = concl[i];
    const x = 0.8 + i * (3.75 + 0.29);
    card(s, x, 2.95, 3.75, 2.5, C.accent1, `conclusion ${i}`);
    await badge(s, ic, x + 0.28, 3.17, 0.65, col, "FFFFFF", head);
    text(s, head, { x: x + 1.1, y: 3.17, w: 2.55, h: 0.65, fontSize: 16, bold: true, color: C.background1, valign: "middle" });
    text(s, body, { x: x + 0.28, y: 3.98, w: 3.2, h: 1.4, fontSize: 13.5, color: C.background1 });
  }
  text(s, "Thank you. Questions are welcome.", { x: 0.8, y: 5.75, w: 8, h: 0.6, fontSize: 24, bold: true, color: C.accent2, fontFace: MATH });
  text(s, "Saumik Vij  ·  svij@connect.ust.hk", { x: 0.8, y: 6.4, w: 8, h: 0.35, fontSize: 13, color: MIST });
  s.addNotes(`[7:20–8:00]  To bring it together: this tool isn't built to beat the market, but to give steady returns for the risk you choose. It's steadier, because Black–Litterman cuts trading by ${pct(cut)} and small changes in the forecasts no longer reshuffle the portfolio. And its risk is honest, because the ML risk model forecasts volatility more accurately, so on average the risk it states is close to the risk you take. The main limitation is that monthly return forecasts carry little signal, which is why the focus is on steady, risk-matched returns. Thank you; I'm happy to take any questions.`);

  // =================================================================== BACKUP
  if (BACKUP) await backup(T, FIN, HEAD, FPULL, TU, R);

  await pres.writeFile({ fileName: OUT });
  if (APPLY_THEME) {
    const { applyTheme } = require(APPLY_THEME);
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
}

async function backup(T, FIN, HEAD, FPULL, TU, R) {
  let s;
  pres.addSection({ title: "Backup" });
  s = pres.addSlide({ masterName: "Dark Divider", sectionTitle: "Backup" });
  s.addText("BACKUP", { placeholder: "kicker" });
  s.addText("Details for questions", { placeholder: "title" });
  const idx = ["B1  KKT conditions with sector caps (T4)", "B2  Sensitivity of the weights (T5)", "B3  Black–Litterman, two derivations (T6)", "B4  Why μ_BL moves 43%", "B5  Statistical procedures", "B6  Full results table",
    "B7  Survivorship and stock selection", "B8  ML risk model", "B9  Following the tool since 2015", "B10  Tail risk (T7) and T1–T3", "B11  Limitations and future work"];
  text(s, idx.map((t, k) => ({ text: t, options: { breakLine: k < idx.length - 1 } })), { x: 0.8, y: 2.6, w: 6.0, h: 4.2, fontSize: 15, color: C.background1, paraSpaceAfter: 6 });
  s.addNotes("Backup slides. Jump here during Q&A: in slideshow mode, type the slide number and press Enter.");

  // B1 KKT
  s = content("Backup", "B1  ·  THEOREM T4", "KKT conditions with stock and sector caps");
  card(s, 0.6, 1.75, 6.15, 1.95, C.background2, "T4 statement");
  text(s, [
    { text: "w* is optimal iff there are ν, λ ≥ 0, η ≥ 0, ρ ≥ 0 with", options: { fontSize: 13, breakLine: true } },
    { text: "μᵢ − γ(Σw*)ᵢ = ν − λᵢ + ηᵢ + ρ_k(i)", options: { fontSize: 19, fontFace: MATH, color: C.text2, bold: true, breakLine: true } },
    { text: "λᵢwᵢ* = 0,   ηᵢ(wᵢ* − 0.10) = 0,   ρ_k(Σ_{j∈k} wⱼ* − 0.25) = 0", options: { fontSize: 14, fontFace: MATH, color: C.text2, breakLine: true } },
    { text: "S: 11 × 51 sector matrix, each stock in one sector k(i), so (Sᵀρ)ᵢ = ρ_k(i); upper caps only.", options: { fontSize: 12, color: C.accent5 } },
  ], { x: 0.85, y: 1.9, w: 5.75, h: 1.7 });
  text(s, "Proof sketch", { x: 0.6, y: 3.95, w: 6, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  const kkt = ["Lagrangian of min (γ/2)wᵀΣw − μᵀw with budget, bounds and sector caps; ∇L = 0 gives the stationarity line.",
    "Necessary: all constraints are affine (and 1/N is strictly feasible, so Slater holds too).",
    "Sufficient: the objective g is convex, so for any feasible v, g(v) − g(w*) ≥ ∇g(w*)ᵀ(v − w*) ≥ 0 by stationarity, complementary slackness and dual feasibility."];
  text(s, kkt.map((t, k) => ({ text: t, options: { bullet: { type: "number" }, breakLine: k < 2 } })), { x: 0.6, y: 4.35, w: 6.15, h: 2.3, fontSize: 13, paraSpaceAfter: 5 });
  text(s, "What the multipliers mean", { x: 7.15, y: 1.75, w: 5.5, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  const mean = [["0 < wᵢ < 10%", "marginal utility = ν + ρ_k: equal for held stocks within a sector"], ["wᵢ = 0", "ν + ρ_k − λᵢ: not worth buying, hence exact zero weights"], ["wᵢ = 10%", "ν + ρ_k + ηᵢ: would be bought more if the cap allowed"], ["ρ_k > 0", "shadow price of sector k's 25% cap (zero unless it binds)"]];
  for (let i = 0; i < 4; i++) {
    const y = 2.25 + i * 0.98;
    card(s, 7.15, y, 5.58, 0.85, C.background2, `meaning ${i}`);
    text(s, mean[i][0], { x: 7.35, y, w: 1.6, h: 0.85, fontSize: 14, bold: true, color: C.accent1, valign: "middle", fontFace: MATH });
    text(s, mean[i][1], { x: 9.05, y, w: 3.55, h: 0.85, fontSize: 12.5, valign: "middle" });
  }
  text(s, "Checked at the solver's solution on real data (worked example: largest violation 4.3 × 10⁻¹⁰). The sector cap binds in 14 of 128 months for the pre-registered model.", { x: 7.15, y: 6.2, w: 5.58, h: 0.55, fontSize: 11.5, color: C.accent5 });
  s.addNotes("Q: Why are KKT conditions sufficient here? Convex objective plus affine constraints: the first-order condition with the multipliers shows every feasible direction does not improve. Q: Why do some weights hit exactly zero? Their marginal utility is below ν + ρ_k, so λ > 0 pushes them to the bound. Q: Are the multipliers unique? Not necessarily; the weights are (T1).");

  // B2 T5
  s = content("Backup", "B2  ·  THEOREM T5", "Why forecast errors move the weights");
  card(s, 0.6, 1.75, 6.0, 2.2, C.background2, "T5a");
  text(s, [
    { text: "(a) Any closed convex feasible set", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "‖w*(μ₁) − w*(μ₂)‖ ≤ ‖μ₁ − μ₂‖ / (γ λ_min(Σ))", options: { fontSize: 18, fontFace: MATH, color: C.accent1, bold: true, breakLine: true } },
    { text: "Holds even when the active constraints change: the weights move continuously, but can move a lot when λ_min(Σ) is small.", options: { fontSize: 13 } },
  ], { x: 0.85, y: 1.9, w: 5.6, h: 2.0, fontSize: 14 });
  card(s, 6.73, 1.75, 6.0, 2.2, C.background2, "T5b");
  text(s, [
    { text: "(b) No constraints: w* = Σ⁻¹μ / γ", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "‖Δw*‖/‖w*‖ ≤ κ(Σ) ‖Δμ‖/‖μ‖", options: { fontSize: 18, fontFace: MATH, color: C.accent1, bold: true, breakLine: true } },
    { text: "κ(Σ) = λ_max/λ_min; attained with μ on the top eigenvector and Δμ on the bottom one, so the bound is tight.", options: { fontSize: 13 } },
  ], { x: 6.98, y: 1.9, w: 5.6, h: 2.0, fontSize: 14 });
  text(s, "Proof of (a) in three lines", { x: 0.6, y: 4.2, w: 6, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  const t5 = ["Optimality on a convex set: (μ − γΣw*)ᵀ(v − w*) ≤ 0 for every feasible v.", "Apply at w₁ with v = w₂ and at w₂ with v = w₁, add: γ(w₁ − w₂)ᵀΣ(w₁ − w₂) ≤ (μ₁ − μ₂)ᵀ(w₁ − w₂).", "Left ≥ γλ_min‖w₁ − w₂‖², right ≤ ‖μ₁ − μ₂‖‖w₁ − w₂‖ (Cauchy–Schwarz); divide."];
  text(s, t5.map((t, k) => ({ text: t, options: { bullet: { type: "number" }, breakLine: k < 2 } })), { x: 0.6, y: 4.6, w: 6.6, h: 2.0, fontSize: 13, paraSpaceAfter: 5 });
  card(s, 7.55, 4.2, 5.18, 2.4, C.text2, "kappa card");
  text(s, [
    { text: "On our data", options: { bold: true, color: C.accent2, breakLine: true } },
    { text: `κ(Σ): median ${D.kappa.median}, max ${D.kappa.max.toLocaleString("en-US")} over 128 months.`, options: { color: C.background1, breakLine: true } },
    { text: `A 0.25% nudge to the forecasts changes ${pct(D.sensitivity.markowitz)} of the Markowitz portfolio, ${pct(D.sensitivity.bl)} through Black–Litterman.`, options: { color: MIST } },
  ], { x: 7.8, y: 4.4, w: 4.7, h: 2.1, fontSize: 14, paraSpaceAfter: 6 });
  s.addNotes("Q: Does (a) contradict the instability? No — (a) bounds the change by 1/(γλ_min), and λ_min is tiny relative to typical returns, so the bound allows large moves; that's what we see. Q: Why measure turnover as ½‖Δw‖₁? It's the share of the portfolio traded.");

  // B3 T6
  s = content("Backup", "B3  ·  THEOREM T6", "Black–Litterman posterior: two derivations, one answer");
  text(s, "Prior μ ~ N(Π, τΣ),  views Q = Pμ + ε,  ε ~ N(0, Ω);  here P = I", { x: 0.6, y: 1.7, w: 12.13, h: 0.45, fontSize: 17, align: "center", fontFace: MATH, color: C.text2 });
  const der = [
    ["Bayes: complete the square", ["Posterior density ∝ exp(−½[(μ−Π)ᵀ(τΣ)⁻¹(μ−Π) + (Q−Pμ)ᵀΩ⁻¹(Q−Pμ)]).", "Exponent = −½[μᵀMμ − 2μᵀb] + const, with M = (τΣ)⁻¹ + PᵀΩ⁻¹P and b = (τΣ)⁻¹Π + PᵀΩ⁻¹Q.", "Complete the square: μ | Q ~ N(M⁻¹b, M⁻¹)."]],
    ["Generalized least squares", ["Stack both sources: y = [Π; Q] = Xμ + e, X = [I; P], e ~ N(0, diag(τΣ, Ω)).", "GLS: μ̂ = (XᵀV⁻¹X)⁻¹XᵀV⁻¹y.", "XᵀV⁻¹X = M and XᵀV⁻¹y = b: the same μ_BL = M⁻¹b."]],
  ];
  for (let i = 0; i < 2; i++) {
    const x = 0.6 + i * (6.0 + 0.13);
    card(s, x, 2.35, 6.0, 2.95, C.background2, `derivation ${i}`);
    tag(s, String(i + 1), x + 0.25, 2.55, 0.5);
    text(s, der[i][0], { x: x + 0.9, y: 2.55, w: 4.9, h: 0.5, fontSize: 15, bold: true, color: C.text2, valign: "middle" });
    text(s, der[i][1].map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < 2 } })), { x: x + 0.3, y: 3.2, w: 5.5, h: 2.0, fontSize: 12.5, paraSpaceAfter: 5 });
  }
  card(s, 0.6, 5.5, 12.13, 1.15, C.text2, "T6 consequences");
  text(s, [
    { text: "Update form (Woodbury): ", options: { bold: true, color: C.accent2 } },
    { text: "μ_BL = Π + τΣPᵀ(PτΣPᵀ + Ω)⁻¹(Q − PΠ), valid even as Ω → 0 (the code uses it).   ", options: { color: C.background1 } },
    { text: "Cor. 6.1: ", options: { bold: true, color: C.accent2 } },
    { text: "Ω → ∞ gives μ_BL → Π (views ignored); Ω → 0 gives Pμ_BL = Q (views hold exactly).", options: { color: C.background1 } },
  ], { x: 0.85, y: 5.5, w: 11.7, h: 1.15, fontSize: 13, valign: "middle" });
  s.addNotes("Q: Why τ = 0.05? Standard choice (uncertainty of an estimated mean ≈ 1/T); the τ grid 0.01–0.25 is in the ablations: smaller τ trusts the prior more and trades less. Q: Why diagonal Ω? Errors are measured per stock from past forecasts (Ω-A); ensemble-disagreement Ω-B was too confident and traded as much as raw Markowitz.");

  // B4 pull
  s = content("Backup", "B4  ·  ADVISOR POINT", "Why μ_BL moves 43% when Ω is 19 × τΣ");
  const prow = (lab, k, fmt) => [lab, fmt(HEAD[k]), fmt(FPULL[k])];
  const ptab = [
    ["Quantity (median over 128 months)", "Pre-registered (EN, sample Σ)", "Final design (EN + LightGBM, ML Σ)"],
    prow("Pull ‖μ_BL − Π‖ / ‖Q − Π‖", "pull", (v) => pct(v)),
    prow("Ω_ii / (τΣ_ii), median over stocks", "ratio", (v) => v.toFixed(1)),
    prow("Pull if Σ were diagonal", "diagonal_pull", (v) => pct(v)),
    prow("Top eigenvalue ÷ average variance", "top_over_avg", (v) => v.toFixed(1) + "×"),
    prow("Share of ‖Q − Π‖² along the top eigenvector", "share_top", (v) => pct(v)),
    prow("Movement along the top eigenvector", "move_top", (v) => pct(v)),
    prow("Movement in the other directions", "move_rest", (v) => pct(v)),
  ];
  s.addTable(ptab.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: i === 0 || j === 0, color: i === 0 ? "FFFFFF" : HEX.dk1, fill: { color: i === 0 ? HEX.dk2 : i % 2 ? HEX.lt2 : "FFFFFF" }, align: j === 0 ? "left" : "center" } }))), {
    x: 0.6, y: 1.75, w: 7.6, colW: [3.6, 2.0, 2.0], fontSize: 12.5, rowH: 0.48, valign: "middle", margin: 0.08, border: { type: "none" }, objectName: "pull table",
  });
  card(s, 8.55, 1.75, 4.18, 3.85, C.text2, "pull explanation");
  text(s, [
    { text: "With P = I:", options: { bold: true, color: C.accent2, breakLine: true } },
    { text: "μ_BL − Π = τΣ(τΣ + Ω)⁻¹(Q − Π)", options: { fontFace: MATH, color: C.background1, breakLine: true } },
    { text: "If Ω were c·τΣ, every direction would move 1/(1 + c). Ω is diagonal instead, while Σ has a dominant market factor, so the market-wide part of the views moves much further than the stock-specific part.", options: { color: MIST, breakLine: true } },
    { text: "Exactly: pull² = share·move_top² + (1 − share)·move_rest².", options: { color: C.background1 } },
  ], { x: 8.8, y: 1.95, w: 3.7, h: 3.5, fontSize: 13, paraSpaceAfter: 6 });
  text(s, "Source: notebooks/bl_pull.py → report/tables/bl_pull.csv (identity checked to 10⁻¹⁰).", { x: 0.6, y: 5.85, w: 7.6, h: 0.3, fontSize: 11, color: C.accent5 });
  s.addNotes("This answers the mid-term comment that the link between 19 and 43% was under-defined. Key line: the 19× ratio is stock-by-stock; the pull is a norm over the whole vector, dominated by the market factor.");

  // B5 statistics
  s = content("Backup", "B5  ·  ADVISOR POINT", "Statistical procedures, fully specified");
  const stab = [
    ["Procedure", "Exact settings"],
    ["Sharpe ratio 95% CI", "Lo (2002), i.i.d.: SE = √((1 + SR²/2)/T) on monthly excess returns, annualized × √12; T = 128"],
    ["Paired Sharpe test", "Circular block bootstrap, same blocks for both strategies; block 6 months (≈ T^1/3); 10,000 resamples; seed 42; p from the recentred distribution"],
    ["Robustness of the test", "Blocks of 3 and 12 months; Memmel-corrected Jobson–Korkie test"],
    ["Multiple testing (Holm)", "One family of 28: {elastic net, LightGBM, MLP} × {Ω-A, Ω-B, Ω-B-cal} × {S6 vs S5, S6 vs S4, S6 vs 1/N}, plus S6 vs prior only"],
    ["Turnover difference", "Newey–West t, Bartlett kernel, lag ⌊4(T/100)^(2/9)⌋ = 4"],
    ["Volatility forecasts", "Diebold–Mariano test on squared log-volatility errors, both sub-periods"],
    ["Scaling", "Everything monthly (μ, Π, Q excess returns; Σ = daily covariance × 21; Ω monthly); annualize only to report"],
  ];
  s.addTable(stab.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: i === 0 || j === 0, color: i === 0 ? "FFFFFF" : HEX.dk1, fill: { color: i === 0 ? HEX.dk2 : i % 2 ? HEX.lt2 : "FFFFFF" } } }))), {
    x: 0.6, y: 1.75, w: 12.13, colW: [3.0, 9.13], fontSize: 12.5, valign: "middle", margin: 0.08, rowH: 0.58, border: { type: "none" }, objectName: "stats table",
  });
  s.addNotes("Why Holm? Controls the family-wise error rate without assuming independence. Why block bootstrap? Monthly returns are autocorrelated and fat-tailed; blocks keep that structure.");

  // B6 results
  s = content("Backup", "B6  ·  RESULTS", "Full results, Jan 2016 – Aug 2026, 0.10% costs, γ = 5");
  const order = ["Equal weight (1/N)", "SPY index fund", "Minimum variance", "Markowitz, historical μ", "Markowitz, ML μ", "BL + elastic net (pre-registered)", "BL, no views (prior only)", "Final design (EN + LightGBM, ML risk)"];
  const rtab = [["Strategy", "Return p.a.", "Volatility", "Sharpe [95% CI]", "Max drawdown", "CVaR (5%, month)", "Turnover"]];
  for (const k of order) {
    const m = T[k];
    rtab.push([k, pct(m.ret, 1), pct(m.vol, 1), `${f2(m.sharpe)} [${f2(m.lo)}, ${f2(m.hi)}]`, pct(m.mdd, 1), pct(m.cvar, 1), pct(m.turnover)]);
  }
  s.addTable(rtab.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: i === 0 || j === 0 || i === rtab.length - 1, color: i === 0 ? "FFFFFF" : HEX.dk1, fill: { color: i === 0 ? HEX.dk2 : i === rtab.length - 1 ? "F3E7CC" : i % 2 ? HEX.lt2 : "FFFFFF" }, align: j === 0 ? "left" : "center" } }))), {
    x: 0.6, y: 1.75, w: 12.13, colW: [3.83, 1.3, 1.25, 2.05, 1.35, 1.35, 1.0], fontSize: 12.5, valign: "middle", margin: 0.07, rowH: 0.5, border: { type: "none" }, objectName: "results table",
  });
  text(s, "Return: geometric; volatility: s.d. × √12; Sharpe: √12 × mean/s.d. of excess returns; drawdown on the daily path; CVaR: mean of the worst 5% of months.",
    { x: 0.6, y: 6.35, w: 12.13, h: 0.5, fontSize: 11, color: C.accent5 });
  s.addNotes("Q: Why is the final design's turnover higher (52%) than the pre-registered BL (30%)? The ML volatility forecasts change every month, so Σ changes; with the sample Σ it is 30%. Still below raw Markowitz on ML μ (72%).");

  // B7 robustness
  s = content("Backup", "B7  ·  ROBUSTNESS", "Survivorship and stock selection: what holds, what doesn't");
  const r7 = [
    ["Holds", "LuShieldCheck", C.accent1, [`BL cut turnover in ${Math.round(20 * D.r2.share_less)}/20 random universes (median ${pct(D.r2.s5_turn)} → ${pct(D.r2.s6_turn)}) and in a 2015-liquidity universe.`, `Views vs prior Sharpe: median ${minus(D.r2.diff_med.toFixed(2))} (range ${minus(D.r2.diff_min.toFixed(2))} to +${D.r2.diff_max.toFixed(2)}): no edge anywhere.`, `1/N return on our 51: ${pct(D.r2.orig_s1_ret, 1)}, the same as the random median (${pct(D.r2.rand_s1_ret, 1)}).`]],
    ["Qualified", "LuTriangleAlert", C.accent4, [`Optimized Sharpe ratios on our 51 are near the top: S6 ${f2(D.r2.orig_s6_sharpe)} vs random median ${f2(D.r2.rand_s6_sharpe)} (beats 19 of 20).`, "A universe chosen with 2015 data only is just as high, so the cause is likely large, liquid stocks rather than hindsight.", "All universes are today's index members: the full survivorship bias needs delisted firms (e.g. CRSP)."]],
  ];
  for (let i = 0; i < 2; i++) {
    const [head, ic, col, items] = r7[i];
    const x = 0.6 + i * (6.0 + 0.13);
    card(s, x, 1.75, 6.0, 4.85, C.background2, `robust ${head}`);
    await badge(s, ic, x + 0.28, 1.97, 0.62, col, "FFFFFF", head);
    text(s, head, { x: x + 1.1, y: 1.97, w: 4.6, h: 0.62, fontSize: 18, bold: true, color: C.text2, valign: "middle" });
    text(s, items.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < 2 } })), { x: x + 0.3, y: 2.85, w: 5.45, h: 3.6, fontSize: 13.5, paraSpaceAfter: 10 });
  }
  s.addNotes("22 universes of 51 stocks with the original sector counts: original, 2015 liquidity, 20 random draws from the 417 S&P 500 members with full history. Relative conclusions hold everywhere; levels depend on the stocks.");

  // B8 risk model
  s = content("Backup", "B8  ·  ML RISK MODEL", "Better volatility forecasts, honest risk, same Sharpe");
  const rk = [["Next-month volatility forecast", "Error (MSE of log vol)", "vs elastic net"], ["Trailing 63-day volatility", R.mse_trailing.toFixed(3), `+${pct(R.mse_trailing / R.mse_en - 1)}`], ["HAR (daily / weekly / monthly)", R.mse_har.toFixed(3), `+${pct(R.mse_har / R.mse_en - 1)}`], ["Elastic net on 6 volatility inputs", R.mse_en.toFixed(3), "—"]];
  s.addTable(rk.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: i === 0 || j === 0, color: i === 0 ? "FFFFFF" : HEX.dk1, fill: { color: i === 0 ? HEX.dk2 : i % 2 ? HEX.lt2 : "FFFFFF" }, align: j === 0 ? "left" : "center" } }))), {
    x: 0.6, y: 1.75, w: 7.3, colW: [3.5, 2.1, 1.7], fontSize: 13, valign: "middle", margin: 0.08, rowH: 0.5, border: { type: "none" }, objectName: "risk table",
  });
  const b8 = [`Diebold–Mariano: elastic net better than both baselines in 2016–21 and 2022–26 (all p ≤ ${R.dm_p_max.toFixed(2)}).`, "Σ = D·R·D: D = forecast volatilities, R = trailing 252-day correlation.", `Stated vs realized portfolio volatility: overstated by ${pct(Math.exp(R.bias_ml) - 1)} (ML Σ) vs ${pct(Math.exp(R.bias_sample) - 1)} (sample Σ).`, `But for the no-views portfolio: Sharpe ${f2(R.prior_ml_sharpe)} vs ${f2(T["BL, no views (prior only)"].sharpe)} (p = ${D.tests.mlsigma_vs_prior_p.toFixed(2)}), turnover ${pct(R.prior_ml_turnover)} vs ${pct(T["BL, no views (prior only)"].turnover)}.`];
  text(s, b8.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < b8.length - 1 } })), { x: 0.6, y: 4.05, w: 7.3, h: 2.6, fontSize: 13.5, paraSpaceAfter: 6 });
  card(s, 8.3, 1.75, 4.43, 4.85, C.text2, "risk verdict");
  text(s, [
    { text: "Verdict", options: { bold: true, color: C.accent2, breakLine: true } },
    { text: "The one ML result that held out of sample. It makes the tool's risk numbers more truthful, which matters to a user, but it does not raise risk-adjusted return, and it roughly doubles trading because Σ changes every month.", options: { color: C.background1 } },
  ], { x: 8.55, y: 1.95, w: 3.95, h: 4.4, fontSize: 14, paraSpaceAfter: 8 });
  s.addNotes("Approved by the supervisor (30 Nov) and now used by the tool. HAR = heterogeneous autoregressive model of Corsi (2009).");

  // B9 wealth
  s = content("Backup", "B9  ·  THE TOOL OVER TIME", "Following the tool every month from December 2015");
  const sim = D.sim;
  const lab = sim.dates;
  s.addChart(pres.charts.LINE, [
    { name: "Tool, low risk", labels: lab, values: sim["Bot, low risk"] },
    { name: "Tool, medium risk", labels: lab, values: sim["Bot, medium risk"] },
    { name: "Tool, high risk", labels: lab, values: sim["Bot, high risk"] },
    { name: "SPY, bought once", labels: lab, values: sim["Market (SPY, buy once)"] },
  ], {
    x: 0.6, y: 1.7, w: 8.6, h: 4.95, chartColors: [HEX.accent3, HEX.accent1, HEX.accent2, HEX.accent4], lineSize: 2, lineDataSymbol: "none",
    catAxisLabelFrequency: 24, valAxisLabelFormatCode: '"$"#,##0', valGridLine: { color: "E3E8E6", size: 0.5 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "b", showTitle: true, title: "Value of $10,000 (whole shares, 0.10% costs)", titleFontSize: 14, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
    ...AX, objectName: "wealth chart",
  });
  const last = (k) => sim[k][sim[k].length - 1];
  const endv = [["Low risk", last("Bot, low risk")], ["Medium risk", last("Bot, medium risk")], ["High risk", last("Bot, high risk")], ["SPY", last("Market (SPY, buy once)")]];
  for (let i = 0; i < 4; i++) {
    const y = 1.75 + i * 1.2;
    card(s, 9.5, y, 3.23, 1.05, i === 3 ? C.background2 : C.background2, `end ${i}`);
    text(s, "$" + Math.round(endv[i][1]).toLocaleString("en-US"), { x: 9.72, y: y + 0.08, w: 2.9, h: 0.55, fontSize: 24, bold: true, color: i === 3 ? C.accent4 : C.accent1, fontFace: MATH });
    text(s, `${endv[i][0]}, 31 Aug 2026`, { x: 9.72, y: y + 0.63, w: 2.9, h: 0.32, fontSize: 12 });
  }
  text(s, "Whole shares, 0.10% trading costs.", { x: 9.5, y: 6.55, w: 3.23, h: 0.4, fontSize: 10.5, color: C.accent5 });
  s.addNotes("Higher risk tolerance → higher growth and deeper falls, as expected. The medium setting trails SPY over this bull market; consistent with 'competitive, not better'.");

  // B10 T7 + T1-T3
  s = content("Backup", "B10  ·  THEOREMS T7, T1–T3", "Tail risk, and the classical results");
  card(s, 0.6, 1.75, 6.0, 4.85, C.background2, "T7");
  text(s, [
    { text: "T7: CVaR is coherent, VaR is not", options: { bold: true, color: C.text2, fontSize: 16, breakLine: true } },
    { text: "CVaR_α(L) = min_ζ { ζ + E[(L − ζ)⁺] / (1 − α) }", options: { fontFace: MATH, color: C.accent1, bold: true, breakLine: true } },
    { text: "Subadditive: (L₁ + L₂ − ζ₁ − ζ₂)⁺ ≤ (L₁ − ζ₁)⁺ + (L₂ − ζ₂)⁺, so evaluating at ζ₁ + ζ₂ gives CVaR(L₁ + L₂) ≤ CVaR(L₁) + CVaR(L₂).", options: { breakLine: true } },
    { text: "VaR counterexample: two independent loans, each losing 100 with probability 4%. VaR₉₅ of each is 0, but P(at least one loss) = 7.84% > 5%, so VaR₉₅(A + B) = 100 > 0 + 0.", options: {} },
  ], { x: 0.85, y: 1.95, w: 5.55, h: 4.5, fontSize: 13.5, paraSpaceAfter: 9 });
  const cl = [["T1", "Compact convex feasible set (1/N is feasible: 6/51 ≈ 11.8% ≤ 25% per sector) and strictly concave objective → unique optimum."],
    ["T2", "Lagrange with 1ᵀw = 1, μᵀw = m: w = Σ⁻¹(λ1 + ημ); D = AC − B² > 0 by Cauchy–Schwarz; frontier is a parabola, vertex = minimum variance."],
    ["T3", "Cauchy–Schwarz: μᵀw ≤ √(μᵀΣ⁻¹μ) √(wᵀΣw), equality at w ∝ Σ⁻¹μ; exists iff 1ᵀΣ⁻¹μ > 0."]];
  for (let i = 0; i < 3; i++) {
    const y = 1.75 + i * 1.65;
    card(s, 6.73, y, 6.0, 1.5, C.background2, `classical ${cl[i][0]}`);
    tag(s, cl[i][0], 6.93, y + 0.2, 0.55);
    text(s, cl[i][1], { x: 7.65, y: y + 0.12, w: 4.9, h: 1.25, fontSize: 12.5, valign: "middle" });
  }
  s.addNotes("Why report CVaR? A variance optimizer controls average swings; CVaR checks the worst months, and because it is coherent it rewards diversification, which VaR can fail to do.");

  // B11 limitations
  s = content("Backup", "B11  ·  OUTLOOK", "Limitations and future work");
  const lim = [["LuHistory", "Survivorship", "Today's index members only; needs delisted firms (CRSP) to measure the full bias."], ["LuCalendarRange", "One sample", "128 months, one long bull market with two sharp falls (2020, 2022)."], ["LuBuilding2", "Market caps", "Approximated with today's share counts, so Π uses approximate market weights."], ["LuSparkles", "Future work", "Richer data (fundamentals, text) for views; Ledoit–Wolf shrinkage; views on sectors instead of stocks."]];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + (i % 2) * (6.0 + 0.13), y = 1.75 + Math.floor(i / 2) * 2.5;
    card(s, x, y, 6.0, 2.3, C.background2, `limit ${i}`);
    await badge(s, lim[i][0], x + 0.3, y + 0.3, 0.65, i === 3 ? C.accent2 : C.accent1, "FFFFFF", lim[i][1]);
    text(s, lim[i][1], { x: x + 1.15, y: y + 0.3, w: 4.6, h: 0.65, fontSize: 17, bold: true, color: C.text2, valign: "middle" });
    text(s, lim[i][2], { x: x + 0.3, y: y + 1.12, w: 5.4, h: 1.05, fontSize: 14 });
  }
  s.addNotes("If asked what I'd do with more time: better data for views (the bottleneck is signal, not the optimizer), and test on a survivorship-free database.");
}

build().catch((e) => { console.error(e); process.exit(1); });
