// Switchboard control room. Plain JS, no build step: polls /demo/state and draws the board.

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const LANES = { groq: 62, openai: 147, claude: 232 };
const FAULT_LABEL = { slow: "slow (times out)", down: "down (503)", throttled: "throttled (429)" };

let state = null;
let selected = null;           // log entry the user clicked
let newest = null;             // newest entry seen, to spot new traffic
let lastActivity = 0;
let busy = false;
let pollTimer = null;

// ---------- diagram ----------

function el(tag, attrs = {}, parent) {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

function text(parent, x, y, str, cls) {
  const t = el("text", { x, y, class: cls || "" }, parent);
  t.textContent = str;
  return t;
}

function node(svg, id, x, y, w, title, sub) {
  const g = el("g", { class: "node", id: `node-${id}` }, svg);
  el("rect", { x, y, width: w, height: 70, rx: 6 }, g);
  text(g, x + 14, y + 30, title);
  text(g, x + 14, y + 51, sub, "sub");
}

function drawDiagram(providers) {
  const svg = $("diagram");
  svg.innerHTML = "";
  const track = (id, d) => el("path", { id: `t-${id}`, d, class: "track" }, svg);
  track("in", "M160 147 H240");
  track("gc", "M400 147 H470");
  track("cj", "M620 147 H668");
  track("hit", "M545 112 V40 H578");
  track("rl", "M320 182 V250");
  track("fail", "M668 147 V258");
  for (const p of providers) {
    const y = LANES[p.name] ?? 147;
    track(p.name, `M668 147 C 710 147, 712 ${y}, 750 ${y} H760`);
  }
  node(svg, "clients", 20, 112, 140, "Clients", "web app, batch job");
  node(svg, "gate", 240, 112, 160, "Rate limit", "tokens per client key");
  node(svg, "cache", 470, 112, 150, "Cache", "exact, then semantic");
  el("circle", { cx: 668, cy: 147, r: 5, fill: "#5F726B" }, svg);
  text(svg, 586, 45, "Answered from cache", "stub").id = "s-hit";
  text(svg, 334, 262, "429 Over the token limit", "stub").id = "s-rl";
  text(svg, 682, 272, "503 Every provider failed", "stub").id = "s-fail";

  for (const p of providers) {
    const y = LANES[p.name] ?? 147;
    el("circle", { id: `halo-${p.name}`, cx: 772, cy: y, r: 11, class: "halo" }, svg);
    el("circle", { id: `lamp-${p.name}`, cx: 772, cy: y, r: 10, class: "lamp" }, svg);
    text(svg, 794, y - 3, `${p.order}. ${p.name}`, "label");
    text(svg, 794, y + 14, p.model, "sub");
    text(svg, 794, y + 30, "", "fault").id = `fault-${p.name}`;
  }
}

const LAMP = { closed: "#42B36A", "half-open": "#F0B43A", open: "#E8553F" };

function paintLamps(providers) {
  for (const p of providers) {
    const lamp = $(`lamp-${p.name}`);
    if (!lamp) continue;
    lamp.setAttribute("fill", LAMP[p.state]);
    $(`halo-${p.name}`).setAttribute("stroke", LAMP[p.state]);
    $(`fault-${p.name}`).textContent = p.fault ? `Fault: ${FAULT_LABEL[p.fault]}, ${p.fault_clears_in_s} s left` : "";
  }
}

function lightRoute(entry) {
  document.querySelectorAll("#diagram .lit, #diagram .failed").forEach((n) => n.classList.remove("lit", "failed"));
  if (!entry) return;
  const lit = (id) => $(id)?.classList.add("lit");
  lit("t-in"); lit("node-clients"); lit("node-gate");
  if (entry.status === 429) { lit("t-rl"); lit("s-rl"); return; }
  lit("t-gc"); lit("node-cache");
  if (entry.cache === "exact" || entry.cache === "semantic") { lit("t-hit"); lit("s-hit"); return; }
  lit("t-cj");
  for (const a of entry.attempts || []) {
    if (a.error) $(`t-${a.provider}`)?.classList.add("failed");
    if (a.ok) lit(`t-${a.provider}`);
  }
  if (entry.status === 503) { lit("t-fail"); lit("s-fail"); }
}

function pulse(entry) {
  const name = entry.provider;
  const halo = name && $(`halo-${name}`);
  if (!halo) return;
  halo.classList.remove("pulse");
  void halo.getBBox();
  halo.classList.add("pulse");
}

// ---------- words ----------

function describe(e) {
  const who = e.client;
  if (e.status === 429) return `${who}: refused at the rate limit (429). The client should retry in ${e.retry_after} s.`;
  if (e.cache === "exact") return `${who}: same request seen before, answered from the exact cache in ${e.ms} ms. No provider called.`;
  if (e.cache === "semantic") return `${who}: retyped question matched a cached one, answered from the semantic cache in ${e.ms} ms.`;
  const parts = (e.attempts || []).map((a) =>
    a.ok ? `${a.provider} answered` : a.skipped ? `${a.provider} skipped (circuit open)` : `${a.provider} failed`);
  const lead = e.cache === "skip" ? "not cacheable (temperature above 0)" : "cache miss";
  if (e.status === 503) return `${who}: ${lead}, ${parts.join(", ")}. Returned 503 after ${e.ms} ms.`;
  return `${who}: ${lead}, ${parts.join(", then ")} in ${e.ms} ms.`;
}

function hops(e) {
  if (e.status === 429) return `<span class="hop skip">refused, over limit</span>`;
  if (e.cache === "exact" || e.cache === "semantic") return `<span class="hop cache">${e.cache} cache</span>`;
  return (e.attempts || []).map((a) => {
    if (a.ok) return `<span class="hop ok">${a.provider}</span>`;
    if (a.skipped) return `<span class="hop skip">${a.provider} skipped</span>`;
    const why = /429/.test(a.error) ? "429" : /503/.test(a.error) ? "503" : /Timeout/i.test(a.error) ? "timeout" : "error";
    return `<span class="hop err" title="${esc(a.error)}">${a.provider} ${why}</span>`;
  }).join(" → ");
}

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const clock = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const n0 = (v) => Math.round(v || 0).toLocaleString("en-IN");

// ---------- render ----------

function renderCounters(s, log) {
  const lat = log.filter((e) => e.status === 200).map((e) => e.ms).sort((a, b) => a - b);
  const p50 = lat.length ? lat[Math.floor(lat.length / 2)] : null;
  const items = [
    ["Requests", n0(s.requests)],
    ["Cache hit rate", `${Math.round((s.cache_hit_rate || 0) * 100)}%`],
    ["Tokens saved", n0(s.tokens_saved)],
    ["Fallbacks", n0(s.fallbacks)],
    ["Rate limited", n0(s.rate_limited)],
    ["Every provider failed", n0(s.all_failed)],
    ["Median latency", p50 === null ? "–" : `${p50}<small>ms</small>`],
  ];
  $("counters").innerHTML = items.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
}

function renderProviders(providers) {
  const box = $("providers");
  box.innerHTML = providers.map((p) => {
    const stateText = {
      closed: `<b>Healthy</b>, taking traffic`,
      "half-open": `<b class="warn">Testing</b>: the next request decides`,
      open: `<b class="bad">Cut off</b> after ${p.failures_in_a_row} failures, retries in ${Math.ceil(p.retry_in_s)} s`,
    }[p.state];
    const calls = state.stats[`provider_calls:${p.name}`] || 0, fails = state.stats[`provider_failures:${p.name}`] || 0;
    const fault = p.fault ? ` <span class="bad">Fault: ${FAULT_LABEL[p.fault]}, ${p.fault_clears_in_s} s left.</span>` : "";
    const btn = (mode, label) =>
      `<button type="button" data-p="${p.name}" data-mode="${mode}" class="${mode === "healthy" ? "" : "fault-btn"}"
         aria-pressed="${(p.fault || "healthy") === mode}">${label}</button>`;
    return `<div class="provider">
      <span class="lamp ${p.state}" role="img" aria-label="${p.state}"></span>
      <div class="name">${p.order}. ${p.name}<small>${esc(p.model)}</small></div>
      <div class="switch" role="group" aria-label="Simulate a fault on ${p.name}">
        ${btn("healthy", "Healthy")}${btn("slow", "Slow")}${btn("down", "Down")}${btn("throttled", "429")}
      </div>
      <div class="state">${stateText}. ${n0(calls)} answered, ${n0(fails)} failed.${fault}</div>
    </div>`;
  }).join("");
}

function renderLog(log) {
  const body = $("log");
  if (!log.length) { body.innerHTML = `<tr><td colspan="7" class="empty">No requests yet.</td></tr>`; return; }
  body.innerHTML = log.slice(0, 12).map((e, i) => `<tr data-i="${i}" class="${selected && sameEntry(selected, e) ? "selected" : ""}">
      <td class="nowrap">${clock(e.at)}</td><td class="nowrap">${esc(e.client)}</td><td class="q">${esc(e.question)}</td>
      <td>${hops(e)}</td><td class="num status s${e.status}">${e.status}</td><td class="num">${e.ms} ms</td>
      <td class="num">${e.tokens ?? "–"}</td></tr>`).join("");
}

const sameEntry = (a, b) => a && b && a.at === b.at && a.question === b.question && a.client === b.client;

function render() {
  const s = state;
  if (!$("diagram").childElementCount) drawDiagram(s.providers);
  paintLamps(s.providers);
  renderCounters(s.stats, s.log);
  renderProviders(s.providers);
  renderLog(s.log);
  const top = s.log[0];
  if (top && !sameEntry(top, newest)) {
    if (newest) { lastActivity = Date.now(); pulse(top); }
    newest = top;
    selected = null;
  }
  const shown = selected || top;
  lightRoute(shown);
  $("last-route").textContent = shown ? describe(shown) : "Waiting for traffic. Send a question or a burst below.";
  $("since").textContent = `${s.since ? `Counters since ${new Date(s.since * 1000).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}. ` : ""}`
    + `${s.requests_today} of ${s.daily_cap} demo requests used today. Each client key may use ${n0(s.tokens_per_minute)} tokens a minute.`;
  $("cap").textContent = s.daily_cap;
}

// ---------- data ----------

async function refresh() {
  try {
    const r = await fetch("/demo/state", { cache: "no-store" });
    if (!r.ok) {
      const msg = r.status === 404 ? "Demo mode is off on this server, so the board has nothing to show."
        : (await r.json().catch(() => ({}))).error || `The gateway returned ${r.status}.`;
      $("last-route").textContent = msg;
      return;
    }
    state = await r.json();
    render();
  } catch {
    $("last-route").textContent = "Can't reach the gateway. Retrying.";
  }
}

function schedule() {
  clearTimeout(pollTimer);
  if (document.hidden) return;
  const active = busy || Date.now() - lastActivity < 30_000;
  pollTimer = setTimeout(async () => { await refresh(); schedule(); }, active ? 1500 : 12_000);
}

async function send(question, { key = "demo-web", temperature = 0, max_tokens = 120 } = {}) {
  const r = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: { "content-type": "application/json", authorization: `Bearer ${key}` },
    body: JSON.stringify({ model: "auto", temperature, max_tokens, messages: [{ role: "user", content: question }] }),
  });
  const data = await r.json().catch(() => ({}));
  return { status: r.status, data, cache: r.headers.get("x-gateway-cache"), provider: r.headers.get("x-gateway-provider"),
           ms: r.headers.get("x-gateway-ms") };
}

function variant(q, i) {
  const forms = [q, q.toLowerCase(), q.replace(/[?.]$/, ""), q.toUpperCase(), `  ${q}`, q.replace("?", " ?")];
  return forms[i % forms.length];
}

async function burst(kind) {
  if (busy || !state) return;
  busy = true; lastActivity = Date.now(); schedule();
  document.querySelectorAll(".bursts button, #ask button").forEach((b) => (b.disabled = true));
  const qs = state.questions;
  const jobs = kind === "web"
    ? Array.from({ length: 30 }, (_, i) => () => send(variant(qs[Math.floor(Math.random() * 6) + (i % 2) * (i % 5)], i)))
    : Array.from({ length: 60 }, (_, i) => () => send(`${qs[i % qs.length]} Please answer in detail for support ticket ${1000 + i}.`,
        { key: "demo-batch", temperature: 0.7, max_tokens: 800 }));
  const total = jobs.length, tally = { ok: 0, cache: 0, limited: 0, failed: 0, fallback: 0 };
  let done = 0;
  const worker = async () => {
    while (jobs.length) {
      const res = await jobs.shift()();
      done++;
      if (res.status === 200) { tally.ok++; if (res.provider === "cache") tally.cache++; }
      else if (res.status === 429) tally.limited++;
      else tally.failed++;
      $("burst-status").textContent = `${done} of ${total} sent. ${tally.ok} answered (${tally.cache} from cache), `
        + `${tally.limited} refused by the rate limit, ${tally.failed} failed.`;
    }
  };
  await Promise.all(Array.from({ length: kind === "web" ? 4 : 6 }, worker));
  busy = false; lastActivity = Date.now();
  document.querySelectorAll(".bursts button, #ask button").forEach((b) => (b.disabled = false));
  await refresh(); schedule();
}

// ---------- wiring ----------

$("ask").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const q = $("question").value.trim();
  if (!q) return;
  const btn = ev.submitter || $("ask").querySelector("button");
  btn.disabled = true; lastActivity = Date.now();
  const res = await send(q);
  btn.disabled = false;
  const box = $("answer");
  box.hidden = false;
  box.classList.toggle("err", res.status !== 200);
  if (res.status === 200) {
    const how = res.provider === "cache" ? `${res.cache} cache` : `${res.provider}, cache ${res.cache}`;
    box.innerHTML = `${esc(res.data.choices[0].message.content)}<span class="meta">Answered by ${esc(how)} in ${Math.round(res.ms)} ms. Send it again to see the cache.</span>`;
  } else {
    box.innerHTML = `${esc(res.data.error || res.data.detail || "Request failed")}<span class="meta">HTTP ${res.status}</span>`;
  }
  await refresh(); schedule();
});

$("burst-web").addEventListener("click", () => burst("web"));
$("burst-batch").addEventListener("click", () => burst("batch"));

$("providers").addEventListener("click", async (ev) => {
  const b = ev.target.closest("button[data-p]");
  if (!b) return;
  b.parentElement.querySelectorAll("button").forEach((x) => (x.disabled = true));
  await fetch("/demo/faults", { method: "POST", headers: { "content-type": "application/json" },
                                body: JSON.stringify({ provider: b.dataset.p, mode: b.dataset.mode }) });
  lastActivity = Date.now();
  await refresh(); schedule();
});

$("log").addEventListener("click", (ev) => {
  const row = ev.target.closest("tr[data-i]");
  if (!row || !state) return;
  selected = state.log[Number(row.dataset.i)];
  render();
});

document.addEventListener("visibilitychange", () => { if (!document.hidden) { refresh(); schedule(); } });

$("curl").textContent = `curl ${location.origin}/v1/chat/completions \\
  -H "authorization: Bearer demo-web" -H "content-type: application/json" \\
  -d '{"model": "auto", "temperature": 0,
       "messages": [{"role": "user", "content": "Can I cancel my order?"}]}' -i

# Python
from openai import OpenAI
client = OpenAI(base_url="${location.origin}/v1", api_key="demo-web")
client.chat.completions.create(model="auto", temperature=0,
    messages=[{"role": "user", "content": "Can I cancel my order?"}])`;

refresh().then(schedule);
