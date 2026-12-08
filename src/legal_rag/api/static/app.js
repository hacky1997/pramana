// Agentic Legal RAG, client.
// Security: every piece of server/user text is inserted with textContent or text nodes,
// never innerHTML (answers can quote scraped web pages). No inline scripts (CSP).
"use strict";

const $ = (id) => document.getElementById(id);
const AUTH = document.body.dataset.auth === "true";
let sessionId = null;
let busy = false;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function headers() {
  const h = { "Content-Type": "application/json" };
  const key = sessionStorage.getItem("apiKey");
  if (AUTH && key) h["Authorization"] = "Bearer " + key;
  return h;
}

function setStatus(text, kind) {
  const s = $("status");
  s.textContent = text;
  s.className = "badge text-bg-" + kind;
}

// Render answer text, turning [n] markers into buttons that open the cited chunk.
function renderAnswer(node, text, citations) {
  node.replaceChildren();
  const byN = new Map((citations || []).map((c) => [c.n, c]));
  const parts = text.split(/(\[\d{1,2}\])/);
  for (const part of parts) {
    const m = part.match(/^\[(\d{1,2})\]$/);
    const cite = m && byN.get(Number(m[1]));
    if (cite) {
      const b = el("button", "cite-chip", part);
      b.type = "button";
      b.title = `${cite.source} #${cite.chunk_index}`;
      b.addEventListener("click", () => showSource(cite));
      node.appendChild(b);
    } else {
      node.appendChild(document.createTextNode(part));
    }
  }
}

async function showSource(cite) {
  $("source-meta").textContent = `[${cite.n}] ${cite.source}, chunk #${cite.chunk_index}`;
  $("source-text").textContent = cite.snippet + " …";
  try {
    const r = await fetch("/chunks/" + encodeURIComponent(cite.chunk_id), { headers: headers() });
    if (r.ok) $("source-text").textContent = (await r.json()).text;
  } catch (_) { /* keep the snippet */ }
}

function describeStep(ev) {
  const lines = [];
  if (ev.node === "route" && ev.path) lines.push(`Route: ${ev.path === "agent" ? "research agent" : "fast lookup"} (${ev.route_reason || ""})`);
  if (ev.node === "escalate") lines.push("Fast lookup found nothing, handing over to the research agent");
  if (ev.node === "grade" && ev.grader_decision) lines.push(`Retrieved passages ${ev.grader_decision === "YES" ? "answer" : "don't answer"} the question`);
  if (ev.node === "rewrite") lines.push("Rewriting the search query");
  for (const t of ev.tools || []) {
    const arg = t.args.query || t.args.number || t.args.id || (t.args.evidence ? t.args.evidence.join(", ") : "");
    lines.push(`🔧 ${t.tool}(${arg}) → ${t.tool === "finish" ? "done" : t.n_results + " results"}`);
  }
  if (ev.node === "verify" && ev.verdict) lines.push(`Verification: ${ev.verdict}${ev.verifier_feedback ? ": " + ev.verifier_feedback : ""}`);
  if (ev.budget_note) lines.push(`⏱ ${ev.budget_note}`);
  return lines;
}

function addMessage(who, cls) {
  const box = el("div", "msg " + cls);
  box.appendChild(el("div", "who", who));
  $("chat").appendChild(box);
  $("welcome")?.remove();
  return box;
}

async function* sseEvents(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      let event = "message", data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (data) yield [event, JSON.parse(data)];
    }
  }
}

async function ask(query) {
  busy = true;
  $("ask-btn").disabled = true;
  setStatus("thinking…", "warning");

  addMessage("You", "user").appendChild(el("div", "answer", query));
  const box = addMessage("Assistant", "agent");
  const timeline = box.appendChild(el("div", "timeline"));
  const answer = box.appendChild(el("div", "answer streaming"));
  const scroll = () => { $("chat").scrollTop = $("chat").scrollHeight; };

  const topK = Number($("top_k").value);
  const body = { query, template_name: $("template_name").value };
  if (topK > 0) body.top_k = topK;
  if ($("llm_provider").value) body.llm_provider = $("llm_provider").value;
  if (sessionId) body.session_id = sessionId;

  try {
    const r = await fetch("/chat/stream", { method: "POST", headers: headers(), body: JSON.stringify(body) });
    if (!r.ok) {
      let detail = `HTTP ${r.status}`;
      try { detail = JSON.stringify((await r.json()).detail); } catch (_) {}
      if (r.status === 401) detail = "API key required (enter it in the sidebar).";
      if (r.status === 429) detail = `Too many requests, retry in ${r.headers.get("Retry-After")}s.`;
      throw new Error(detail);
    }
    let draft = "";
    for await (const [event, data] of sseEvents(r)) {
      if (event === "meta") sessionId = data.session_id;
      else if (event === "step") describeStep(data).forEach((l) => timeline.appendChild(el("div", "", l)));
      else if (event === "token") { draft += data.text; answer.textContent = draft; }
      else if (event === "reset") { draft = ""; answer.textContent = ""; timeline.appendChild(el("div", "", "Rewriting the answer to fix unsupported claims…")); }
      else if (event === "final") finish(box, answer, data);
      else if (event === "error") throw new Error(data.detail);
      scroll();
    }
    setStatus("ready", "success");
  } catch (err) {
    answer.classList.remove("streaming");
    box.appendChild(el("div", "warn", "Error: " + err.message));
    setStatus("error", "danger");
  } finally {
    busy = false;
    $("ask-btn").disabled = false;
    scroll();
  }
}

function finish(box, answer, data) {
  answer.classList.remove("streaming");
  renderAnswer(answer, data.answer, data.citations);
  if (data.citations.length) {
    const list = box.appendChild(el("div", "citations"));
    for (const c of data.citations) {
      const b = el("button", "cite-chip", `[${c.n}] ${c.source} #${c.chunk_index}`);
      b.type = "button";
      b.addEventListener("click", () => showSource(c));
      list.appendChild(b);
    }
  }
  const verified = { supported: "✓ verified", no_answer: "no answer in corpus", unverified: "⚠ not verified" }[data.verdict] || data.verdict;
  box.appendChild(el("div", "meta",
    `${data.path} · ${verified} · ${data.latency}s · ${data.usage.llm_calls} LLM calls · ${data.llm_provider}`));
  if (data.budget_note) box.appendChild(el("div", "warn", "Stopped early: " + data.budget_note));
  if (data.error && data.verdict !== "supported") box.appendChild(el("div", "warn", "Warning: " + data.error));
}

document.addEventListener("DOMContentLoaded", async () => {
  if (AUTH) {
    $("auth-box").classList.remove("d-none");
    $("api_key").value = sessionStorage.getItem("apiKey") || "";
    $("api_key").addEventListener("change", (e) => sessionStorage.setItem("apiKey", e.target.value.trim()));
  }
  $("top_k").addEventListener("input", (e) => { $("k_val").textContent = e.target.value === "0" ? "auto" : e.target.value; });
  $("new-chat").addEventListener("click", () => {
    sessionId = null;
    $("chat").replaceChildren(el("p", "text-muted text-center my-5", "New conversation."));
  });
  $("ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = $("query").value.trim();
    if (!q || busy) return;
    $("query").value = "";
    ask(q);
  });
  try {
    const r = await fetch("/ready");
    const info = await r.json();
    setStatus(r.ok ? `ready · ${info.indexed_chunks} chunks` : "loading…", r.ok ? "success" : "secondary");
    // "Server default" keeps the configured provider and its fallbacks; a named one answers alone.
    $("llm_provider").options[0].textContent = `Server default (${info.llm_provider}, with fallback)`;
    for (const name of info.llm_providers || []) $("llm_provider").appendChild(el("option", "", name)).value = name;
  } catch (_) { setStatus("offline", "danger"); }
});
