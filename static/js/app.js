/*
  static/js/app.js  --  the page's behaviour (talks to Flask, draws the result).

  DATA FLOW (read top to bottom)
    page loads  -> loadEngineStatus()  -> GET  /api/health   -> shows engine mode
    user clicks -> analyze(url)        -> POST /api/analyze   -> JSON result
                -> render(result)      -> fills the empty HTML in index.html

  WHAT THE RESULT JSON LOOKS LIKE (made by engine/hybrid.py)
    { ok, url, verdict, risk_score, ml_probability, heuristic_score,
      heuristic_flags:[{rule,severity,weight,message}],
      model_factors:[{label,value,impact,direction}],
      url_parts:{userinfo,host,is_ip,subdomain,domain,suffix,path},
      thresholds:{suspicious,phishing}, mode, data_mode, allowlisted, latency_ms }

  SECURITY: all text from the server or the user is inserted with
  textContent (via the el() helper), NEVER innerHTML, so a hostile URL
  cannot run code in the page (XSS).
*/
"use strict";

// ---- 1. Grab the page elements we need (ids come from index.html) ----
const form = document.getElementById("check-form");
const input = document.getElementById("url-input");
const button = document.getElementById("check-button");
const errorBox = document.getElementById("error");
const resultBox = document.getElementById("result");

// Text shown to the user for each verdict / severity value from the server
const VERDICT_TEXT = { safe: "Low risk", suspicious: "Suspicious", phishing: "Likely phishing" };
const SEVERITY_TEXT = { high: "High severity", medium: "Medium severity", low: "Low severity" };
// What part of the link the machine-learning model looked at (from model_meta.json)
const DATA_MODE_TEXT = {
  full_url: "the full link",
  host_only: "the website name only",
  domain_only: "the main domain only",
};

// ---- 2. Small helpers ----

/** Make an element with optional CSS class and TEXT (safe: uses textContent). */
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** Remove all children of an element (used before redrawing). */
function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
  resultBox.hidden = true;
}

// ---- 3. Engine status line under the title ----
async function loadEngineStatus() {
  const status = document.getElementById("engine-status");
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.mode === "hybrid") {
      status.textContent = "Engine: rules + machine-learning model + explanations";
      status.className = "engine is-ok";
    } else {
      status.textContent = "Engine: rules only. No trained model found, so ML scores are off.";
      status.className = "engine is-limited";
    }
  } catch (e) {
    status.textContent = "Cannot reach the server. Is `python app.py` running?";
  }
}

// ---- 4. Send the URL to Flask ----
async function analyze(url) {
  errorBox.hidden = true;
  button.disabled = true;
  button.textContent = "Checking…";
  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: url }),
    });
    const data = await res.json();
    // Server answers 400 with {ok:false, error:"..."} for bad input
    if (!res.ok || !data.ok) {
      showError(data.error || "Something went wrong. Try again.");
      return;
    }
    render(data);
  } catch (e) {
    showError("Could not reach the server. Check that it is running, then try again.");
  } finally {
    button.disabled = false;
    button.textContent = "Check link";
  }
}

// ---- 5. Drawing the result (one small function per part of the page) ----

/** Verdict word, score number, meter fill and the two cut-off tick marks. */
function renderVerdict(r) {
  const box = document.getElementById("verdict-box");
  box.className = "verdict verdict-" + r.verdict;          // colour comes from CSS
  document.getElementById("verdict-word").textContent = VERDICT_TEXT[r.verdict] || r.verdict;
  document.getElementById("score-number").textContent = Math.round(r.risk_score);

  document.getElementById("meter-fill").style.width = r.risk_score + "%";
  // Ticks sit exactly where the server switches verdicts (0..1 -> percent)
  document.getElementById("tick-suspicious").style.left = r.thresholds.suspicious * 100 + "%";
  document.getElementById("tick-phishing").style.left = r.thresholds.phishing * 100 + "%";

  // Show where the score came from: rules, and the model if it ran
  let text = "Rule score " + r.heuristic_score.toFixed(2);
  text += r.ml_probability === null
    ? ". Model not loaded, so this verdict uses the rules alone."
    : ". Model probability of phishing " + r.ml_probability.toFixed(2) + ".";
  // Trusted-list sites are capped at low risk; the rule flags below stay visible for information
  if (r.allowlisted) {
    text += " This site is on the built-in trusted list, so the verdict is capped at low risk. "
      + "Any warnings below are informational.";
  }
  document.getElementById("breakdown").textContent = text;
}

/** The URL split into coloured parts (each part is a <span> with a seg-* class). */
function renderAnatomy(parts) {
  const box = document.getElementById("anatomy");
  clear(box);
  const add = (text, cls) => { if (text) box.appendChild(el("span", cls, text)); };

  add(parts.userinfo ? parts.userinfo + "@" : "", "seg-userinfo");
  if (parts.is_ip) {
    add(parts.host, "seg-domain");                    // an IP has no subdomain/ending
  } else {
    add(parts.subdomain ? parts.subdomain + "." : "", "seg-sub");
    add(parts.domain, "seg-domain");
    add(parts.suffix ? "." + parts.suffix : "", "seg-tld");
  }
  add(parts.path, "seg-path");
}

/** List of rule flags (Stage 1 explanation). */
function renderFlags(flags) {
  const list = document.getElementById("flags");
  clear(list);
  if (flags.length === 0) {
    list.appendChild(el("li", "empty", "No warning signs found by the rules."));
    return;
  }
  flags.forEach((f) => {
    const item = el("li", "flag flag-" + f.severity);
    item.appendChild(el("span", "flag-level", SEVERITY_TEXT[f.severity] || f.severity));
    item.appendChild(el("span", "flag-message", f.message));
    list.appendChild(item);
  });
}

/** SHAP bars (Stage 2 explanation): left = pushed toward legit, right = toward phishing. */
function renderFactors(factors, mode) {
  const list = document.getElementById("factors");
  const hint = document.getElementById("factors-hint");
  clear(list);

  if (mode !== "hybrid") {
    hint.textContent = "";
    list.appendChild(el("li", "empty", "Not available: no trained model is loaded."));
    return;
  }
  if (factors.length === 0) {
    hint.textContent = "";
    list.appendChild(el("li", "empty", "Model factors are unavailable (the explanation library did not start)."));
    return;
  }
  hint.textContent = "Bars to the right pushed the model toward “phishing”, bars to the left toward “legitimate”.";

  // Longest bar = half the track; everything else is scaled relative to it
  const maxImpact = Math.max(...factors.map((f) => Math.abs(f.impact)), 1e-9);
  factors.forEach((f) => {
    const item = el("li", "factor");
    item.appendChild(el("span", "factor-label", f.label + " = " + Number(f.value).toFixed(2)));
    const track = el("div", "factor-track");
    const bar = el("div", "factor-bar toward-" + f.direction);
    bar.style.width = (Math.abs(f.impact) / maxImpact) * 50 + "%";
    track.appendChild(bar);
    item.appendChild(track);
    list.appendChild(item);
  });
}

/** Put everything together and reveal the result section. */
function render(r) {
  renderVerdict(r);
  renderAnatomy(r.url_parts);
  renderFlags(r.heuristic_flags);
  renderFactors(r.model_factors, r.mode);
  let foot = "Analysed in " + r.latency_ms + " ms.";
  if (r.mode === "hybrid" && DATA_MODE_TEXT[r.data_mode]) {
    foot += " The model looked at " + DATA_MODE_TEXT[r.data_mode] + "; the rules read the whole link.";
  }
  document.getElementById("foot").textContent = foot;
  resultBox.hidden = false;
}

// ---- 6. Wire up the controls ----
form.addEventListener("submit", (event) => {
  event.preventDefault();                 // stop the browser reloading the page
  analyze(input.value);
});

// The example buttons fill the box and run the check straight away
document.querySelectorAll(".example").forEach((btn) => {
  btn.addEventListener("click", () => {
    input.value = btn.dataset.url;
    analyze(btn.dataset.url);
  });
});

loadEngineStatus();
