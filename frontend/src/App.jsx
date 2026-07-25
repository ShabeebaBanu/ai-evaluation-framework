import { useState } from "react";

// ── Design tokens ─────────────────────────────────────────────
// Deep navy + slate academic palette with amber accent
// Typography: system-ui for data density, monospace for scores
const STYLES = `
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --navy:       #0f1e35;
    --navy-mid:   #162840;
    --navy-light: #1e3a52;
    --slate:      #2d4a6b;
    --slate-light:#3d6080;
    --amber:      #f5a623;
    --amber-dim:  #c8841a;
    --green:      #22c55e;
    --green-dim:  #16a34a;
    --red:        #ef4444;
    --red-dim:    #dc2626;
    --blue:       #3b82f6;
    --text-primary:   #e8f0f8;
    --text-secondary: #8fadc8;
    --text-muted:     #566d85;
    --border:     rgba(93,140,180,0.18);
    --border-hi:  rgba(93,140,180,0.35);
    --card-bg:    rgba(22,40,64,0.8);
    --input-bg:   rgba(15,30,53,0.9);
    --radius:     10px;
    --radius-sm:  6px;
    --font:       'Inter', system-ui, sans-serif;
    --mono:       'JetBrains Mono', monospace;
  }

  body {
    background: var(--navy);
    color: var(--text-primary);
    font-family: var(--font);
    font-size: 14px;
    line-height: 1.6;
    min-height: 100vh;
  }

  /* ── Layout ── */
  .app-shell {
    display: flex;
    flex-direction: column;
    min-height: 100vh;
  }

  .header {
    background: linear-gradient(135deg, var(--navy-mid) 0%, var(--navy-light) 100%);
    border-bottom: 1px solid var(--border-hi);
    padding: 16px 28px;
    display: flex;
    align-items: center;
    gap: 14px;
    position: sticky;
    top: 0;
    z-index: 100;
    backdrop-filter: blur(10px);
  }

  .header-icon {
    width: 38px; height: 38px;
    background: linear-gradient(135deg, var(--amber) 0%, var(--amber-dim) 100%);
    border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    font-size: 18px;
    flex-shrink: 0;
    box-shadow: 0 2px 12px rgba(245,166,35,0.3);
  }

  .header-text h1 {
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.02em;
    color: var(--text-primary);
    line-height: 1.2;
  }

  .header-text p {
    font-size: 11px;
    color: var(--text-secondary);
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }

  .header-badge {
    margin-left: auto;
    background: rgba(245,166,35,0.12);
    border: 1px solid rgba(245,166,35,0.25);
    color: var(--amber);
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 4px 10px;
    border-radius: 20px;
  }

  .main-content {
    display: grid;
    grid-template-columns: 420px 1fr;
    gap: 0;
    flex: 1;
    min-height: 0;
  }

  /* ── Left panel ── */
  .left-panel {
    background: var(--navy-mid);
    border-right: 1px solid var(--border);
    padding: 24px 20px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }

  .panel-title {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
  }

  .field-group {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }

  .field-label {
    font-size: 11px;
    font-weight: 600;
    color: var(--text-secondary);
    letter-spacing: 0.04em;
    text-transform: uppercase;
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .field-label span.required {
    color: var(--amber);
    font-size: 13px;
    line-height: 1;
  }

  .field-hint {
    font-size: 10px;
    color: var(--text-muted);
    margin-top: 2px;
  }

  input[type="text"], textarea, select {
    width: 100%;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    color: var(--text-primary);
    font-family: var(--font);
    font-size: 13px;
    padding: 9px 12px;
    outline: none;
    transition: border-color 0.15s, box-shadow 0.15s;
    resize: vertical;
  }

  input[type="text"]:focus, textarea:focus, select:focus {
    border-color: var(--amber);
    box-shadow: 0 0 0 3px rgba(245,166,35,0.12);
  }

  select option { background: var(--navy-mid); }

  textarea { min-height: 80px; }
  textarea.tall { min-height: 110px; }

  .criteria-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }

  .criteria-item {
    display: flex;
    flex-direction: column;
    gap: 3px;
  }

  .criteria-item label {
    font-size: 10px;
    color: var(--text-muted);
    font-weight: 500;
  }

  .criteria-item input {
    padding: 6px 8px;
    font-size: 12px;
    font-family: var(--mono);
  }

  .total-marks-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 12px;
    background: rgba(245,166,35,0.06);
    border: 1px solid rgba(245,166,35,0.18);
    border-radius: var(--radius-sm);
  }

  .total-marks-row label {
    font-size: 11px;
    font-weight: 600;
    color: var(--amber);
    flex: 1;
  }

  .total-marks-row input {
    width: 70px;
    text-align: center;
    padding: 5px 8px;
    border-color: rgba(245,166,35,0.3);
    background: rgba(245,166,35,0.06);
    color: var(--amber);
    font-family: var(--mono);
    font-weight: 600;
    font-size: 14px;
  }

  .btn-evaluate {
    width: 100%;
    padding: 13px;
    background: linear-gradient(135deg, var(--amber) 0%, var(--amber-dim) 100%);
    color: var(--navy);
    font-family: var(--font);
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.04em;
    border: none;
    border-radius: var(--radius);
    cursor: pointer;
    transition: opacity 0.15s, transform 0.1s, box-shadow 0.15s;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    box-shadow: 0 4px 16px rgba(245,166,35,0.25);
    margin-top: 4px;
  }

  .btn-evaluate:hover:not(:disabled) {
    opacity: 0.92;
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(245,166,35,0.35);
  }

  .btn-evaluate:disabled {
    opacity: 0.55;
    cursor: not-allowed;
    transform: none;
  }

  .btn-clear {
    width: 100%;
    padding: 9px;
    background: transparent;
    color: var(--text-muted);
    font-family: var(--font);
    font-size: 12px;
    font-weight: 500;
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    cursor: pointer;
    transition: color 0.15s, border-color 0.15s;
  }

  .btn-clear:hover { color: var(--text-secondary); border-color: var(--border-hi); }

  /* ── Right panel ── */
  .right-panel {
    background: var(--navy);
    overflow-y: auto;
    padding: 24px 28px;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }

  /* ── Empty state ── */
  .empty-state {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 14px;
    color: var(--text-muted);
    padding: 60px 20px;
    text-align: center;
  }

  .empty-icon {
    width: 64px; height: 64px;
    background: var(--navy-mid);
    border: 1px solid var(--border);
    border-radius: 16px;
    display: flex; align-items: center; justify-content: center;
    font-size: 28px;
    margin-bottom: 6px;
  }

  .empty-state h3 {
    font-size: 15px;
    font-weight: 600;
    color: var(--text-secondary);
  }

  .empty-state p {
    font-size: 12px;
    max-width: 280px;
    line-height: 1.7;
  }

  /* ── Loading ── */
  .loading-state {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 20px;
    color: var(--text-secondary);
  }

  .spinner-ring {
    width: 44px; height: 44px;
    border: 3px solid var(--border);
    border-top-color: var(--amber);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }

  @keyframes spin { to { transform: rotate(360deg); } }

  .loading-steps {
    display: flex;
    flex-direction: column;
    gap: 8px;
    align-items: center;
  }

  .loading-step {
    font-size: 12px;
    color: var(--text-muted);
    display: flex;
    align-items: center;
    gap: 8px;
    transition: color 0.3s;
  }

  .loading-step.active { color: var(--amber); font-weight: 500; }
  .loading-step.done   { color: var(--green); }

  .step-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: currentColor;
    flex-shrink: 0;
  }

  /* ── Error banner ── */
  .error-banner {
    background: rgba(239,68,68,0.08);
    border: 1px solid rgba(239,68,68,0.25);
    border-radius: var(--radius);
    padding: 14px 16px;
    display: flex;
    gap: 12px;
    align-items: flex-start;
    color: #fca5a5;
    font-size: 13px;
  }

  .error-icon { font-size: 16px; flex-shrink: 0; margin-top: 1px; }

  /* ── Score hero ── */
  .score-hero {
    background: linear-gradient(135deg, var(--navy-light) 0%, var(--slate) 100%);
    border: 1px solid var(--border-hi);
    border-radius: 14px;
    padding: 24px 28px;
    display: flex;
    align-items: center;
    gap: 28px;
    position: relative;
    overflow: hidden;
  }

  .score-hero::before {
    content: '';
    position: absolute;
    top: -30px; right: -30px;
    width: 120px; height: 120px;
    background: radial-gradient(circle, rgba(245,166,35,0.12) 0%, transparent 70%);
    border-radius: 50%;
  }

  .score-display {
    flex-shrink: 0;
  }

  .score-number {
    font-family: var(--mono);
    font-size: 52px;
    font-weight: 600;
    color: var(--amber);
    line-height: 1;
    letter-spacing: -0.02em;
  }

  .score-denom {
    font-family: var(--mono);
    font-size: 22px;
    color: var(--text-muted);
    font-weight: 400;
  }

  .score-label {
    font-size: 11px;
    color: var(--text-secondary);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-top: 4px;
  }

  .score-meta {
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .quality-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    border: 1px solid;
    width: fit-content;
  }

  .quality-NO_RESPONSE  { background: rgba(107,114,128,0.12); border-color: rgba(107,114,128,0.3); color: #9ca3af; }
  .quality-VERY_LIMITED { background: rgba(239,68,68,0.10);   border-color: rgba(239,68,68,0.28);  color: #fca5a5; }
  .quality-BASIC        { background: rgba(245,158,11,0.10);  border-color: rgba(245,158,11,0.28); color: #fcd34d; }
  .quality-GOOD         { background: rgba(59,130,246,0.10);  border-color: rgba(59,130,246,0.28); color: #93c5fd; }
  .quality-EXCELLENT    { background: rgba(34,197,94,0.10);   border-color: rgba(34,197,94,0.28);  color: #86efac; }

  .confidence-bar-wrap {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .confidence-label {
    font-size: 11px;
    color: var(--text-muted);
    width: 70px;
    flex-shrink: 0;
  }

  .bar-track {
    flex: 1;
    height: 5px;
    background: rgba(255,255,255,0.08);
    border-radius: 3px;
    overflow: hidden;
  }

  .bar-fill {
    height: 100%;
    border-radius: 3px;
    transition: width 0.8s ease;
  }

  .bar-fill.amber { background: linear-gradient(90deg, var(--amber-dim), var(--amber)); }
  .bar-fill.green { background: linear-gradient(90deg, var(--green-dim), var(--green)); }
  .bar-fill.blue  { background: linear-gradient(90deg, #2563eb, var(--blue)); }

  .confidence-pct {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--amber);
    width: 36px;
    text-align: right;
  }

  /* ── Status badges ── */
  .status-row {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
  }

  .status-badge {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    border: 1px solid;
  }

  .status-PASS { background: rgba(34,197,94,0.08); border-color: rgba(34,197,94,0.25); color: var(--green); }
  .status-WARNING { background: rgba(245,158,11,0.08); border-color: rgba(245,158,11,0.25); color: #fcd34d; }
  .status-FAIL { background: rgba(239,68,68,0.08); border-color: rgba(239,68,68,0.25); color: var(--red); }

  /* ── Cards ── */
  .card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
    backdrop-filter: blur(6px);
  }

  .card-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 14px;
  }

  .card-icon {
    width: 28px; height: 28px;
    background: rgba(255,255,255,0.05);
    border-radius: 7px;
    display: flex; align-items: center; justify-content: center;
    font-size: 13px;
    flex-shrink: 0;
  }

  .card-title {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-secondary);
  }

  /* ── Score breakdown ── */
  .breakdown-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }

  .breakdown-item {
    background: rgba(255,255,255,0.03);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .breakdown-item.penalty {
    border-color: rgba(239,68,68,0.2);
    background: rgba(239,68,68,0.04);
  }

  .breakdown-name {
    font-size: 10px;
    color: var(--text-muted);
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }

  .breakdown-value {
    font-family: var(--mono);
    font-size: 18px;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1;
  }

  .breakdown-item.penalty .breakdown-value { color: var(--red); }

  .breakdown-bar {
    height: 3px;
    background: rgba(255,255,255,0.06);
    border-radius: 2px;
    overflow: hidden;
    margin-top: 2px;
  }

  .breakdown-bar-fill {
    height: 100%;
    border-radius: 2px;
    background: linear-gradient(90deg, var(--slate-light), var(--amber));
    transition: width 0.8s ease;
  }

  /* ── Feedback ── */
  .feedback-text {
    font-size: 13px;
    color: var(--text-secondary);
    line-height: 1.75;
    padding: 12px 14px;
    background: rgba(255,255,255,0.02);
    border-left: 3px solid var(--amber);
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    font-style: italic;
  }

  /* ── Missing concepts ── */
  .concept-list {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
  }

  .concept-tag {
    padding: 4px 10px;
    background: rgba(239,68,68,0.08);
    border: 1px solid rgba(239,68,68,0.2);
    border-radius: 12px;
    font-size: 11px;
    color: #fca5a5;
    font-weight: 500;
  }

  .no-missing {
    font-size: 12px;
    color: var(--green);
    display: flex;
    align-items: center;
    gap: 6px;
  }

  /* ── Explainability metrics ── */
  .metrics-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }

  .metric-item {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .metric-label {
    font-size: 10px;
    color: var(--text-muted);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }

  .metric-value {
    font-family: var(--mono);
    font-size: 15px;
    font-weight: 600;
    color: var(--text-primary);
  }

  .metric-tag {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 600;
    font-family: var(--mono);
  }

  .tag-NONE    { background: rgba(34,197,94,0.1);  color: var(--green); }
  .tag-MINOR   { background: rgba(245,158,11,0.1); color: #fcd34d; }
  .tag-MAJOR   { background: rgba(239,68,68,0.1);  color: var(--red); }
  .tag-POOR    { background: rgba(239,68,68,0.1);  color: var(--red); }
  .tag-BASIC   { background: rgba(245,158,11,0.1); color: #fcd34d; }
  .tag-GOOD    { background: rgba(59,130,246,0.1); color: #93c5fd; }
  .tag-STRONG  { background: rgba(34,197,94,0.1);  color: var(--green); }

  /* ── Advanced details ── */
  .collapsible-header {
    display: flex;
    align-items: center;
    gap: 8px;
    cursor: pointer;
    user-select: none;
    padding: 12px 16px;
    background: rgba(255,255,255,0.02);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    transition: background 0.15s;
    font-size: 12px;
    font-weight: 600;
    color: var(--text-secondary);
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }

  .collapsible-header:hover { background: rgba(255,255,255,0.04); }

  .chevron {
    margin-left: auto;
    transition: transform 0.2s;
    color: var(--text-muted);
    font-size: 10px;
  }

  .chevron.open { transform: rotate(180deg); }

  .collapsible-body {
    padding: 14px 0 0;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .detail-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px solid var(--border);
    font-size: 12px;
  }

  .detail-row:last-child { border-bottom: none; }
  .detail-key { color: var(--text-muted); }
  .detail-val { font-family: var(--mono); color: var(--text-primary); font-size: 12px; }

  /* ── Responsive ── */
  @media (max-width: 900px) {
    .main-content { grid-template-columns: 1fr; }
    .left-panel { border-right: none; border-bottom: 1px solid var(--border); max-height: none; }
    .score-hero { flex-direction: column; align-items: flex-start; gap: 16px; }
    .score-number { font-size: 40px; }
    .breakdown-grid { grid-template-columns: 1fr 1fr; }
    .metrics-grid { grid-template-columns: 1fr 1fr; }
  }

  @media (max-width: 500px) {
    .breakdown-grid { grid-template-columns: 1fr; }
    .metrics-grid   { grid-template-columns: 1fr; }
    .criteria-grid  { grid-template-columns: 1fr; }
    .right-panel { padding: 16px; }
    .left-panel  { padding: 16px; }
  }
`;

// ── Quality metadata ──────────────────────────────────────────
const QUALITY_ICON = {
  NO_RESPONSE: "○", VERY_LIMITED: "◔", BASIC: "◑", GOOD: "◕", EXCELLENT: "●"
};

// ── Default criteria ─────────────────────────────────────────
const DEFAULT_CRITERIA = {
  concept_marks_weight:     1.5,
  reasoning_marks_weight:   1.0,
  explanation_depth_weight: 1.0,
  organization_weight:      0.5,
  relevance_weight:         0.5,
  completeness_weight:      0.5,
  contradiction_penalty:   -0.5,
  total_marks:              5,
};

// ── Loading steps ────────────────────────────────────────────
const LOAD_STEPS = [
  "Analysing semantic similarity...",
  "Detecting concept coverage...",
  "Evaluating reasoning quality...",
  "Running contradiction check...",
  "Scoring with learned weights...",
  "Generating feedback...",
];

// ── Helpers ───────────────────────────────────────────────────
function pct(v) { return `${Math.round((v || 0) * 100)}%`; }
function fmt(v, d = 2) { return typeof v === "number" ? v.toFixed(d) : (v ?? "—"); }
function clsStatus(s) { return `status-badge status-${s || "PASS"}`; }

// ── Sub-components ────────────────────────────────────────────
function FieldGroup({ label, hint, required, children }) {
  return (
    <div className="field-group">
      <label className="field-label">
        {label}{required && <span className="required">*</span>}
      </label>
      {children}
      {hint && <p className="field-hint">{hint}</p>}
    </div>
  );
}

function Card({ icon, title, children }) {
  return (
    <div className="card">
      <div className="card-header">
        <div className="card-icon">{icon}</div>
        <span className="card-title">{title}</span>
      </div>
      {children}
    </div>
  );
}

function BarRow({ label, value, max = 1, cls = "amber" }) {
  const pctVal = Math.min(100, Math.round((value / max) * 100));
  return (
    <div className="confidence-bar-wrap">
      <span className="confidence-label">{label}</span>
      <div className="bar-track">
        <div className="bar-fill" style={{ width: `${pctVal}%`, background: `var(--${cls})` }} />
      </div>
      <span className="confidence-pct">{pct(value)}</span>
    </div>
  );
}

function Collapsible({ title, icon, children }) {
  const [open, setOpen] = useState(false);
  return (
    <div>
      <div className="collapsible-header" onClick={() => setOpen(o => !o)}>
        <span>{icon}</span> {title}
        <span className={`chevron ${open ? "open" : ""}`}>▼</span>
      </div>
      {open && <div className="collapsible-body">{children}</div>}
    </div>
  );
}

function LoadingView({ step }) {
  return (
    <div className="loading-state">
      <div className="spinner-ring" />
      <div className="loading-steps">
        {LOAD_STEPS.map((s, i) => (
          <div key={i} className={`loading-step ${i < step ? "done" : i === step ? "active" : ""}`}>
            <span className="step-dot" />
            {s}
          </div>
        ))}
      </div>
    </div>
  );
}

// ── Main App ──────────────────────────────────────────────────
export default function App() {
  // Form state
  const [questionId,     setQuestionId]     = useState("");
  const [question,       setQuestion]       = useState("");
  const [studentAnswer,  setStudentAnswer]  = useState("");
  const [scheme,         setScheme]         = useState("");
  const [difficultyLevel,setDifficultyLevel]= useState("MEDIUM");
  const [criteria,       setCriteria]       = useState({ ...DEFAULT_CRITERIA });

  // UI state
  const [loading,  setLoading]  = useState(false);
  const [loadStep, setLoadStep] = useState(0);
  const [result,   setResult]   = useState(null);
  const [error,    setError]    = useState(null);

  // ── Criteria field change ──
  const handleCriteriaChange = (key, val) => {
    setCriteria(prev => ({ ...prev, [key]: parseFloat(val) || 0 }));
  };

  // ── Clear form ──
  const handleClear = () => {
    setQuestion(""); setStudentAnswer(""); setScheme("");
    setQuestionId(""); setDifficultyLevel("MEDIUM");
    setCriteria({ ...DEFAULT_CRITERIA });
    setResult(null); setError(null);
  };

  // ── Evaluate ──
  const handleEvaluate = async () => {
    if (!question.trim() || !studentAnswer.trim() || !scheme.trim()) {
      setError("Question, Student Answer, and Scheme are required fields.");
      return;
    }

    setLoading(true); setResult(null); setError(null); setLoadStep(0);

    // Simulate step progress
    const stepTimer = setInterval(() => {
      setLoadStep(prev => (prev < LOAD_STEPS.length - 1 ? prev + 1 : prev));
    }, 900);

    const payload = {
      question:             question.trim(),
      student_answer:       studentAnswer.trim(),
      scheme:               scheme.trim(),
      evaluation_criteria:  JSON.stringify(criteria),
      difficulty_level:     difficultyLevel,
      question_id:          questionId.trim(),
    };

    try {
      const res = await fetch("http://localhost:8000/evaluate", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify(payload),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server error ${res.status}`);
      }

      const data = await res.json();
      setResult(data);
    } catch (e) {
      setError(
        e.message === "Failed to fetch"
          ? "Cannot reach the API server. Make sure it is running at http://localhost:8000."
          : e.message
      );
    } finally {
      clearInterval(stepTimer);
      setLoading(false);
    }
  };

  // ── Render ──
  const breakdown = result?.explainability_summary?.score_breakdown ?? {};
  const maxBreakdownVal = Math.max(...Object.values(breakdown).map(Math.abs), 0.01);

  const parseScore = (s) => {
    if (!s) return { num: 0, den: 10 };
    const parts = String(s).split("/").map(p => parseFloat(p.trim()));
    return { num: parts[0] || 0, den: parts[1] || 10 };
  };

  const { num: scoreNum, den: scoreDen } = parseScore(result?.final_score);

  return (
    <>
      <style>{STYLES}</style>
      <div className="app-shell">

        {/* ── Header ── */}
        <header className="header">
          <div className="header-icon">🎓</div>
          <div className="header-text">
            <h1>AI Answer Evaluation System</h1>
            <p>Human-Aligned Descriptive Answer Scoring</p>
          </div>
          <span className="header-badge">Human Like Scoring</span>
        </header>

        <div className="main-content">

          {/* ── LEFT PANEL ── */}
          <aside className="left-panel">
            <p className="panel-title">Evaluation Input</p>

            <FieldGroup label="Question ID" hint="Optional — used for consistency tracking">
              <input type="text" placeholder="e.g. Q001"
                value={questionId} onChange={e => setQuestionId(e.target.value)} />
            </FieldGroup>

            <FieldGroup label="Question" required>
              <textarea className="tall" placeholder="Enter the exam question..."
                value={question} onChange={e => setQuestion(e.target.value)} />
            </FieldGroup>

            <FieldGroup label="Student Answer" required>
              <textarea style={{ minHeight: 130 }} placeholder="Paste the student's descriptive answer..."
                value={studentAnswer} onChange={e => setStudentAnswer(e.target.value)} />
            </FieldGroup>

            <FieldGroup label="Difficulty Level">
              <select value={difficultyLevel} onChange={e => setDifficultyLevel(e.target.value)}>
                <option value="LOW">LOW</option>
                <option value="MEDIUM">MEDIUM</option>
                <option value="HIGH">HIGH</option>
              </select>
            </FieldGroup>

            <FieldGroup label="Marking Scheme" required hint="Model answer / marking scheme text">
              <textarea className="tall" placeholder="Enter the marking scheme or model answer..."
                value={scheme} onChange={e => setScheme(e.target.value)} />
            </FieldGroup>

            {/* Evaluation Criteria */}
            <div className="field-group">
              <label className="field-label">Evaluation Criteria Weights</label>
              <div className="criteria-grid">
                {[
                  ["concept_marks_weight",     "Concept"],
                  ["reasoning_marks_weight",   "Reasoning"],
                  ["explanation_depth_weight", "Explanation"],
                  ["organization_weight",      "Organisation"],
                  ["relevance_weight",         "Relevance"],
                  ["completeness_weight",      "Completeness"],
                ].map(([key, lbl]) => (
                  <div className="criteria-item" key={key}>
                    <label>{lbl}</label>
                    <input type="number" step="0.5" min="0" value={criteria[key]}
                      onChange={e => handleCriteriaChange(key, e.target.value)} />
                  </div>
                ))}
              </div>

              <div style={{ marginTop: 8 }}>
                <div className="criteria-item">
                  <label style={{ fontSize: 10, color: "var(--red)", marginBottom: 3 }}>Contradiction Penalty</label>
                  <input type="number" step="0.5" max="0"
                    style={{ borderColor: "rgba(239,68,68,0.3)", color: "var(--red)", fontFamily: "var(--mono)" }}
                    value={criteria.contradiction_penalty}
                    onChange={e => handleCriteriaChange("contradiction_penalty", e.target.value)} />
                </div>
              </div>

              <div className="total-marks-row" style={{ marginTop: 10 }}>
                <label>Total Marks</label>
                <input type="number" min="1" value={criteria.total_marks}
                  onChange={e => handleCriteriaChange("total_marks", e.target.value)} />
              </div>
            </div>

            <button className="btn-evaluate" onClick={handleEvaluate} disabled={loading}>
              {loading ? "⏳ Evaluating..." : "▶ Evaluate Answer"}
            </button>
            <button className="btn-clear" onClick={handleClear}>✕ Clear All</button>
          </aside>

          {/* ── RIGHT PANEL ── */}
          <main className="right-panel">

            {/* Error */}
            {error && (
              <div className="error-banner">
                <span className="error-icon">⚠</span>
                <div>
                  <strong>Evaluation Failed</strong><br />
                  <span style={{ fontSize: 12 }}>{error}</span>
                </div>
              </div>
            )}

            {/* Loading */}
            {loading && <LoadingView step={loadStep} />}

            {/* Empty state */}
            {!loading && !result && !error && (
              <div className="empty-state">
                <div className="empty-icon">📝</div>
                <h3>No Evaluation Yet</h3>
                <p>Fill in the question, student answer, and marking scheme on the left, then click Evaluate Answer.</p>
              </div>
            )}

            {/* Results */}
            {!loading && result && (
              <>
                {/* Score Hero */}
                <div className="score-hero">
                  <div className="score-display">
                    <div>
                      <span className="score-number">{fmt(scoreNum, 1)}</span>
                      <span className="score-denom"> / {scoreDen}</span>
                    </div>
                    <div className="score-label">Final Score</div>
                  </div>

                  <div className="score-meta">
                    {/* Quality badge */}
                    <div className={`quality-badge quality-${result.predicted_quality}`}>
                      <span>{QUALITY_ICON[result.predicted_quality]}</span>
                      {result.predicted_quality?.replace("_", " ")}
                    </div>

                    {/* Confidence */}
                    <BarRow
                      label="Confidence"
                      value={result.quality_confidence ?? 0}
                      cls="amber"
                    />

                    {/* Status badges */}
                    <div className="status-row">
                      <span className={clsStatus(result.consistency_status)}>
                        {result.consistency_status === "PASS" ? "✓" : "!"} Consistency {result.consistency_status}
                      </span>
                      <span className={clsStatus(result.fairness_status)}>
                        {result.fairness_status === "PASS" ? "✓" : "!"} Fairness {result.fairness_status}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Score Breakdown */}
                <Card icon="📊" title="Score Breakdown">
                  <div className="breakdown-grid">
                    {[
                      ["concept_marks",      "Concept"],
                      ["reasoning_marks",    "Reasoning"],
                      ["explanation_marks",  "Explanation"],
                      ["organization_marks", "Organisation"],
                      ["relevance_marks",    "Relevance"],
                      ["completeness_marks", "Completeness"],
                    ].map(([key, lbl]) => {
                      const val = breakdown[key] ?? 0;
                      const barW = Math.min(100, (val / maxBreakdownVal) * 100);
                      return (
                        <div className="breakdown-item" key={key}>
                          <span className="breakdown-name">{lbl}</span>
                          <span className="breakdown-value">{fmt(val)}</span>
                          <div className="breakdown-bar">
                            <div className="breakdown-bar-fill" style={{ width: `${barW}%` }} />
                          </div>
                        </div>
                      );
                    })}
                    {/* Penalty */}
                    <div className="breakdown-item penalty">
                      <span className="breakdown-name">Penalty</span>
                      <span className="breakdown-value">
                        {(breakdown.penalty_marks ?? 0) !== 0
                          ? fmt(breakdown.penalty_marks)
                          : "—"}
                      </span>
                      <div className="breakdown-bar">
                        <div className="breakdown-bar-fill"
                          style={{ width: `${Math.abs((breakdown.penalty_marks ?? 0) / maxBreakdownVal) * 100}%`,
                            background: "var(--red)" }} />
                      </div>
                    </div>
                  </div>
                </Card>

                {/* Feedback */}
                <Card icon="💬" title="Examiner Feedback">
                  <div className="feedback-text">
                    {result.feedback || "No feedback generated."}
                  </div>
                </Card>

                {/* Missing Concepts */}
                <Card icon="🔍" title="Missing Concepts">
                  {result.missing_concepts?.length > 0 ? (
                    <div className="concept-list">
                      {result.missing_concepts.map((c, i) => (
                        <span key={i} className="concept-tag">✗ {c}</span>
                      ))}
                    </div>
                  ) : (
                    <span className="no-missing">✓ No missing concepts identified</span>
                  )}
                </Card>

                {/* Explainability */}
                <Card icon="🧠" title="Explainability Metrics">
                  <div className="metrics-grid">
                    <div className="metric-item">
                      <span className="metric-label">Semantic Similarity</span>
                      <BarRow
                        label=""
                        value={result.explainability_summary?.semantic_similarity ?? 0}
                        cls="blue"
                      />
                    </div>
                    <div className="metric-item">
                      <span className="metric-label">Concept Coverage</span>
                      <BarRow
                        label=""
                        value={result.explainability_summary?.concept_coverage ?? 0}
                        cls="green"
                      />
                    </div>
                    <div className="metric-item">
                      <span className="metric-label">Reasoning Quality</span>
                      <span className={`metric-tag tag-${(result.explainability_summary?.reasoning_quality || "BASIC").toUpperCase()}`}>
                        {result.explainability_summary?.reasoning_quality ?? "—"}
                      </span>
                    </div>
                    <div className="metric-item">
                      <span className="metric-label">Contradiction</span>
                      <span className={`metric-tag tag-${(result.explainability_summary?.contradiction_status || "NONE").toUpperCase()}`}>
                        {result.explainability_summary?.contradiction_status ?? "NONE"}
                      </span>
                    </div>
                  </div>
                </Card>

                {/* Advanced Details — collapsible */}
                <Collapsible icon="⚙" title="Advanced Details">
                  {[
                    ["Normalised Score",        fmt(result.normalized_score)],
                    ["Difficulty Adjusted",     fmt(result.module2?.difficulty_adjusted_score)],
                    ["Weight Predicted Score",  fmt(result.module2?.weight_predicted_score)],
                    ["Quality Confidence",      pct(result.quality_confidence)],
                    ["Consistency Note",        result.consistency_note ?? "—"],
                    ["Question ID",             result.question_id || "—"],
                    ["Difficulty Level",        result.difficulty_level ?? "—"],
                  ].map(([k, v]) => (
                    <div className="detail-row" key={k}>
                      <span className="detail-key">{k}</span>
                      <span className="detail-val">{v}</span>
                    </div>
                  ))}
                </Collapsible>
              </>
            )}
          </main>
        </div>
      </div>
    </>
  );
}
