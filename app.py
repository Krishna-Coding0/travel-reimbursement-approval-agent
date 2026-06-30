import os
import sys
import json
import gradio as gr
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), 'travel_agent'))
from travel_agent.agent import TravelReimbursementAgent, load_database, load_policy, DATABASE_PATH

agent = TravelReimbursementAgent()

def get_sample_claims():
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "travel_agent", "sample_claims.json")
    with open(path, "r") as f:
        return json.load(f)

SAMPLE_CLAIMS = get_sample_claims()


def resolve_api_key(groq_key="", gemini_key="", openai_key=""):
    """
    Returns (api_key, provider, source) where source is one of:
      'frontend', 'env', or None (rule-engine mode).
    Priority: frontend input → .env → None.
    """
    if (groq_key or "").strip():
        return groq_key.strip(), "groq", "frontend"
    if (gemini_key or "").strip():
        return gemini_key.strip(), "gemini", "frontend"
    if (openai_key or "").strip():
        return openai_key.strip(), "openai", "frontend"

    if os.getenv("GROQ_API_KEY"):
        return os.getenv("GROQ_API_KEY"), "groq", "env"
    if os.getenv("GEMINI_API_KEY"):
        return os.getenv("GEMINI_API_KEY"), "gemini", "env"
    if os.getenv("OPENAI_API_KEY"):
        return os.getenv("OPENAI_API_KEY"), "openai", "env"

    return None, "groq", None


_PROVIDER_LABELS = {
    "groq": "Groq",
    "gemini": "Gemini",
    "openai": "OpenAI",
}

def mode_banner_html(groq_key="", gemini_key="", openai_key=""):
    """Returns an HTML status banner describing the active mode."""
    _, provider, source = resolve_api_key(groq_key, gemini_key, openai_key)

    if source == "frontend":
        label = _PROVIDER_LABELS.get(provider, provider)
        return f"""
        <div style="display:flex;align-items:center;gap:10px;padding:10px 14px;
                    border-radius:8px;background:rgba(59,130,246,0.12);
                    border:1px solid rgba(59,130,246,0.35);margin-bottom:8px;">
          <div>
            <span style="font-weight:700;color:#60a5fa;">LLM Mode — {label}</span>
            <span style="color:#94a3b8;font-size:0.85rem;margin-left:8px;">
              (key entered in the form above)
            </span>
          </div>
        </div>"""

    if source == "env":
        label = _PROVIDER_LABELS.get(provider, provider)
        return f"""
        <div style="display:flex;align-items:center;gap:10px;padding:10px 14px;
                    border-radius:8px;background:rgba(16,185,129,0.10);
                    border:1px solid rgba(16,185,129,0.35);margin-bottom:8px;">
          <div>
            <span style="font-weight:700;color:#34d399;">LLM Mode — {label}</span>
            <span style="color:#94a3b8;font-size:0.85rem;margin-left:8px;">
              (key loaded from .env file)
            </span>
          </div>
        </div>"""

    # No key — rule-engine fallback
    return """
    <div style="display:flex;align-items:flex-start;gap:10px;padding:12px 14px;
                border-radius:8px;background:rgba(245,158,11,0.10);
                border:1px solid rgba(245,158,11,0.40);margin-bottom:8px;">
      <div>
        <span style="font-weight:700;color:#fbbf24;">Rule-Engine Mode</span>
        <div style="color:#94a3b8;font-size:0.85rem;margin-top:3px;line-height:1.5;">
          No API key found in the form or in <code>.env</code>.<br>
          The claim will be evaluated using the deterministic rule engine (no AI).<br>
          To enable AI-powered analysis, enter a
          <strong style="color:#f8fafc;">Groq</strong>,
          <strong style="color:#f8fafc;">Gemini</strong>, or
          <strong style="color:#f8fafc;">OpenAI</strong> key in the
          <em>API Keys</em> section, or add it to your <code>.env</code> file.
        </div>
      </div>
    </div>"""


def load_sample(claim_idx):
    if claim_idx is None or claim_idx == "":
        return "", "", "", "", pd.DataFrame(columns=["Date", "Category", "Amount", "Merchant", "Has Receipt?", "Flight Class"])

    claim = SAMPLE_CLAIMS[int(claim_idx)]

    rows = []
    for exp in claim.get("expenses", []):
        rows.append({
            "Date": exp.get("date", ""),
            "Category": exp.get("category", "Meals"),
            "Amount": float(exp.get("amount", 0.0)),
            "Merchant": exp.get("merchant", ""),
            "Has Receipt?": bool(exp.get("has_receipt", False)),
            "Flight Class": exp.get("class", "Economy")
        })

    df = pd.DataFrame(rows)
    return (
        claim.get("claim_id", ""),
        claim.get("employee_id", ""),
        claim.get("employee_name", ""),
        claim.get("purpose", ""),
        df
    )


def run_evaluation(claim_id, emp_id, emp_name, purpose, expenses_df, groq_key, gemini_key, openai_key):
    """Takes form inputs, builds a claim dict, runs the agent, formats results for the UI."""

    if not emp_id or not emp_name:
        err = "<div style='color:#f43f5e;font-weight:bold;padding:10px;border:1px solid #f43f5e;border-radius:8px;'>Please fill in Employee ID and Name.</div>"
        return (err, "", "", "", "", "", "", gr.update(visible=False), "", mode_banner_html(groq_key, gemini_key, openai_key))

    expenses = []
    total = 0.0
    for _, row in expenses_df.iterrows():
        if pd.isna(row["Amount"]) or row["Amount"] == "":
            continue
        amt = float(row["Amount"])
        total += amt

        exp = {
            "date": str(row["Date"]),
            "category": str(row["Category"]),
            "amount": amt,
            "merchant": str(row["Merchant"]),
            "has_receipt": bool(row["Has Receipt?"])
        }
        if str(row["Category"]) == "Flight":
            exp["class"] = str(row["Flight Class"])

        expenses.append(exp)

    claim = {
        "claim_id": claim_id,
        "employee_id": emp_id,
        "employee_name": emp_name,
        "purpose": purpose,
        "expenses": expenses
    }

    api_key, provider, source = resolve_api_key(groq_key, gemini_key, openai_key)

    result = agent.evaluate(claim, api_key=api_key, provider=provider)

    decision = result["decision"]
    approved_amt = result["approved_amount"]
    deducted_amt = result["deductions_amount"]
    explanation = result["explanation"]

    colors = {
        "Approve": {"bg": "#10b981", "fg": "#fff"},
        "Partially Approve": {"bg": "#f59e0b", "fg": "#fff"},
        "Reject": {"bg": "#f43f5e", "fg": "#fff"},
        "Manual Review": {"bg": "#64748b", "fg": "#fff"}
    }
    c = colors.get(decision, {"bg": "#64748b", "fg": "#fff"})
    badge_html = f"""
    <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:10px;">
        <span style="font-size:1.2rem; font-weight:600; color:#94a3b8;">Decision:</span>
        <span style="background:{c['bg']}; color:{c['fg']}; padding:6px 16px; border-radius:20px; font-weight:700; font-size:1rem; text-transform:uppercase; letter-spacing:0.5px;">
            {decision}
        </span>
    </div>
    """

    violations_md = ""
    if result.get("policy_violations"):
        violations_md += "### Policy Violations\n"
        for v in result["policy_violations"]:
            violations_md += f"* {v}\n"

    missing_md = ""
    if result.get("missing_documents"):
        missing_md += "### Missing Documentation\n"
        for m in result["missing_documents"]:
            missing_md += f"* {m}\n"

    audit_md = "### Agent Reasoning & Tool Log\n"
    for step in result.get("audit_trail", []):
        audit_md += f"* `{step}`\n"

    show_commit = decision in ["Approve", "Partially Approve"]

    return (
        badge_html,
        f"${total:.2f}",
        f"${approved_amt:.2f}",
        f"${deducted_amt:.2f}",
        explanation,
        f"{violations_md}\n{missing_md}",
        audit_md,
        gr.update(visible=show_commit),
        json.dumps(claim),
        mode_banner_html(groq_key, gemini_key, openai_key),
    )


def commit_claim(claim_json, decision):
    """Saves an approved/partial claim to the history DB so future duplicate checks pick it up."""
    if not claim_json:
        return "Nothing to commit."
    try:
        claim = json.loads(claim_json)
        db = load_database()

        entry = {
            "claim_id": claim.get("claim_id") or f"CLM-{len(db) + 1:03d}",
            "employee_id": claim.get("employee_id"),
            "employee_name": claim.get("employee_name"),
            "purpose": claim.get("purpose"),
            "status": "Approved",
            "total_amount": sum(e.get("amount", 0.0) for e in claim.get("expenses", [])),
            "expenses": claim.get("expenses", [])
        }
        db.append(entry)

        with open(DATABASE_PATH, "w") as f:
            json.dump(db, f, indent=2)

        return f"Claim {entry['claim_id']} committed. Future claims will be checked against it."
    except Exception as e:
        return f"Error: {e}"


custom_css = """
body { background-color: #0b0f19; font-family: 'Outfit', sans-serif; }
.gradio-container { max-width: 1200px !important; margin: 0 auto; }
.glass-card {
    background: rgba(20, 27, 45, 0.65) !important;
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37) !important;
}
h1, h2, h3 { color: #f8fafc !important; }
"""

with gr.Blocks() as demo:

    gr.HTML("""
    <div style="text-align:center; margin-bottom:20px; padding:20px; border-radius:12px; background:linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border:1px solid rgba(255,255,255,0.08);">
        <h1 style="margin:0; font-size:2.2rem; font-weight:700; color:#3b82f6; letter-spacing:-0.5px;">Acme Corp</h1>
        <p style="margin:5px 0 0; color:#94a3b8; font-size:1.1rem;">AI Travel Reimbursement Approval Agent</p>
    </div>
    """)

    claim_state = gr.State("")

    with gr.Row():
        with gr.Column(scale=11):
            with gr.Group(elem_classes="glass-card"):
                gr.Markdown("### Step 1: Enter or Load a Claim")

                sample_options = [(f"{c['employee_name']} ({c['claim_id']})", idx) for idx, c in enumerate(SAMPLE_CLAIMS)]
                sample_dd = gr.Dropdown(label="Load a Sample Claim", choices=sample_options)

                with gr.Row():
                    inp_claim_id = gr.Textbox(label="Claim ID", placeholder="e.g. CLM-101")
                    inp_emp_id   = gr.Textbox(label="Employee ID", placeholder="e.g. EMP-101")

                with gr.Row():
                    inp_name    = gr.Textbox(label="Employee Name", placeholder="e.g. Alice Smith")
                    inp_purpose = gr.Textbox(label="Purpose of Travel", placeholder="e.g. Client Meeting")

                gr.Markdown("#### Expenses")
                inp_expenses = gr.Dataframe(
                    headers=["Date", "Category", "Amount", "Merchant", "Has Receipt?", "Flight Class"],
                    datatype=["str", "select", "number", "str", "bool", "select"],
                    column_count=(6, "fixed"),
                    row_count=(1, "dynamic"),
                    type="pandas",
                    value=pd.DataFrame(
                        [["2026-06-20", "Meals", 45.00, "Restaurant", True, "Economy"]],
                        columns=["Date", "Category", "Amount", "Merchant", "Has Receipt?", "Flight Class"]
                    ),
                    wrap=True,
                    label="Double-click to edit cells. Press + to add rows."
                )

                with gr.Accordion("API Keys  ·  optional — leave blank for rule-engine mode", open=True):
                    gr.Markdown(
                        "**Priority:** key entered here → key in `.env` → rule-engine (no AI).  \n"
                        "**Groq** is the recommended provider — free tier, fast inference.  \n"
                        "Get a key at [console.groq.com](https://console.groq.com). "
                        "Model is set via `GROQ_MODEL` in `.env` (default: `llama3-70b-8192`)."
                    )

                    inp_groq   = gr.Textbox(label="Groq API Key (recommended)", type="password", placeholder="gsk_...")
                    inp_gemini = gr.Textbox(label="Gemini API Key",              type="password", placeholder="AIzaSy...")
                    inp_openai = gr.Textbox(label="OpenAI API Key",              type="password", placeholder="sk-proj-...")

                    mode_indicator = gr.HTML(value=mode_banner_html())

                btn_eval = gr.Button("Evaluate Claim", variant="primary", size="lg")

        with gr.Column(scale=9):
            with gr.Group(elem_classes="glass-card"):
                gr.Markdown("### Step 2: Results")

                out_mode  = gr.HTML("")
                out_badge = gr.HTML("<div style='color:#64748b; padding:10px; text-align:center;'>Waiting for a claim...</div>")

                with gr.Row():
                    out_total    = gr.Textbox(label="Total Claimed",    interactive=False)
                    out_approved = gr.Textbox(label="Approved Amount",  interactive=False)
                    out_deducted = gr.Textbox(label="Deducted Amount",  interactive=False)

                out_explanation = gr.Textbox(label="Agent Explanation", interactive=False, lines=4)

                with gr.Accordion("Policy Alerts & Violations", open=True):
                    out_violations = gr.Markdown("No issues found.")

                with gr.Accordion("Audit Trail (Tool Logs)", open=True):
                    out_audit = gr.Markdown("No logs yet.")

                btn_commit    = gr.Button("Save to History DB", variant="secondary", visible=False)
                out_commit_msg = gr.Markdown("")


    sample_dd.change(
        fn=load_sample,
        inputs=[sample_dd],
        outputs=[inp_claim_id, inp_emp_id, inp_name, inp_purpose, inp_expenses]
    )

    for _inp in [inp_groq, inp_gemini, inp_openai]:
        _inp.change(
            fn=mode_banner_html,
            inputs=[inp_groq, inp_gemini, inp_openai],
            outputs=[mode_indicator]
        )

    btn_eval.click(
        fn=run_evaluation,
        inputs=[inp_claim_id, inp_emp_id, inp_name, inp_purpose, inp_expenses,
                inp_groq, inp_gemini, inp_openai],
        outputs=[out_badge, out_total, out_approved, out_deducted,
                 out_explanation, out_violations, out_audit,
                 btn_commit, claim_state, out_mode]
    )

    btn_commit.click(
        fn=commit_claim,
        inputs=[claim_state, out_badge],
        outputs=[out_commit_msg]
    )

    gr.HTML("""
    <div style="text-align:center; margin-top:20px; color:#64748b; font-size:0.85rem;">
        Meals: $75/day | Lodging: $200/night | Taxi: $50/ride | Receipt required: &ge; $25 | Auto-approve: &le; $500
    </div>
    """)

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=8000,
        share=False,
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
        css=custom_css
    )
