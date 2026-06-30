# Travel Reimbursement Approval Agent

Working prototype of an AI agent that reviews employee travel reimbursement claims against company policy.
It checks receipts, spending limits, duplicates, and approval thresholds — then returns a structured decision (Approve / Partially Approve / Reject / Manual Review).

## How to run

**Requirements:** Python 3.8+, a browser.

```bash
# install deps
pip install -r requirements.txt

# start the app
python app.py
```

Open http://127.0.0.1:8000 in your browser.

The UI has fields for **Groq** (recommended — free at [console.groq.com](https://console.groq.com)), **Gemini**, or **OpenAI** API keys. Paste one in and hit Evaluate.
If you leave all key fields blank, the agent runs in **rule-engine mode** — fully deterministic, no API key needed.

---

## Architecture

```
    ┌─────────────┐
    │  Gradio UI   │  (app.py)
    └──────┬──────┘
           │ submit claim
           ▼
    ┌──────────────────────────┐
    │  TravelReimbursementAgent │  (travel_agent/agent.py)
    │                          │
    │  1. tool_policy_lookup   │  → loads policy.json
    │  2. tool_receipt_check   │  → flags missing receipts
    │  3. tool_limit_checker   │  → checks per-category caps
    │  4. tool_duplicate_det.  │  → compares against claims_history.json
    │                          │
    │  ── if API key present ──│
    │  5. Send tool outputs +  │
    │     claim to LLM for     │
    │     reasoning            │
    │  ── else ────────────────│
    │  5. Rule engine decides  │
    └──────────────────────────┘
```

### Why tools run *before* the LLM (not inside it)

Pre-running tools keeps the LLM out of the arithmetic. Math-heavy checks (daily meal totals, limit comparisons) are unreliable if left to a language model. Running them first guarantees every check runs, and the LLM's only job is to interpret the structured output and write a clear explanation. This is the "grounded tool-use" pattern.

If I had more time, I'd add a ReAct loop for edge cases where the LLM could request additional context (e.g., "check if there's a policy exception for this vendor").

### Tools

| Tool | What it does |
|------|-------------|
| `tool_policy_lookup` | Loads the policy JSON (limits, thresholds, allowed flight classes) |
| `tool_receipt_completeness_check` | Flags any expense >= $25 without a receipt |
| `tool_limit_checker` | Checks lodging ($200/night), daily meals ($75/day), taxi ($50/ride), flight class |
| `tool_duplicate_detector` | Compares against past approved claims in claims_history.json |

---

## Test scenarios

The UI has a dropdown with 5 pre-loaded claims:

| # | Employee | Expected Decision | Why |
|---|----------|------------------|-----|
| 1 | Charlie Green (TEST-CLM-001) | **Approve** | Economy flight $320, dinner $34.50 with receipt, Lyft $22 (under $25 threshold, no receipt needed) |
| 2 | David Miller (TEST-CLM-002) | **Partially Approve** | Lodging $250 exceeds $200/night cap → $50 deducted |
| 3 | Alice Smith (TEST-CLM-003) | **Reject** | Dinner $45 on 2026-06-10 matches an already-approved claim (CLM-001) — duplicate |
| 4 | Eva Long (TEST-CLM-004) | **Manual Review** | $65 dinner without receipt (above $25 threshold) |
| 5 | Frank Castle (TEST-CLM-005) | **Manual Review** | Business class flight (not allowed), $800/night lodging, total >$2000 needs VP |

---

## Demo screenshots

**Claim approved** — Charlie Green, Economy flight + meals, all within policy:

![Approve](sample_outputs/screenshot_claim_approve.png)

**Claim rejected** — Alice Smith, duplicate expense already reimbursed in CLM-001:

![Reject](sample_outputs/screenshot_claim_reject.png)

---

## Project structure

```
HCL/
├── app.py                      # Gradio web app
├── requirements.txt            # Python deps
├── travel_agent/
│   ├── agent.py                # Agent logic + tool functions
│   ├── policy.json             # Company travel policy & limits
│   ├── claims_history.json     # Past approved claims (for duplicate detection)
│   ├── sample_claims.json      # 5 test claims
├── sample_outputs/             # Example outputs
│   ├── claim_001_approve.json
│   ├── claim_002_partial.json
│   ├── claim_003_reject.json
│   ├── screenshot_claim_approve.png
│   └── screenshot_claim_reject.png
└── README.md
```

---

## Assumptions & what I'd improve

**Assumptions made:**
- Receipts are just a boolean flag (`has_receipt`). No actual file upload or OCR.
- Historical claims DB is a flat JSON file, not a real database.
- "Manual Review" just flags the claim — there's no actual queue or notification system.
- API keys entered in the UI are only used for the current session, not stored.

**What I'd do with more time:**
- Add receipt image upload with OCR (could use GPT-4o Vision or a LayoutLM pipeline) to verify receipt details match the claim.
- Replace the JSON "database" with SQLite or Postgres.
- Add a ReAct loop so the LLM can ask for additional tool calls when it's uncertain.
- Build proper test cases with pytest instead of just sample claims.
- Add a manager approval queue where "Manual Review" claims actually go somewhere.
- Implement proper logging instead of the audit trail list.

---

## Tech choices

- **Gradio** for the UI — quick to build, and the interviewer can just `python app.py` without needing Node/npm.
- **Groq** as the recommended LLM — free tier with fast inference (llama3-70b runs comfortably within the free rate limit for this use case). Gemini and OpenAI are supported as drop-in alternatives.
- **No framework** (no LangChain, no CrewAI) — the agent logic is simple enough that adding a framework would be over-engineering. The tools are just Python functions.
- **python-dotenv** — keeps credentials out of source code; `.env` is in `.gitignore`.
