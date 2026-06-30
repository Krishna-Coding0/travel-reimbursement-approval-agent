import os
import json
from typing import Dict, List, Any
from dotenv import load_dotenv

# Try importing LangChain tools
try:
    from langchain_core.tools import tool as _lc_tool
    from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
    _LANGCHAIN_AVAILABLE = True
except ImportError:
    _LANGCHAIN_AVAILABLE = False
    # No-op decorator fallback
    def _lc_tool(fn):  # type: ignore
        return fn

# Load environment variables
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POLICY_PATH = os.path.join(BASE_DIR, "policy.json")
DATABASE_PATH = os.path.join(BASE_DIR, "claims_history.json")

def load_policy() -> Dict[str, Any]:
    with open(POLICY_PATH, "r") as f:
        return json.load(f)

def load_database() -> List[Dict[str, Any]]:
    if os.path.exists(DATABASE_PATH):
        with open(DATABASE_PATH, "r") as f:
            return json.load(f)
    return []


@_lc_tool
def tool_policy_lookup() -> Dict[str, Any]:
    """Reads the full policy config from disk containing limits and rules."""
    return load_policy()

@_lc_tool
def tool_receipt_completeness_check(expenses: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Flags expenses >= the receipt threshold that don't have a receipt attached.
    Args:
        expenses: A list of expense dictionaries from the claim.
    """
    policy = load_policy()
    threshold = policy["rules"]["receipt_required_threshold"]

    missing = []
    ok = True

    for idx, exp in enumerate(expenses):
        amt = exp.get("amount", 0)
        cat = exp.get("category", "Unknown")
        dt = exp.get("date", "Unknown")
        has_receipt = exp.get("has_receipt", False)

        if amt >= threshold and not has_receipt:
            missing.append({
                "index": idx,
                "date": dt,
                "category": cat,
                "amount": amt,
                "message": f"Missing receipt for {cat} on {dt} (${amt:.2f} >= ${threshold:.2f} threshold)"
            })
            ok = False

    return {"passed": ok, "missing_receipts": missing}

@_lc_tool
def tool_limit_checker(expenses: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Validates each expense against category-specific limits.
    Also aggregates daily meal totals to catch the per-day cap.
    Args:
        expenses: A list of expense dictionaries from the claim.
    """
    policy = load_policy()
    rules = policy["rules"]
    violations = []
    deductions = {}

    # Track meals daily cap
    daily_meals: Dict[str, float] = {}
    meal_idx_map: Dict[str, List[int]] = {}

    for idx, exp in enumerate(expenses):
        cat = exp.get("category", "").lower()
        amt = exp.get("amount", 0.0)
        dt = exp.get("date", "Unknown")

        # lodging
        if cat == "lodging":
            cap = rules["max_lodging_per_night"]
            if amt > cap:
                excess = amt - cap
                violations.append({
                    "index": idx, "category": "Lodging", "date": dt,
                    "amount": amt, "limit": cap,
                    "message": f"Lodging ${amt:.2f} on {dt} exceeds ${cap:.2f}/night (excess ${excess:.2f})"
                })
                deductions[idx] = excess

        # Accumulate meals daily totals
        elif cat in ["meals", "meal", "food"]:
            daily_meals[dt] = daily_meals.get(dt, 0.0) + amt
            meal_idx_map.setdefault(dt, []).append(idx)

        # taxi / rideshare
        elif cat in ["taxi", "uber", "lyft", "ride"]:
            cap = rules["transportation"]["max_taxi_uber_per_ride"]
            if amt > cap:
                excess = amt - cap
                violations.append({
                    "index": idx, "category": "Transportation", "date": dt,
                    "amount": amt, "limit": cap,
                    "message": f"Ride ${amt:.2f} on {dt} exceeds ${cap:.2f}/ride limit (excess ${excess:.2f})"
                })
                deductions[idx] = excess

        # Check flight class
        elif cat == "flight":
            flight_class = exp.get("class", "Economy")
            allowed = rules["transportation"]["allowed_flight_classes"]
            if flight_class not in allowed:
                violations.append({
                    "index": idx, "category": "Transportation", "date": dt,
                    "amount": amt,
                    "message": f"Flight class '{flight_class}' not permitted. Allowed: {', '.join(allowed)}"
                })
                deductions[idx] = amt  # reject entire flight cost for disallowed class

    # now check daily meal totals
    meal_cap = rules["max_meals_per_day"]
    for dt, total in daily_meals.items():
        if total > meal_cap:
            excess = total - meal_cap
            violations.append({
                "category": "Meals", "date": dt,
                "amount": total, "limit": meal_cap,
                "message": f"Meals on {dt} total ${total:.2f}, exceeds daily cap of ${meal_cap:.2f} (excess ${excess:.2f})"
            })
            # Spread deduction across meals
            indices = meal_idx_map[dt]
            per_meal = excess / len(indices)
            for i in indices:
                deductions[i] = deductions.get(i, 0.0) + per_meal

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "deductions": deductions
    }

@_lc_tool
def tool_duplicate_detector(expenses: List[Dict[str, Any]], employee_id: str) -> Dict[str, Any]:
    """
    Compares incoming expenses against previously approved claims in the database.
    Args:
        expenses: A list of expense dictionaries from the claim.
        employee_id: The ID of the employee submitting the claim.
    """
    past_claims = load_database()
    dupes = []
    ok = True

    for idx, new_exp in enumerate(expenses):
        new_dt = new_exp.get("date")
        new_cat = new_exp.get("category", "").lower()
        new_amt = new_exp.get("amount", 0.0)

        for old_claim in past_claims:
            # Check approved claims for same employee
            if old_claim.get("employee_id") != employee_id:
                continue
            if old_claim.get("status") != "Approved":
                continue

            for old_exp in old_claim.get("expenses", []):
                if (new_dt == old_exp.get("date") and
                    new_cat == old_exp.get("category", "").lower() and
                    abs(new_amt - old_exp.get("amount", 0.0)) < 0.01):

                    dupes.append({
                        "index": idx,
                        "date": new_dt,
                        "category": new_exp.get("category"),
                        "amount": new_amt,
                        "matching_claim_id": old_claim.get("claim_id"),
                        "message": f"Possible duplicate: ${new_amt:.2f} for {new_exp.get('category')} on {new_dt} matches approved claim {old_claim.get('claim_id')}"
                    })
                    ok = False

    return {"passed": ok, "duplicates": dupes}


class TravelReimbursementAgent:
    """
    Orchestrates tool calls and decision logic.
    Supports LLM-powered mode (Gemini/OpenAI) or rule-based fallback.
    """

    def __init__(self):
        self.policy = load_policy()

    def evaluate_claim_rules_only(self, claim: Dict[str, Any]) -> Dict[str, Any]:
        """Deterministic rule engine — no LLM needed."""
        emp_id = claim.get("employee_id", "Unknown")
        expenses = claim.get("expenses", [])
        total_claimed = sum(e.get("amount", 0.0) for e in expenses)

        # Get underlying function if LangChain decorator is present
        _rcpt_fn  = getattr(tool_receipt_completeness_check, "func", tool_receipt_completeness_check)
        _limit_fn = getattr(tool_limit_checker,               "func", tool_limit_checker)
        _dup_fn   = getattr(tool_duplicate_detector,          "func", tool_duplicate_detector)

        rcpt_check = _rcpt_fn(expenses)
        limit_check = _limit_fn(expenses)
        dup_check = _dup_fn(expenses, emp_id)

        policy_violations = []
        missing_docs = []
        deductions_detail = []
        total_deducted = 0.0

        audit = ["rule engine: starting checks"]

        # duplicates
        audit.append(f"duplicate check: employee {emp_id}")
        if not dup_check["passed"]:
            for d in dup_check["duplicates"]:
                policy_violations.append(d["message"])
                audit.append(f"DUPLICATE: {d['message']}")

        # receipts
        audit.append("receipt check")
        if not rcpt_check["passed"]:
            for mr in rcpt_check["missing_receipts"]:
                missing_docs.append(mr["message"])
                audit.append(f"MISSING RECEIPT: {mr['message']}")

        # limits
        audit.append("limit check")
        if not limit_check["passed"]:
            for v in limit_check["violations"]:
                policy_violations.append(v["message"])
                audit.append(f"LIMIT VIOLATION: {v['message']}")

        # Calculate deductions
        for idx in range(len(expenses)):
            deduction = 0.0
            reasons = []

            is_dup = any(d["index"] == idx for d in dup_check["duplicates"])
            is_missing = any(m["index"] == idx for m in rcpt_check["missing_receipts"])

            if is_dup:
                deduction = expenses[idx].get("amount", 0.0)
                reasons.append("Duplicate claim")
            elif is_missing:
                # Deduct full amount for missing receipt
                deduction = expenses[idx].get("amount", 0.0)
                reasons.append("Missing required receipt")
            elif idx in limit_check["deductions"]:
                deduction = limit_check["deductions"][idx]
                reasons.append("Exceeded policy limit")

            if deduction > 0:
                total_deducted += deduction
                deductions_detail.append({
                    "date": expenses[idx].get("date"),
                    "category": expenses[idx].get("category"),
                    "claimed": expenses[idx].get("amount"),
                    "deducted": round(deduction, 2),
                    "reasons": reasons
                })

        approved_amount = max(0.0, total_claimed - total_deducted)

        # Determine final decision
        decision = "Approve"
        explanation = "All expenses within policy and receipts are in order."
        confidence = 1.0

        auto_limit = self.policy["rules"]["approval_thresholds"]["auto_approval_limit"]
        mgr_limit = self.policy["rules"]["approval_thresholds"]["manager_approval_limit"]

        # Prioritize violations: duplicate check first
        if len(dup_check["duplicates"]) > 0:
            decision = "Reject"
            explanation = "Claim rejected — contains expenses that were already reimbursed in a previous claim."
            confidence = 0.95
        elif len(missing_docs) > 0:
            decision = "Manual Review"
            explanation = "Routed to manual review because some expenses above $25 are missing receipts."
            confidence = 0.90
        elif total_claimed > mgr_limit:
            decision = "Manual Review"
            explanation = f"Total claim (${total_claimed:.2f}) exceeds ${mgr_limit:.2f} — needs VP sign-off."
            confidence = 0.98
        elif len(policy_violations) > 0:
            decision = "Partially Approve"
            explanation = f"Some expenses exceeded limits. ${total_deducted:.2f} deducted, ${approved_amount:.2f} approved."
            confidence = 0.92
        elif total_claimed > auto_limit:
            # FIXME: needs pending-manager-approval state
            decision = "Manual Review"
            explanation = f"Claim total ${total_claimed:.2f} exceeds auto-approval cap of ${auto_limit:.2f}. Needs manager sign-off."
            confidence = 0.95

        audit.append(f"decision: {decision} | approved: ${approved_amount:.2f}")

        return {
            "decision": decision,
            "approved_amount": round(approved_amount, 2),
            "deductions_amount": round(total_deducted, 2),
            "deductions_detail": deductions_detail,
            "missing_documents": [d["message"] for d in rcpt_check["missing_receipts"]],
            "policy_violations": policy_violations,
            "audit_trail": audit,
            "confidence_score": confidence,
            "explanation": explanation
        }

    def evaluate_claim_with_llm(self, claim: Dict[str, Any], api_key: str, provider: str = "gemini") -> Dict[str, Any]:
        """Uses LangChain tool calling to dynamically check claim rules via the LLM."""
        if not _LANGCHAIN_AVAILABLE:
            fallback = self.evaluate_claim_rules_only(claim)
            fallback["audit_trail"].insert(0, "LangChain not installed — using rule engine.")
            return fallback

        emp_id = claim.get("employee_id", "Unknown")
        expenses = claim.get("expenses", [])
        total_claimed = sum(e.get("amount", 0.0) for e in expenses)

        system_prompt = """You are the AI Travel Reimbursement Approval Agent for Acme Corp.
You analyze travel expense claims and make decisions based on company policy.
You have access to the following validation tools to check the claim's details:
1. `tool_policy_lookup` — Reads the policy config.
2. `tool_receipt_completeness_check` — Checks for missing receipts.
3. `tool_limit_checker` — Checks category limits and daily meal caps.
4. `tool_duplicate_detector` — Checks if expenses duplicate past approved claims.

You MUST call the validation tools to check the claim details before arriving at a decision. Do not perform calculations or assume limits without tools.

DECISION RULES:
1. "Approve" — everything valid, within limits, receipts present, no duplicates.
2. "Partially Approve" — some items exceed limits; deduct excess, approve rest.
3. "Reject" — duplicates found or completely invalid expenses.
4. "Manual Review" — missing receipts (>=$25), total exceeds $500 (manager) or $2000 (VP), or anything ambiguous.

Your final response MUST be a single, valid JSON object following this schema (do not wrap in markdown code blocks or add any other text):
{
  "decision": "Approve" | "Partially Approve" | "Reject" | "Manual Review",
  "approved_amount": float,
  "deductions_amount": float,
  "missing_documents": [string],
  "policy_violations": [string],
  "audit_trail": [string],
  "confidence_score": float,
  "explanation": "string"
}
"""

        claim_str = f"""Evaluate this claim:
CLAIM ID: {claim.get("claim_id", "Unknown")}
EMPLOYEE ID: {emp_id}
EMPLOYEE NAME: {claim.get("employee_name", "Unknown")}
PURPOSE: {claim.get("purpose", "Unknown")}
EXPENSES: {json.dumps(expenses, indent=2)}

Total Claimed: {total_claimed}
"""

        try:
            if provider == "groq":
                from langchain_groq import ChatGroq
                model_name = os.getenv("GROQ_MODEL", "llama3-70b-8192")
                model = ChatGroq(api_key=api_key, model=model_name, temperature=0.0)
            elif provider == "gemini":
                from langchain_google_genai import ChatGoogleGenerativeAI
                model = ChatGoogleGenerativeAI(api_key=api_key, model="gemini-1.5-flash", temperature=0.0)
            elif provider == "openai":
                from langchain_openai import ChatOpenAI
                model = ChatOpenAI(api_key=api_key, model="gpt-4o-mini", temperature=0.0)
            else:
                raise ValueError(f"Unknown provider: {provider}")

            tools = [
                tool_policy_lookup,
                tool_receipt_completeness_check,
                tool_limit_checker,
                tool_duplicate_detector
            ]
            model_with_tools = model.bind_tools(tools)

            history = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=claim_str)
            ]

            audit_trail = ["llm mode: initialized (tool calling loop)"]

            tools_map = {
                "tool_policy_lookup": tool_policy_lookup,
                "tool_receipt_completeness_check": tool_receipt_completeness_check,
                "tool_limit_checker": tool_limit_checker,
                "tool_duplicate_detector": tool_duplicate_detector
            }

            max_iterations = 10
            iterations = 0
            final_response = None

            while iterations < max_iterations:
                iterations += 1
                response = model_with_tools.invoke(history)

                # Check if tool calls requested
                if not response.tool_calls:
                    final_response = response
                    break

                # Add tool call to history
                history.append(response)

                for tool_call in response.tool_calls:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]
                    tool_call_id = tool_call["id"]

                    if tool_name in tools_map:
                        audit_trail.append(f"LLM called tool: {tool_name}")
                        # Execute tool
                        tool_output = tools_map[tool_name].invoke(tool_args)

                        tool_message = ToolMessage(
                            content=json.dumps(tool_output),
                            tool_call_id=tool_call_id,
                            name=tool_name
                        )
                        history.append(tool_message)
                    else:
                        audit_trail.append(f"LLM called unknown tool: {tool_name}")
                        tool_message = ToolMessage(
                            content=json.dumps({"error": f"Tool '{tool_name}' not found."}),
                            tool_call_id=tool_call_id,
                            name=tool_name
                        )
                        history.append(tool_message)
            else:
                raise ValueError("Exceeded maximum tool calling iterations without a final response.")

            from langchain_core.output_parsers import JsonOutputParser
            parser = JsonOutputParser()
            result = parser.parse(final_response.content)

            # Prepend tool execution log to audit trail
            result["audit_trail"] = audit_trail + result.get("audit_trail", [])
            return result

        except Exception as e:
            # Fallback on LLM failure
            fallback = self.evaluate_claim_rules_only(claim)
            fallback["audit_trail"].insert(0, f"LLM call failed ({e}), using rule engine fallback.")
            return fallback

    def evaluate(self, claim: Dict[str, Any], api_key: str = None, provider: str = "groq") -> Dict[str, Any]:
        """Main entry. Uses LLM if key available, otherwise rule engine."""
        key = api_key
        prov = provider

        # Resolve API key from environment
        if not key:
            if os.getenv("GROQ_API_KEY"):
                key = os.getenv("GROQ_API_KEY")
                prov = "groq"
            elif os.getenv("GEMINI_API_KEY"):
                key = os.getenv("GEMINI_API_KEY")
                prov = "gemini"
            elif os.getenv("OPENAI_API_KEY"):
                key = os.getenv("OPENAI_API_KEY")
                prov = "openai"

        if key:
            return self.evaluate_claim_with_llm(claim, key, prov)
        return self.evaluate_claim_rules_only(claim)
