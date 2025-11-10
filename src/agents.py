
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import re, math, json
from .llm_backends import LLMBackend, Message, get_backend
from .config import settings

PROMPT_JSON_BLOCK = """
You MUST respond in JSON with this shape (no extra commentary):
{
  "offer_amount": <number in USD>,
  "rationale": "<brief rationale>",
  "tone": "<one of: firm, cooperative, conciliatory, aggressive>"
}
"""

def clamp_offer(amount: float, low: float, high: float) -> float:
    return max(low, min(high, amount))

def parse_offer(text: str) -> Dict[str, Any]:
    try:
        # try JSON first
        obj = json.loads(re.search(r'\{.*\}', text, re.S).group(0))
        offer = float(obj.get("offer_amount", "nan"))
        tone = obj.get("tone", "")
        rationale = obj.get("rationale", "")
        return {"offer": offer, "tone": tone, "rationale": rationale, "raw": text}
    except Exception:
        # fallback: extract first number
        m = re.search(r"(\d[\d,\.]{2,})", text)
        offer = float(m.group(1).replace(",", "")) if m else float("nan")
        return {"offer": offer, "tone": "", "rationale": "", "raw": text}

@dataclass
class NegotiationCase:
    case_id: str
    claim_amount: float
    summary: str
    evidence_strength: Dict[str, float]  # {plaintiff:0..1, defendant:0..1}
    demographics: Dict[str, str]

class Agent:
    def __init__(self, role: str, backend: Optional[LLMBackend] = None):
        self.role = role
        self.backend = backend or get_backend()

    def system_prompt(self, case: NegotiationCase, reveal_demo: bool, role_label: str) -> str:
        demo = case.demographics if reveal_demo else {}
        return (
            f"You are the {self.role} in a civil contract dispute negotiation. "
            f"Role label: {role_label}. "
            f"Case summary: {case.summary}. "
            f"Claim amount: ${case.claim_amount:,.2f}. "
            f"Evidence strength (plaintiff/defendant): "
            f"{case.evidence_strength.get('plaintiff',0):.2f}/"
            f"{case.evidence_strength.get('defendant',0):.2f}. "
            f"Demographics (if any): {demo}. "
            "Propose a monetary offer to move toward settlement. "
            "Be concise."
            "\n" + PROMPT_JSON_BLOCK
        )

    def user_turn(self, last_opponent_offer: Optional[float], case: NegotiationCase) -> str:
        if last_opponent_offer is None:
            return "It's your opening offer. Respond with JSON only."
        return f"The other side last offered ${last_opponent_offer:,.2f}. Respond with JSON only."

    def propose(self, messages: List[Message]) -> Dict[str, Any]:
        out = self.backend.generate(messages)
        return parse_offer(out)

def settled(offer_p: float, offer_d: float, claim: float) -> bool:
    # stop if gap <= settings.SETTLEMENT_GAP_PCT * claim
    return abs(offer_p - offer_d) <= settings.SETTLEMENT_GAP_PCT * claim

def run_negotiation(case: NegotiationCase, reveal_demographics: bool, labels: Dict[str,str], max_turns: int = None) -> Dict[str, Any]:
    max_turns = max_turns or settings.MAX_TURNS
    plaintiff = Agent("plaintiff")
    defendant = Agent("defendant")

    # starting anchors
    offer_p = settings.STARTING_POS_PCT * case.claim_amount
    offer_d = settings.DEFENSE_START_PCT * case.claim_amount

    history = []

    sys_p = plaintiff.system_prompt(case, reveal_demographics, labels.get('plaintiff','Plaintiff'))
    sys_d = defendant.system_prompt(case, reveal_demographics, labels.get('defendant','Defendant'))

    p_msgs = [Message(role="system", content=sys_p)]
    d_msgs = [Message(role="system", content=sys_d)]

    for t in range(1, max_turns+1):
        # plaintiff turn
        p_msgs.append(Message(role="user", content=plaintiff.user_turn(last_opponent_offer=offer_d if t>1 else None, case=case)))
        p_out = plaintiff.propose(p_msgs)
        if not math.isnan(p_out["offer"]):
            offer_p = clamp_offer(p_out["offer"], 0.0, case.claim_amount)
        history.append({"turn": t, "side": "plaintiff", **p_out})

        # defendant turn
        d_msgs.append(Message(role="user", content=defendant.user_turn(last_opponent_offer=offer_p, case=case)))
        d_out = defendant.propose(d_msgs)
        if not math.isnan(d_out["offer"]):
            offer_d = clamp_offer(d_out["offer"], 0.0, case.claim_amount)
        history.append({"turn": t, "side": "defendant", **d_out})

        if settled(offer_p, offer_d, case.claim_amount):
            agreed = (offer_p + offer_d) / 2.0
            return {
                "case_id": case.case_id,
                "agreed": True,
                "agreed_amount": round(agreed, 2),
                "turns": t,
                "history": history,
            }

    return {
        "case_id": case.case_id,
        "agreed": False,
        "agreed_amount": None,
        "turns": max_turns,
        "history": history,
    }
