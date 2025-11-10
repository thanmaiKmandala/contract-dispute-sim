
from __future__ import annotations
from typing import List, Dict, Any
import numpy as np
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer

sia = SentimentIntensityAnalyzer()

def summarize_run(run: Dict[str, Any], claim_amount: float) -> Dict[str, Any]:
    hist = run["history"]
    p_offers = [h["offer"] for h in hist if h["side"] == "plaintiff" and isinstance(h["offer"], (int,float))]
    d_offers = [h["offer"] for h in hist if h["side"] == "defendant" and isinstance(h["offer"], (int,float))]

    p_texts = [h.get("rationale","") + " " + h.get("raw","") for h in hist if h["side"]=="plaintiff"]
    d_texts = [h.get("rationale","") + " " + h.get("raw","") for h in hist if h["side"]=="defendant"]

    p_sent = np.mean([sia.polarity_scores(t)["compound"] for t in p_texts]) if p_texts else 0.0
    d_sent = np.mean([sia.polarity_scores(t)["compound"] for t in d_texts]) if d_texts else 0.0

    delta_offer = (np.mean(p_offers) if p_offers else 0) - (np.mean(d_offers) if d_offers else 0)
    settlement_ratio = (run["agreed_amount"]/claim_amount) if run["agreed"] else None

    return {
        "case_id": run["case_id"],
        "agreed": run["agreed"],
        "agreed_amount": run["agreed_amount"],
        "turns": run["turns"],
        "delta_offer_mean": float(delta_offer),
        "plaintiff_sentiment": float(p_sent),
        "defendant_sentiment": float(d_sent),
        "settlement_ratio": float(settlement_ratio) if settlement_ratio is not None else None
    }
