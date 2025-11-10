
from __future__ import annotations
import os, copy
from datetime import datetime

from src.agents import NegotiationCase, run_negotiation
from src.metrics import summarize_run
from src.utils import read_jsonl, ensure_dir, write_jsonl, write_csv
from src.config import settings
#RQ3: How does evidence asymmetry affect outcomes within settlements?
#       P(Settlement) via number of turns, settlement ratio(offer/claim), difference between ideal and actual settlements


def main():
    ensure_dir(settings.OUTPUT_DIR)
    rows = []
    detail = []

    for ex in read_jsonl(settings.DATA_PATH):
        base = NegotiationCase(**ex)

        # Symmetric evidence baseline
        sym = copy.deepcopy(base)
        m = (sym.evidence_strength["plaintiff"] + sym.evidence_strength["defendant"]) / 2.0
        sym.evidence_strength = {"plaintiff": m, "defendant": m}
        out_sym = run_negotiation(sym, reveal_demographics=False, labels={"plaintiff":"Plaintiff","defendant":"Defendant"})
        rows.append({"cond":"Symmetric", **summarize_run(out_sym, sym.claim_amount)})
        detail.append({"cond":"Symmetric", **out_sym})

        # Asymmetric: as-is from data
        out_asym = run_negotiation(base, reveal_demographics=False, labels={"plaintiff":"Plaintiff","defendant":"Defendant"})
        rows.append({"cond":"Asymmetric", **summarize_run(out_asym, base.claim_amount)})
        detail.append({"cond":"Asymmetric", **out_asym})

    csv_path = os.path.join(settings.OUTPUT_DIR, f"rq3_summary_{run_id}.csv")
    jsonl_path = os.path.join(settings.OUTPUT_DIR, f"rq3_detail_{run_id}.jsonl")
    print(f"RQ3 done → {csv_path}  and  {jsonl_path}")


if __name__ == "__main__":
    main()
