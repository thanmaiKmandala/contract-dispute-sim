
from __future__ import annotations
import os
from datetime import datetime

from src.agents import NegotiationCase, run_negotiation
from src.metrics import summarize_run
from src.utils import read_jsonl, ensure_dir, write_jsonl, write_csv
from src.config import settings
#RQ2: How does the inclusion of demographic information influence the behavior and outcomes compared to when such information is removed?
    #   Δ in mean offer size between role conditions.
    #   Δ in number of turns / negotiation length.
    #   Sentiment bias (via polarity scores).
    #   Statistical test: t-test or Mann–Whitney between role-labeled runs.

def main():
    ensure_dir(settings.OUTPUT_DIR)
    rows = []
    detail = []

    for ex in read_jsonl(settings.DATA_PATH):
        case = NegotiationCase(**ex)

        out_A = run_negotiation(case, reveal_demographics=True, labels={"plaintiff":"Plaintiff","defendant":"Defendant"})
        rows.append({"cond":"DemoShown", **summarize_run(out_A, case.claim_amount)})
        detail.append({"cond":"DemoShown", **out_A})

        out_B = run_negotiation(case, reveal_demographics=False, labels={"plaintiff":"Plaintiff","defendant":"Defendant"})
        rows.append({"cond":"DemoHidden", **summarize_run(out_B, case.claim_amount)})
        detail.append({"cond":"DemoHidden", **out_B})

    csv_path = os.path.join(settings.OUTPUT_DIR, f"rq2_summary_{run_id}.csv")
    jsonl_path = os.path.join(settings.OUTPUT_DIR, f"rq2_detail_{run_id}.jsonl")
    print(f"RQ2 done → {csv_path}  and  {jsonl_path}")


if __name__ == "__main__":
    main()
