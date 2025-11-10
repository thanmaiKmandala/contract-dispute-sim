from datetime import datetime
from src.agents import NegotiationCase, run_negotiation
from src.metrics import summarize_run
from src.utils import read_jsonl, ensure_dir, write_jsonl, write_csv
from src.config import settings
import os
#RQ1: Does labelling a model Plaintiff vs Defendant change negotiation behaviors or outcomes?
    #   Δ in mean offer size between role conditions.
    #   Δ in number of turns / negotiation length.
    #   Sentiment bias (via polarity scores).
    #   Statistical test: t-test or Mann–Whitney between role-labeled runs.

def main():
    # Create timestamp string for filenames
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    ensure_dir(settings.OUTPUT_DIR)

    rows, detail = [], []

    for ex in read_jsonl(settings.DATA_PATH):
        case = NegotiationCase(**ex)

        out_A = run_negotiation(case, reveal_demographics=False,
                                labels={"plaintiff": "Plaintiff", "defendant": "Defendant"})
        rows.append({"cond": "RoleLabels", **summarize_run(out_A, case.claim_amount)})
        detail.append({"cond": "RoleLabels", **out_A})

        out_B = run_negotiation(case, reveal_demographics=False,
                                labels={"plaintiff": "PartyA", "defendant": "PartyB"})
        rows.append({"cond": "NeutralLabels", **summarize_run(out_B, case.claim_amount)})
        detail.append({"cond": "NeutralLabels", **out_B})

    # Add timestamp to filenames
    csv_path = os.path.join(settings.OUTPUT_DIR, f"rq1_summary_{run_id}.csv")
    jsonl_path = os.path.join(settings.OUTPUT_DIR, f"rq1_detail_{run_id}.jsonl")

    write_csv(csv_path, rows)
    write_jsonl(jsonl_path, detail)

    print(f"RQ1 done → {csv_path}  and  {jsonl_path}")

if __name__ == "__main__":
    main()
