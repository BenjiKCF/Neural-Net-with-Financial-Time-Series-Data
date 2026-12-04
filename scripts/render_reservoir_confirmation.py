"""Render the fixed later-year confirmation results from the recorded score file."""

import argparse
import json
from pathlib import Path


def render(summary):
    rows = summary["sites"]
    count = sum("official" in result for result in rows.values())
    text = ["# Later-year reservoir confirmation", "",
            ("Forecasts cover July 2019 through June 22, 2020. Each reservoir contributes "
            "1,066 origins, eight hours apart. Each forecast uses 360 observed hours."),
            ""]
    if summary["decision"]["status"] == "complete":
        decisions = summary["decision"]
        verdict = "met" if decisions["pass"] else "did not meet"
        text += [(f"The confirmation model **{verdict} the registered five-reservoir criterion**. "
                 "Each horizon requires lower RMSE on at least three sites and a geometric mean "
                 "RMSE ratio below one."), "",
                 "| Horizon | Sites with lower RMSE | Geometric RMSE ratio | 95% interval, 30 days | 95% interval, 7 days |",
                 "| --- | ---: | ---: | ---: | ---: |"]
        for h in ("8", "72"):
            point = decisions["horizons"][h]
            intervals = summary["synchronized_paired_intervals"]
            values = [intervals[b][h]["geometric_rmse_ratio_95pct_ci"] for b in ("90", "21")]
            text.append(f"| {h} h | {point['site_wins']}/5 | {point['geometric_rmse_ratio']:.4f} | "
                        f"{values[0][0]:.4f} to {values[0][1]:.4f} | {values[1][0]:.4f} to {values[1][1]:.4f} |")
        text += ["", "The intervals resample the same blocks of dates across all five reservoirs.", ""]
    else:
        text += [(f"**{count} of 5 official seed-1010 controls verified.** The joint decision awaits "
                 "the remaining paired results."), ""]
    text += ["| Reservoir | Horizon | First-stage RMSE | Confirmation RMSE | Official M²FMoE RMSE | RMSE reduction | 95% interval for reduction | Confirmation / official MAPE |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for site in ("Almaden", "Coyote", "Lexington", "Stevens_Creek", "Vasona"):
        if site not in rows:
            continue
        record = rows[site]
        for h in ("8", "72"):
            first = record["stage1"][h]
            candidate = record["confirmation"][h]
            line = (f"| {site.replace('_', ' ')} | {h} h | {first['rmse']:.3f} | "
                    f"{candidate['rmse']:.3f} | ")
            mape = f"{candidate['mape']:.5f}"
            if "official" in record:
                reference = record["official"][h]
                paired = record["confirmation_paired_intervals"]["90"][h]
                lo, hi = paired["percent_improvement_95pct_ci"]
                line += (f"{reference['rmse']:.3f} | {paired['percent_improvement']:+.2f}% | "
                         f"{lo:+.2f}% to {hi:+.2f}% | {mape} / {reference['mape']:.5f} |")
            else:
                line += f"Pending | — | — | {mape} / — |"
            text.append(line)
    text += ["", ("Positive reductions favor the frozen confirmation model. MAPE uses fractions and a "
             "denominator of observed storage plus one. Site intervals use 10,000 paired 30-day circular "
             "block resamples. The score file includes persistence, the seven-day sensitivity, and checkpoint "
             "and forecast hashes. [Full results](summary.json)"), ""]
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(json.loads(args.summary.read_text())))


if __name__ == "__main__":
    main()
