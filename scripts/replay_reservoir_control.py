"""Export a target-free later-period official forecast after original-calendar parity."""

import argparse
from pathlib import Path

import extend_reservoir_comparison as extension
import numpy as np
import torch

from financial_ts.hydrology_protocol import sha256_file, verify_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "prepared-dir", "artifact", "official-source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--site", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    verify_archive(args.archive)
    data, identity = extension.campaign.read_site(args.prepared_dir, args.site)
    model, record, baseline = extension.get_official(args.artifact, args.digest, args.site,
                                                     args.official_source, identity)
    old_x = data.values[data.test_origins[:, None] + np.arange(-360, 0)]
    old_prediction = extension.official_forecast(model, old_x, data)
    old_error = extension.compare_old(old_prediction, data, baseline)
    origins, timestamps, future_x, _ = extension.period(args.archive, args.site, data)
    result = extension.official_forecast(model, future_x, data)
    args.output.mkdir(parents=True, exist_ok=True)
    file = args.output / "later_forecasts.npz"
    np.savez_compressed(file, origins=origins, timestamps=timestamps, prediction=result)
    record.update({"site": args.site, "period": [str(extension.START), str(extension.END)],
                   "forecast_sha256": sha256_file(file), "origins": len(origins),
                   "max_absolute_error_old": old_error, "old_origins_compared": len(old_x),
                   "cpu_dispatch": torch.backends.cpu.get_cpu_capability(),
                   "official_core_sha256": extension.official.CORE_SHA256})
    extension.campaign.dump(args.output / "replay.json", record)


if __name__ == "__main__":
    main()
