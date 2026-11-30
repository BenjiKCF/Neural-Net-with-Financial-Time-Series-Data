"""Wait for an existing run's declared training artifacts without rerunning fits."""

import argparse
import json
import os
import time
from urllib.request import Request, urlopen

ARMS = (
    "mixer_muon", "mixer_adamw_matched", "transformer", "mixer_moe", "looped_mixer",
    "mixer_rank_01", "mixer_rank_03", "mixer_multihorizon", "combined",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=10800)
    args = parser.parse_args()
    if args.run_id < 1 or not 1 <= args.timeout_seconds <= 10800:
        parser.error("Use a positive run ID and a timeout up to three hours")
    # Keep the original project restriction when its repository name changes.
    if os.environ.get("GITHUB_REPOSITORY_ID") != "85841405":
        raise ValueError("This continuation targets the declared research repository only")
    repository = os.environ["GITHUB_REPOSITORY"]
    headers = {"Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
               "Accept": "application/vnd.github+json", "User-Agent": "part4-result-continuation"}
    base = f"https://api.github.com/repos/{repository}/actions/runs/{args.run_id}"

    def get(suffix):
        with urlopen(Request(base + suffix, headers=headers), timeout=60) as response:
            return json.load(response)

    run = get("")
    if (run["name"] != "Part 4 matched neural research"
            or run["head_branch"] != "codex/part4-neural-research-20261130"):
        raise ValueError("Requested run is not the declared Part 4 training workflow/branch")
    expected = {f"train ({name})" for name in ARMS}
    deadline = time.monotonic() + args.timeout_seconds
    while time.monotonic() < deadline:
        jobs = {job["name"]: job for job in get("/jobs?per_page=100")["jobs"]}
        if not expected <= jobs.keys():
            raise ValueError("Requested run is missing declared training jobs")
        failed = {name: jobs[name]["conclusion"] for name in expected
                  if jobs[name]["status"] == "completed" and jobs[name]["conclusion"] != "success"}
        if failed:
            raise RuntimeError(f"Training failed; original partial evidence retained: {failed}")
        done = sum(jobs[name]["status"] == "completed" for name in expected)
        print(f"Completed original training shards: {done}/{len(expected)}", flush=True)
        if done == len(expected):
            artifacts = get("/artifacts?per_page=100")["artifacts"]
            names = {row["name"] for row in artifacts if not row["expired"]}
            if {"part4-fit-" + name for name in ARMS} <= names:
                print("All declared original artifacts are available", flush=True)
                return
        time.sleep(45)
    raise TimeoutError("Original training has not finished; no fit was cancelled or repeated")


if __name__ == "__main__":
    main()
