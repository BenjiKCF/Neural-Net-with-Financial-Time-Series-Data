"""Publish independently verified balanced-family evidence and durable archives.

Every group is reverified before publication. One deterministic tar.xz archive
per group preserves its complete numerical evidence and optional environment
receipts. Archives are read back and hashed without extracting any member.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

import pandas as pd
from run_balanced_family_validation import (
    FAMILIES,
    REFERENCES,
    _versions,
    aggregate,
    assert_rankings,
    checked_path,
    rank,
    read,
    save,
    sha,
)

GROUPS = sorted(FAMILIES | REFERENCES)
SUMMARY_FILES = ("protocol.json", "result.json", "screening.csv", "confirmation.csv")
LABELS = {
    "multiscale_residual_mixer": "MIRA Mixer",
    "regime_linear_moe": "MIRA Regime MoE",
    "spectral_regime_moe": "Spectral Regime MoE",
    "progressive_patch_mixer": "Progressive Patch Mixer",
    "spectral_patch_moe": "Spectral Patch MoE",
    "reference_initial_mixer": "Protected H1 Mixer",
    "reference_stage2_moe": "Protected H2 MoE",
    "reference_spectral_patch_trial3": "Protected H3 Spectral Patch #3",
}


def safe_member(name):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or ".." in path.parts or "\\" in name
            or str(path) != name):
        raise ValueError(f"Unsafe archive member: {name}")


def file_receipt(path):
    return {"bytes": path.stat().st_size, "sha256": sha(path)}


def archive(entries, destination):
    """Write sorted regular files with normalized metadata, then verify bytes."""
    if not entries or len(entries) != len({name for name, _ in entries}):
        raise ValueError("Empty archive or duplicate member name")
    destination.parent.mkdir(parents=True, exist_ok=True)
    receipts = {}
    with tarfile.open(destination, "w:xz", format=tarfile.PAX_FORMAT, preset=6) as target:
        for name, path in sorted(entries):
            safe_member(name)
            if path.is_symlink() or not path.is_file():
                raise ValueError("Only regular evidence files may be archived")
            receipt = file_receipt(path)
            metadata = tarfile.TarInfo(name)
            metadata.size = receipt["bytes"]
            metadata.mode = 0o644
            metadata.mtime = 0
            metadata.uid = metadata.gid = 0
            metadata.uname = metadata.gname = ""
            with path.open("rb") as stream:
                target.addfile(metadata, stream)
            receipts[name] = receipt
    verify_archive(destination, receipts)
    return {**file_receipt(destination), "file_count": len(receipts),
            "uncompressed_bytes": sum(item["bytes"] for item in receipts.values()),
            "members": receipts}


def verify_archive(path, expected):
    """Check member paths, types, checksums and coverage without extraction."""
    observed = {}
    with tarfile.open(path, "r:xz") as source:
        for member in source:
            safe_member(member.name)
            if not member.isfile() or member.name in observed:
                raise ValueError("Archive contains a nonregular or duplicate member")
            stream = source.extractfile(member)
            if stream is None:
                raise ValueError("Cannot read archive member")
            digest, size = hashlib.sha256(), 0
            with stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                    size += len(block)
            observed[member.name] = {"bytes": size, "sha256": digest.hexdigest()}
    if observed != expected:
        raise ValueError("Archive member content or coverage differs from source evidence")


def group_entries(study, group, environment, protocol):
    folder = study / group
    manifest = read(folder / "manifest.json")
    names = set(manifest) | {"manifest.json"}
    if (folder / "audit.json").is_file():
        names.add("audit.json")
    entries = [(f"balanced/{group}/{name}", checked_path(folder, name))
               for name in sorted(names)]
    environment_receipts = {}
    if environment is not None:
        local = checked_path(environment, group)
        if not local.is_dir():
            raise ValueError(f"Missing environment receipts for {group}")
        required = {"installed.txt", "python.txt", "source-commit.txt"}
        if not required <= {p.name for p in local.iterdir() if p.is_file()}:
            raise ValueError(f"Incomplete environment receipts for {group}")
        if (local / "source-commit.txt").read_text().strip() != protocol["source_commit"]:
            raise ValueError("Environment receipt source commit differs from the study")
        for path in sorted(local.rglob("*")):
            if path.is_file():
                relative = path.relative_to(local).as_posix()
                checked_path(local, relative)
                name = f"environment/{group}/{relative}"
                entries.append((name, path))
                environment_receipts[relative] = file_receipt(path)
    return entries, environment_receipts


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def tables(root):
    """Render only values recomputed from the verified retained fit tables."""
    result = read(root / "result.json")
    screen = pd.read_csv(root / "screening.csv")
    confirm = pd.read_csv(root / "confirmation.csv")
    assert_rankings(result["confirmation"], rank(confirm.to_dict("records")))
    matched = confirm[confirm.group.isin(FAMILIES)]
    assert_rankings(result["matched_family_confirmation"], rank(matched.to_dict("records")))
    if len(screen) != 40 or len(confirm) != 80:
        raise ValueError("Published fit tables must contain exactly 40 and 80 rows")
    screen_rows = []
    for (group, recipe), frame in screen.groupby(["group", "recipe"], sort=True):
        if (len(frame) != 2 or set(frame.fold) != {"fold-0", "fold-1"}
                or set(frame.seed) != {42} or frame.parameter_count.nunique() != 1):
            raise ValueError("Screening table contains an incomplete recipe")
        fold = frame.set_index("fold").rank_ic
        screen_rows.append([LABELS[group], recipe, int(frame.parameter_count.iloc[0]),
                            f"{fold['fold-0']:.6f}", f"{fold['fold-1']:.6f}",
                            f"{frame.rank_ic.mean():.6f}", len(frame)])
    if len(screen_rows) != 20:
        raise ValueError("Expected all 20 common-grid screening recipes")
    confirmation_rows = []
    for row in result["confirmation"]:
        group, recipe = row["candidate"].split("/", 1)
        confirmation_rows.append([
            LABELS[group], recipe, row["parameter_count"],
            f"{row['mean_validation_rank_ic']:.6f}",
            f"{row['std_across_fold_seeds']:.6f}",
            f"{row['mean_validation_rmse']:.6f}", row["fits"],
        ])
    fold_rows = []
    for (group, recipe, fold), frame in confirm.groupby(["group", "recipe", "fold"], sort=True):
        if len(frame) != 5 or set(frame.seed) != {7, 42, 101, 913, 2026}:
            raise ValueError("Confirmation fold does not contain all five seeds")
        fold_rows.append([LABELS[group], recipe, fold, f"{frame.rank_ic.mean():.6f}",
                          f"{frame.rank_ic.std(ddof=0):.6f}", f"{frame.rmse.mean():.6f}", len(frame)])
    if len(confirmation_rows) != 8 or len(fold_rows) != 16:
        raise ValueError("Expected eight confirmed arms and sixteen confirmed fold summaries")
    return "\n\n".join([
        "# Balanced MIRA and 2026 paper-inspired validation results",
        "All 120 fits passed independent evidence verification. The study uses the frozen "
        "November 26, 2026 provider and the previously inspected H3 validation folds. "
        "No historical test, prospective validation or portfolio result is evaluated here.",
        f"**Selected within the equal new search budget:** `{result['matched_family_selected']}`. "
        f"**Highest validation score including protected historical recipes:** `{result['selected']}`.",
        "## Eight confirmed arms",
        "Each arm has two folds × five seeds × twelve epochs. A fit's checkpoint maximizes "
        "its validation Rank IC within the complete epoch budget. The standard deviation "
        "describes fold/seed dispersion and is not a confidence interval.",
        table(["Arm", "Recipe", "Parameters", "Validation Rank IC", "Fold/seed SD",
               "Validation RMSE", "Fits"], confirmation_rows),
        "The five common-grid families receive equal new search budgets. The three protected "
        "recipes have different historical search exposure and are reported as separate "
        "reference arms. Architecture parameter counts and compute are not exactly matched.",
        "## All twenty common-grid screening recipes",
        "Every recipe completes six epochs on both folds with seed 42. No trial is pruned; "
        "one recipe per family advances by its mean daily validation Rank IC.",
        table(["Family", "Recipe", "Parameters", "Fold 0 Rank IC", "Fold 1 Rank IC",
               "Mean Rank IC", "Fits"], screen_rows),
        "## Confirmation by fold",
        table(["Arm", "Recipe", "Fold", "Mean Rank IC", "Across-seed SD",
               "Mean RMSE", "Seeds"], fold_rows),
        "The validation folds are July 21–August 17 and August 20–September 16, 2026. "
        "They share prior development history and are not fresh independent market samples. "
        "The paper-inspired architectures are compact local adaptations, not reproductions "
        "of the source papers' published SOTA benchmarks.",
        "## Inspectable evidence",
        "[Protocol](protocol.json), [machine-readable result](result.json), "
        "[all screening fits](screening.csv), [all confirmation fits](confirmation.csv), "
        "[archive index](archive_index.json), and [publication audit](publication_audit.json). "
        "The index records each group's complete evidence archive, source manifest and "
        "individual member checksums. Checkpoints and retained forecasts were verified; "
        "prediction inference was not replayed.",
    ]) + "\n"


def published_files(root):
    return {p.relative_to(root).as_posix(): file_receipt(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p != root / "manifest.json"}


def verify_publication(root):
    root = Path(root).resolve()
    manifest = read(root / "manifest.json")
    for name in manifest:
        checked_path(root, name)
    if manifest != published_files(root):
        raise ValueError("Published file content or coverage differs from manifest")
    index = read(root / "archive_index.json")
    protocol = read(root / "protocol.json")
    result = read(root / "result.json")
    if index["protocol_sha256"] != protocol["identity_sha256"]:
        raise ValueError("Publication index belongs to another study")
    for key in ("source_commit", "source_sha256", "provider", "packages"):
        if index[key] != protocol[key]:
            raise ValueError(f"Publication index {key} differs from its protocol")
    for name, digest in read(root / "summary_manifest.json").items():
        if sha(checked_path(root, name)) != digest:
            raise ValueError("Copied aggregate summary differs from its original manifest")
    if set(index["groups"]) != set(GROUPS):
        raise ValueError("Publication does not preserve all eight groups")
    for group, entry in index["groups"].items():
        path = checked_path(root, entry["archive"])
        if file_receipt(path) != {key: entry[key] for key in ("bytes", "sha256")}:
            raise ValueError(f"Published archive checksum differs for {group}")
        verify_archive(path, entry["members"])
        manifest_member = f"balanced/{group}/manifest.json"
        if (entry["members"][manifest_member]["sha256"] != entry["group_manifest_sha256"]
                or entry["group_manifest_sha256"] != result["group_manifests"][group]):
            raise ValueError("Archived group manifest differs from the aggregate identity")
        for name, digest in protocol["source_sha256"].items():
            if entry["members"][f"balanced/{group}/source/{name}"]["sha256"] != digest:
                raise ValueError("Archived source differs from the registered source manifest")
        if (entry["file_count"] != len(entry["members"])
                or entry["uncompressed_bytes"] != sum(r["bytes"] for r in entry["members"].values())):
            raise ValueError("Archive index byte count or member count differs")
    if (root / "RESULTS.md").read_text() != tables(root):
        raise ValueError("Published tables do not reproduce from verified fit evidence")
    if (result["fit_counts"] != {"screening": 40, "confirmation": 80, "total": 120}
            or result["test_evaluated"] is not False):
        raise ValueError("Published study coverage or scope differs")
    return {"status": "passed", "archives_verified": 8,
            "archive_members_verified": sum(r["file_count"] for r in index["groups"].values()),
            "fit_counts": result["fit_counts"], "test_evaluated": False,
            "verification_scope": "Published hashes, complete archive bytes and generated tables; "
                                  "all group/checkpoint/forecast audits ran before packaging."}


def publish(study, output, *, environment=None, run_id=None):
    study, output = Path(study).resolve(), Path(output).resolve()
    environment = Path(environment).resolve() if environment is not None else None
    if output.exists():
        raise FileExistsError("Choose a new publication directory; existing evidence is not overwritten")
    if study == output or study in output.parents or output in study.parents:
        raise ValueError("Study and publication directories must be separate")
    result = aggregate(study)
    protocol = read(study / "summary/protocol.json")
    if _versions() != protocol["packages"]:
        raise ValueError("Publication core package versions differ from the training environment")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".balanced-publication-", dir=output.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        for name in SUMMARY_FILES:
            shutil.copyfile(study / "summary" / name, stage / name)
        shutil.copyfile(study / "summary/manifest.json", stage / "summary_manifest.json")
        index = {
            "schema_version": 1, "format": "tar.xz; sorted regular files; normalized metadata",
            "protocol_sha256": protocol["identity_sha256"], "source_commit": protocol["source_commit"],
            "source_sha256": protocol["source_sha256"], "provider": protocol["provider"],
            "packages": protocol["packages"], "fit_counts": result["fit_counts"],
            "run_id": run_id,
            "run_url": f"https://github.com/BenjiKCF/MIRA/actions/runs/{run_id}" if run_id else None,
            "groups": {},
        }
        for group in GROUPS:
            entries, env_receipts = group_entries(study, group, environment, protocol)
            relative = f"archives/{group}.tar.xz"
            receipt = archive(entries, stage / relative)
            index["groups"][group] = {
                "archive": relative, **receipt,
                "group_manifest_sha256": sha(study / group / "manifest.json"),
                "group_protocol_sha256": sha(study / group / "protocol.json"),
                "environment_receipts": env_receipts,
            }
        save(stage / "archive_index.json", index)
        audit = {
            "status": "passed", "protocol_sha256": protocol["identity_sha256"],
            "fit_counts": result["fit_counts"], "group_audits": result["audits"],
            "all_group_manifests_verified": True, "all_numerical_checkpoints_verified": True,
            "all_validation_metrics_recomputed": True, "common_validation_rosters_verified": True,
            "archive_contents_read_back": True, "test_evaluated": False,
            "inference_replayed": False,
            "publication_runtime": {"python": platform.python_version(), "packages": _versions()},
            "publisher_sha256": sha(Path(__file__)),
        }
        save(stage / "publication_audit.json", audit)
        (stage / "RESULTS.md").write_text(tables(stage))
        save(stage / "manifest.json", published_files(stage))
        verified = verify_publication(stage)
        stage.rename(output)
    return {**verified, "output": str(output), "protocol_sha256": protocol["identity_sha256"],
            "archive_bytes": sum(entry["bytes"] for entry in index["groups"].values()),
            "selected": result["selected"], "matched_family_selected": result["matched_family_selected"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--environment", type=Path)
    parser.add_argument("--run-id", type=int)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        if args.study or args.output or args.environment or args.run_id:
            parser.error("--verify is separate from publication arguments")
        result = verify_publication(args.verify)
    elif args.study is None or args.output is None:
        parser.error("Publication requires --study and --output")
    else:
        result = publish(args.study, args.output, environment=args.environment, run_id=args.run_id)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
