"""Commands for restoring and verifying the published reproduction."""
import argparse
import os
import subprocess
import sys

from geoinr_repro.artifacts import restore_records, restore_weights


def verify(include_weights):
    restore_records.main()
    if include_weights:
        for name, digest in restore_weights.manifest(restore_weights.ARTIFACTS / "weights.sha256").items():
            path = restore_weights.VERIFIED / name
            if restore_weights.sha256(path) != digest:
                raise ValueError(f"Checkpoint checksum differs: {name}")
    checks = ("report", "verify_all", "influence", "verify_controls", "check_legacy_cpu",
              "verify_followup", "cv_dominant", "verify_historical", "verify_topography", "summary")
    weight_checks = {"verify_controls", "check_legacy_cpu", "verify_followup", "verify_historical"}
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(restore_weights.ROOT), env.get("PYTHONPATH"))))
    for module in checks:
        command = [sys.executable, "-m", f"geoinr_repro.reporting.{module}"]
        if not include_weights and module in weight_checks:
            command.append("--metrics-only")
        subprocess.run(command, cwd=restore_weights.VERIFIED, env=env, check=True)
    print("Report:", restore_weights.VERIFIED / "RESULTS.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(required=True, dest="command")
    subcommands.add_parser("restore-records", help="Unpack raw metrics, folds, and curves")
    validate = subcommands.add_parser("verify", help="Recalculate the original and follow-up results")
    validate.add_argument("--weights", action="store_true", help="Also verify all restored checkpoints and CPU replays")
    args = parser.parse_args()
    if args.command == "restore-records":
        restore_records.main()
    else:
        verify(args.weights)


if __name__ == "__main__":
    main()
