"""Run the complete Ergon study once and verify its reproducibility record."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from ergon import ResearchConfig, audit_prices, publish_study, run_study
from ergon.reporting import sha256


ROOT = Path(__file__).resolve().parent


def _protected_hashes(config: ResearchConfig) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for relative in config.protected_paper_files:
        path = config.project_root / relative
        if path.is_file():
            hashes[relative] = sha256(path)
    return hashes


def _run_tests(config: ResearchConfig) -> None:
    environment = os.environ.copy()
    environment["PYTHONPYCACHEPREFIX"] = str(
        Path(tempfile.gettempdir()) / "ergon-mini-pycache"
    )
    command = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    print("RUN", " ".join(command), flush=True)
    subprocess.run(
        command,
        cwd=config.project_root,
        env=environment,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="run only the analysis; the default complete run executes the test suite once first",
    )
    args = parser.parse_args()

    config = ResearchConfig.default(ROOT)
    before = _protected_hashes(config)
    if not args.skip_tests:
        _run_tests(config)

    audit = audit_prices(config)
    study = run_study(audit, config)
    artifact_count = publish_study(study, config)

    after = _protected_hashes(config)
    if before != after:
        raise RuntimeError("a protected manuscript file changed during the analysis pipeline")
    if (config.project_root / "paper" / "generated").exists():
        raise RuntimeError("the analysis pipeline created paper/generated")

    reference = study.boundary_results.loc[
        study.boundary_results["analysis"].eq("pooled_grid")
        & study.boundary_results["is_headline_parameters"]
        & study.boundary_results["is_reference_quote"],
        [
            "regime",
            "swap_quote_aud_per_mwh",
            "break_even_cap_premium_aud_per_mwh",
            "ci95_low_aud_per_mwh",
            "ci95_high_aud_per_mwh",
        ],
    ]
    print(reference.to_string(index=False))
    print(
        f"PIPELINE VERIFIED: {artifact_count} declared artifacts; "
        "one analysis execution; manuscript hashes unchanged."
    )


if __name__ == "__main__":
    main()
