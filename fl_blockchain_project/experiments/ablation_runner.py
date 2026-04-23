import itertools
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class AblationCase:
    name: str
    env: Dict[str, str]


def run_case(case: AblationCase) -> int:
    env = os.environ.copy()
    env.update(case.env)
    print(f"\n=== Running: {case.name} ===")
    print(f"Env override: {case.env}")
    process = subprocess.run([sys.executable, "main.py"], env=env)
    return process.returncode


def build_cases() -> List[AblationCase]:
    return [
        AblationCase(
            name="baseline_fl_only",
            env={
                "FL_AGGREGATION_STRATEGY": "fedavg",
                "FL_ROBUST_FILTER_ENABLED": "0",
                "FL_DP_LOCAL_ENABLED": "0",
                "FL_BLOCKCHAIN_MODE": "simple",
            },
        ),
        AblationCase(
            name="fl_plus_local_dp",
            env={
                "FL_AGGREGATION_STRATEGY": "fedavg",
                "FL_ROBUST_FILTER_ENABLED": "0",
                "FL_DP_LOCAL_ENABLED": "1",
                "FL_DP_ADAPTIVE_ENABLED": "1",
                "FL_BLOCKCHAIN_MODE": "simple",
            },
        ),
        AblationCase(
            name="fl_plus_local_dp_plus_robust",
            env={
                "FL_AGGREGATION_STRATEGY": "fedprox",
                "FL_ROBUST_FILTER_ENABLED": "1",
                "FL_ROBUST_FILTER_METHOD": "cosine",
                "FL_DP_LOCAL_ENABLED": "1",
                "FL_BLOCKCHAIN_MODE": "simple",
            },
        ),
        AblationCase(
            name="full_system_consortium_ready",
            env={
                "FL_AGGREGATION_STRATEGY": "fedprox",
                "FL_ROBUST_FILTER_ENABLED": "1",
                "FL_ROBUST_FILTER_METHOD": "krum",
                "FL_DP_LOCAL_ENABLED": "1",
                "FL_DP_ADAPTIVE_ENABLED": "1",
                "FL_BLOCKCHAIN_MODE": "consortium",
            },
        ),
    ]


def main() -> int:
    failures = []
    for case in build_cases():
        code = run_case(case)
        if code != 0:
            failures.append((case.name, code))

    print("\n=== Ablation summary ===")
    if not failures:
        print("All ablation cases completed successfully.")
        return 0
    for name, code in failures:
        print(f"- {name}: failed with code {code}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
