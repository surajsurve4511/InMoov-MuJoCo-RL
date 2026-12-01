#!/usr/bin/env python3
"""Stdlib unittest CLI runner for the inmoov_mujoco_rl 4-tier E2E test suite."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.e2e.helpers import FEATURE_NAMES, _cleanup_session_smoke, get_process_max_rss_mb
from tests.e2e.test_tier1_features import TestTier1Features
from tests.e2e.test_tier2_boundaries import TestTier2Boundaries
from tests.e2e.test_tier3_combinations import TestTier3Combinations
from tests.e2e.test_tier4_scenarios import TestTier4Scenarios

TEST_CLASSES = [
    TestTier1Features,
    TestTier2Boundaries,
    TestTier3Combinations,
    TestTier4Scenarios,
]

SCOPE_REQUIRES = {
    "all": {"m1", "m2", "m3"},
    "pre-m2": {"m1"},
    "m1": {"m1"},
    "m2": {"m1", "m2"},
    "m3": {"m3"},
}


def _parse_int_filter(raw: str, valid_range: range, label: str) -> set[int]:
    val = raw.strip().lower()
    if val == "all":
        return set(valid_range)
    selected: set[int] = set()
    for part in val.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            num = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid {label} value: '{part}'") from exc
        if num not in valid_range:
            raise argparse.ArgumentTypeError(
                f"{label} {num} out of range ({valid_range.start}..{valid_range.stop - 1})"
            )
        selected.add(num)
    if not selected:
        raise argparse.ArgumentTypeError(f"Empty {label} filter")
    return selected


def collect_tests(
    tiers: set[int],
    features: set[int],
    scope: str,
) -> list[tuple[type[unittest.TestCase], str, dict[str, Any]]]:
    allowed_req = SCOPE_REQUIRES[scope]
    collected: list[tuple[type[unittest.TestCase], str, dict[str, Any]]] = []
    loader = unittest.TestLoader()

    for cls in TEST_CLASSES:
        for method_name in loader.getTestCaseNames(cls):
            fn = getattr(cls, method_name)
            tier = getattr(fn, "_e2e_tier", None)
            feat_tuple = getattr(fn, "_e2e_features", None)
            req = getattr(fn, "_e2e_requires", None)
            test_id = getattr(fn, "_e2e_id", method_name)
            if tier is None or feat_tuple is None or req is None:
                continue
            if tier not in tiers:
                continue
            if req not in allowed_req:
                continue
            if not any(f in features for f in feat_tuple):
                continue
            meta = {
                "id": test_id,
                "tier": tier,
                "features": feat_tuple,
                "requires": req,
                "name": f"{cls.__name__}.{method_name}",
            }
            collected.append((cls, method_name, meta))
    return collected


class TrackingTestResult(unittest.TextTestResult):
    """Records per-test outcome for JSON reporting."""

    def __init__(self, stream: Any, descriptions: bool, verbosity: int) -> None:
        super().__init__(stream, descriptions, verbosity)
        self.outcomes: list[dict[str, Any]] = []
        self._start_times: dict[str, float] = {}

    def startTest(self, test: unittest.TestCase) -> None:
        self._start_times[test.id()] = time.monotonic()
        super().startTest(test)

    def _record(self, test: unittest.TestCase, status: str, detail: str | None = None) -> None:
        elapsed = time.monotonic() - self._start_times.get(test.id(), time.monotonic())
        method = getattr(test, test._testMethodName)
        self.outcomes.append(
            {
                "id": getattr(method, "_e2e_id", test._testMethodName),
                "tier": getattr(method, "_e2e_tier", None),
                "features": list(getattr(method, "_e2e_features", ())),
                "requires": getattr(method, "_e2e_requires", None),
                "test": test.id(),
                "status": status,
                "duration_s": round(elapsed, 4),
                "detail": detail,
            }
        )

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        self._record(test, "pass")

    def addFailure(self, test: unittest.TestCase, err: Any) -> None:
        super().addFailure(test, err)
        self._record(test, "fail", self._exc_info_to_string(err, test))

    def addError(self, test: unittest.TestCase, err: Any) -> None:
        super().addError(test, err)
        self._record(test, "error", self._exc_info_to_string(err, test))

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        self._record(test, "skip", reason)


def print_dry_run_summary(
    selected: list[tuple[type[unittest.TestCase], str, dict[str, Any]]]
) -> None:
    tier_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    t1_feat = {f: 0 for f in FEATURE_NAMES}
    t2_feat = {f: 0 for f in FEATURE_NAMES}
    t3_pairs: set[tuple[int, int]] = set()

    for _, _, meta in selected:
        t = meta["tier"]
        tier_counts[t] += 1
        feats = meta["features"]
        if t == 1:
            for f in feats:
                t1_feat[f] += 1
        elif t == 2:
            for f in feats:
                t2_feat[f] += 1
        elif t == 3:
            for a, b in itertools.combinations(sorted(feats), 2):
                t3_pairs.add((a, b))
        print(
            f"{meta['id']:10s} | Tier {t} | req={meta['requires']:2s} | "
            f"F={','.join(str(x) for x in feats):13s} | {meta['name']}"
        )

    print("\n=== Dry-Run Summary ===")
    print(f"Total selected: {len(selected)}")
    print(
        f"By tier: Tier1={tier_counts[1]}, Tier2={tier_counts[2]}, "
        f"Tier3={tier_counts[3]}, Tier4={tier_counts[4]}"
    )
    print("Tier 1 per-feature:", {f"F{f}": c for f, c in t1_feat.items()})
    print("Tier 2 per-feature:", {f"F{f}": c for f, c in t2_feat.items()})
    print(f"Tier 3 pairwise coverage: {len(t3_pairs)}/28 pairs")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run inmoov_mujoco_rl 4-tier opaque-box E2E test suite."
    )
    parser.add_argument(
        "--tier",
        default="all",
        help="Comma-separated tier numbers (1..4) or 'all' (default: all)",
    )
    parser.add_argument(
        "--feature",
        default="all",
        help="Comma-separated feature numbers (1..8) or 'all' (default: all)",
    )
    parser.add_argument(
        "--scope",
        choices=["all", "pre-m2", "m1", "m2", "m3"],
        default="all",
        help="Milestone scope filter (default: all)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List matched tests and counts without importing MuJoCo/SB3 or running tests",
    )
    parser.add_argument(
        "--failfast",
        action="store_true",
        help="Stop on first failure or error",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose unittest output (default verbosity=2)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Minimal unittest output (verbosity=1)",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=None,
        help="Optional path to write JSON test summary report",
    )

    try:
        args = parser.parse_args(argv)
        tiers = _parse_int_filter(args.tier, range(1, 5), "tier")
        features = _parse_int_filter(args.feature, range(1, 9), "feature")
    except (SystemExit, argparse.ArgumentTypeError) as exc:
        if isinstance(exc, SystemExit):
            return int(exc.code) if isinstance(exc.code, int) else 2
        print(f"Argument error: {exc}", file=sys.stderr)
        return 2

    selected = collect_tests(tiers=tiers, features=features, scope=args.scope)
    if not selected:
        print(
            f"No E2E tests matched filters (tier={args.tier}, feature={args.feature}, scope={args.scope}).",
            file=sys.stderr,
        )
        return 2

    if args.dry_run:
        print_dry_run_summary(selected)
        if args.json_report is not None:
            args.json_report.parent.mkdir(parents=True, exist_ok=True)
            args.json_report.write_text(
                json.dumps(
                    {
                        "dry_run": True,
                        "selected": len(selected),
                        "scope": args.scope,
                        "tests": [meta for _, _, meta in selected],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return 0

    verbosity = 1 if args.quiet else 2
    suite = unittest.TestSuite()
    for cls, method_name, _ in selected:
        suite.addTest(cls(method_name))

    t0 = time.monotonic()
    runner = unittest.TextTestRunner(
        verbosity=verbosity,
        failfast=args.failfast,
        resultclass=TrackingTestResult,
    )
    try:
        result: TrackingTestResult = runner.run(suite)  # type: ignore[assignment]
    finally:
        _cleanup_session_smoke()
    elapsed = time.monotonic() - t0

    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "dry_run": False,
            "scope": args.scope,
            "selected": len(selected),
            "tests_run": result.testsRun,
            "passed": result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
            "failures": len(result.failures),
            "errors": len(result.errors),
            "skipped": len(result.skipped),
            "elapsed_s": round(elapsed, 3),
            "max_rss_mb": round(get_process_max_rss_mb(), 2),
            "outcomes": result.outcomes,
        }
        args.json_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return 0 if (result.testsRun > 0 and result.wasSuccessful()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
