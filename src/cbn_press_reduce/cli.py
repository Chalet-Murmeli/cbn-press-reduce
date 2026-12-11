"""Command-line interface for cbn_press_reduce (demo, bench, fault-replay, serve)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from cbn_press_reduce.anvil_fuzz.contracts import SyntheticChamberConfig
from cbn_press_reduce.anvil_fuzz.service import AnvilFuzzService
from cbn_press_reduce.cycle_ledger.service import CycleLedgerService
from cbn_press_reduce.http_api import create_server
from cbn_press_reduce.press_verify.service import PressVerifyService


def run_demo(db_path: str = ":memory:") -> dict[str, Any]:
    """Execute end-to-end six-anvil calibration demo and five-way equivalence check."""
    fuzz = AnvilFuzzService()
    ledger = CycleLedgerService(db_path=db_path)
    try:
        verify = PressVerifyService(ledger=ledger)
        readings = fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(
                sample_count=72,
                seed=1103,
                blank_ratio=0.12,
                future_ratio=0.05,
                fault_ratio=0.04,
                overpressure_ratio=0.06,
            )
        )
        cutoff_ts = 1_735_689_600 + 3600
        batch_result = verify.run_synthesis_batch(
            readings=readings,
            batch_key="demo-cbn-cycle-001",
            cutoff_ts=cutoff_ts,
            micro_batch_size=8,
        )
        eccentric_readings = fuzz.generate_chamber_cycles(cycle_count=6, seed=1103)
        eccentric_batch_result = verify.run_synthesis_batch(
            readings=eccentric_readings,
            batch_key="demo-six-axis-eccentric-001",
            micro_batch_size=6,
        )
        parity = fuzz.run_five_way_parity(sample_count=72, seed=1103, micro_batch_size=8)
        audit = verify.get_verification_summary()
        return {
            "command": "demo",
            "batch_result": batch_result.to_dict(),
            "eccentric_batch_result": eccentric_batch_result.to_dict(),
            "five_way_parity": parity.to_dict(),
            "verification_audit": audit.to_dict(),
        }
    finally:
        ledger.close()


def run_bench(items: int, batches: int, scenario: str = "baseline") -> dict[str, Any]:
    """Run streaming micro-batch throughput and bounded-memory tracemalloc benchmark."""
    fuzz = AnvilFuzzService()
    normalized = (scenario or "baseline").replace("-", "_").lower()
    if normalized in {"baseline", "default", "standard"}:
        report = fuzz.run_memory_bench(items=items, batches=batches)
        return {"command": "bench", "scenario": "baseline", "benchmark": report.to_dict()}
    if normalized == "all":
        stress = fuzz.run_stress_scenarios(items=items, batches=batches)
        return {"command": "bench", "scenario": "all", "stress": stress.to_dict()}
    report = fuzz.run_condition_bench(normalized, items=items, batches=batches)
    baseline = fuzz.run_memory_bench(items=items, batches=batches)
    return {
        "command": "bench",
        "scenario": normalized,
        "benchmark": report.to_dict(),
        "baseline": baseline.to_dict(),
        "baseline_check": {
            "peak_limit_kib": 16_384.0,
            "elapsed_limit_ms": 10_000.0,
            "peak_within_baseline": report.peak_mem_kib <= 16_384.0,
            "elapsed_within_baseline": report.elapsed_ms <= 10_000.0,
            "within_baseline": report.peak_mem_kib <= 16_384.0 and report.elapsed_ms <= 10_000.0,
        },
    }


def run_reconcile(db_path: str = ":memory:") -> dict[str, Any]:
    """Print the current-calibration eccentric-load reconciliation for a ledger."""
    ledger = CycleLedgerService(db_path=db_path)
    try:
        verify = PressVerifyService(ledger=ledger)
        reconciliation = verify.get_eccentric_reconciliation()
        audit = verify.get_verification_summary()
        return {
            "command": "reconcile",
            "db": db_path,
            "reconciliation": reconciliation.to_dict(),
            "verification_audit": audit.to_dict(),
        }
    finally:
        ledger.close()


def run_fault_replay() -> dict[str, Any]:
    """Run concurrency, stale-recipe, retraction, rollback, and sensor-fault replay."""
    fuzz = AnvilFuzzService()
    report = fuzz.run_fault_replay()
    return {"command": "fault-replay", "replay": report.to_dict()}


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with demo, bench, fault-replay, and serve commands."""
    parser = argparse.ArgumentParser(
        prog="cbn_press_reduce",
        description="Six-anvil cBN synthesis chamber pressure-temperature micro-batch reduction CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end six-anvil calibration demo")
    p_demo.add_argument("--db", default=":memory:", help="SQLite ledger path (default: :memory:)")

    p_bench = sub.add_parser("bench", help="Run streaming micro-batch tracemalloc benchmark")
    p_bench.add_argument("--items", type=int, default=600, help="Total sensor readings to stream")
    p_bench.add_argument("--batches", type=int, default=30, help="Number of micro-batches")
    p_bench.add_argument(
        "--scenario",
        default="baseline",
        help="Stress condition: baseline, large-offset/large_offset (1e9 K), broken-tc/broken_tc, combined, all",
    )

    sub.add_parser("fault-replay", help="Replay recipe switch, retraction, and sensor faults")

    p_reconcile = sub.add_parser(
        "reconcile", help="Reconcile measured eccentric-load evidence against current calibration"
    )
    p_reconcile.add_argument("--db", default=os.environ.get("CBN_PRESS_DB", ":memory:"), help="SQLite ledger path")

    p_serve = sub.add_parser("serve", help="Start pure-stdlib HTTP diagnostic server")
    p_serve.add_argument(
        "--host",
        default=os.environ.get("CBN_PRESS_HOST", "127.0.0.1"),
        help="Bind host address",
    )
    p_serve.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("CBN_PRESS_PORT", "18482")),
        help="Bind port number",
    )
    p_serve.add_argument(
        "--db",
        default=os.environ.get("CBN_PRESS_DB", ":memory:"),
        help="SQLite ledger path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.subcommand == "demo":
        payload = run_demo(db_path=args.db)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if payload["five_way_parity"]["equivalent"] else 1

    if args.subcommand == "bench":
        payload = run_bench(items=args.items, batches=args.batches, scenario=args.scenario)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        if args.scenario == "all":
            return 0 if payload["stress"]["all_within_baseline"] else 1
        if args.scenario != "baseline":
            return 0 if payload["baseline_check"]["within_baseline"] else 1
        return 0

    if args.subcommand == "reconcile":
        payload = run_reconcile(db_path=args.db)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if payload["reconciliation"]["consistent"] else 1

    if args.subcommand == "fault-replay":
        payload = run_fault_replay()
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if payload["replay"]["all_passed"] else 1

    if args.subcommand == "serve":
        server, app = create_server(host=args.host, port=args.port, db_path=args.db)
        try:
            print(
                json.dumps(
                    {
                        "status": "listening",
                        "host": args.host,
                        "port": server.server_address[1],
                        "db": args.db,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.close()
        return 0

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
