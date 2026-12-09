from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from turbofan_tip_vib.coordinator import TestcellCoordinator, load_default_calibration
from turbofan_tip_vib.http_api import create_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turbofan_tip_vib",
        description="Civil turbofan test-cell blade-tip vibration reduction & flutter calibration CLI",
    )
    parser.add_argument(
        "--db-path",
        default=os.environ.get("TIP_VIB_DB_PATH", ":memory:"),
        help="SQLite WAL database path (default: :memory: or TIP_VIB_DB_PATH)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end test-cell calibration, ingestion, retraction, and rollback demo")

    bench_p = sub.add_parser("bench", help="Run linear-time throughput and tracemalloc memory benchmark")
    bench_p.add_argument("--items", type=int, default=800, help="Number of synthetic station readings")
    bench_p.add_argument("--batch-size", type=int, default=32, help="Micro-batch size")

    sub.add_parser("fault-replay", help="Run permutation, split-batch, masking, offset, and surge parity replay")

    round_replay_p = sub.add_parser(
        "round-replay",
        help="Run same-round continuation replay: split/shuffled uploads, crash recovery, re-split retries, full-batch parity",
    )
    round_replay_p.add_argument("--items", type=int, default=48, help="Number of synthetic station readings")
    round_replay_p.add_argument("--seed", type=int, default=9613, help="Synthetic data seed")

    serve_p = sub.add_parser("serve", help="Start ThreadingHTTPServer JSON API")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cal = load_default_calibration()
    coord = TestcellCoordinator(db_path=args.db_path, default_calibration=cal)

    try:
        if args.command == "demo":
            result = coord.run_demo()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "bench":
            report = coord.run_bench(items=max(1, args.items), batch_size=max(1, args.batch_size))
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
            return 0

        if args.command == "fault-replay":
            report = coord.run_fault_replay()
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report.get("status") == "ok" else 1

        if args.command == "round-replay":
            report = coord.run_round_replay(items=max(1, args.items), seed=args.seed)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report.get("status") == "ok" else 1

        if args.command == "serve":
            server = create_server(args.host, args.port, coord)
            print(
                json.dumps(
                    {"status": "listening", "host": args.host, "port": server.server_address[1]},
                    ensure_ascii=False,
                ),
                flush=True,
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0
    finally:
        coord.close()

    return 1


def main() -> int:
    return run_cli(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
