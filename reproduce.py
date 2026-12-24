"""
Rebuild every table and figure from the raw exchange files, then run the tests.

    python reproduce.py              everything (about 6-10 minutes)
    python reproduce.py --skip-data  start from data/clean

Steps inside one stage do not depend on each other and run at the same time.
The C++ engine must be built first:  python setup.py build_ext --inplace
The speed benchmark is separate (python -m src.engine.benchmark), as its timings vary between runs.
"""
import subprocess
import sys
import time

STAGES = [
    ("Clean data", ["src.pipeline.build_dataset"]),
    ("Checks and price model", ["src.pipeline.quality_checks", "src.analysis.explore", "src.model.validate_price_model"]),
    ("Valuation", ["src.valuation.risk_premium", "src.valuation.settlement_audit"]),
    ("Hedge backtest", ["src.hedging.backtest"]),
    ("Robustness and new contracts", ["src.hedging.robustness", "src.hedging.new_contracts", "src.valuation.figures"]),
    ("Hedge figures", ["src.hedging.figures"]),
    ("Tests", ["pytest -q"]),
]


def main() -> int:
    stages = STAGES[1:] if "--skip-data" in sys.argv else STAGES
    for name, modules in stages:
        t = time.time()
        procs = [(m, subprocess.Popen([sys.executable, "-m", *m.split()], stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, errors="replace")) for m in modules]
        results = [(m, p.communicate()[0], p.returncode) for m, p in procs]
        failed = [r for r in results if r[2]]
        print(f"{'FAILED' if failed else 'ok':7s}{name} ({time.time() - t:.0f}s)", flush=True)
        for m, out, _ in failed:
            print(f"--- {m}\n{out[-3000:]}")
        if failed:
            return 1
    print("Everything rebuilt. Results are in reports/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
