"""solve.py as a portfolio of 2 searches x 8 threads (for evaluate.py --solver mirp_alns.bench.solve_par2)."""
import sys

from mirp_alns import solve

argv = sys.argv[1:]
if "--threads" in argv:
    i = argv.index("--threads")
    del argv[i:i + 2]
sys.argv = [sys.argv[0], *argv, "--parallel", "2", "--threads", "16"]
solve.main()
