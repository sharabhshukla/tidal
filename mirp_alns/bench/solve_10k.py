"""solve.py as committed in 61d9cf1: 10k candidates, no warpmoves operators, no diversity limit."""
from mirp_alns import fastls, solve

fastls.EXTRA = False
fastls.MAX_REUSE = 10**9
solve.main()
