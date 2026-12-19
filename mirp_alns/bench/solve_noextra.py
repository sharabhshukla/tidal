"""solve.py without the warpmoves operators (fastls.EXTRA = False), for ablations."""
from mirp_alns import fastls, solve

fastls.EXTRA = False
solve.main()
