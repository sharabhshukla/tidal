"""solve.py with the local search ranking moves by stacked block-diagonal PDLP (fastls.BLOCKS = True)."""
from mirp_alns import fastls, solve

fastls.BLOCKS = True
solve.main()
