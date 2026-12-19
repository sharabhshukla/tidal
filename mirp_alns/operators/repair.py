"""Repair operators: (decoder, solution, neighbourhood) -> new solution or None."""

from __future__ import annotations

from mirp_alns.submip import repair as submip_repair


def submip(dec, sol, nb, *, seed, threads, time_limit):
    """Time-restricted monolith sub-MIP on the neighbourhood, warm-started from the current solution."""
    return submip_repair(dec, sol, nb, seed=seed, threads=threads, time_limit=time_limit)


OPERATORS = {"submip": submip}
