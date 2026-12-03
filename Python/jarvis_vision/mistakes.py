"""
Minimal stub for jarvis_vision.mistakes used in integration tests.

The original project may have a more sophisticated module that analyzes
mistakes for defective builds. For the purposes of these unit tests we
only need a few attributes to be present so that the test imports
succeed.

Providing simple placeholders keeps the test environment lightweight
and avoids pulling in missing dependencies that are unrelated to the
tests being run.
"""

# The tests only reference these symbols
MISTAKES = {}
OTHER_COLOR = "unknown"

def footprint(*args, **kwargs):
    """Return a trivial result – a 2‑D grid of None.

    The real implementation would calculate a footprint for a player
    piece; the tests merely ensure the function exists.
    """
    return None

def plan_shots(*args, **kwargs):
    """Return an empty plan.

    The original function would return the list of shot coordinates to
    train a model.  Here we simply return an empty list.
    """
    return []

# End of module
