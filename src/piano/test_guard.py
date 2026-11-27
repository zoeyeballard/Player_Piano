# STAND-IN test-set guard (written by Zoey).
"""Guard against accidental held-out test-set access."""


class TestSetLocked(Exception):
    pass


def load_test_once(df, splits, confirm_final=False, force=False):
    raise NotImplementedError
