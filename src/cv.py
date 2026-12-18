"""Purged, embargoed walk-forward splits.

Problem: the label at row s is the return over rows s..s+h, so it is only fully known at row s+h.
A training row whose label window overlaps the test period leaks test-period returns into training.
  * PURGE   : drop training rows s with s + h >= first test row.
  * EMBARGO : also leave an extra gap of `embargo` rows between the end of training and the test
              block (guards against serial correlation of features/labels across the boundary).
Training set is expanding (everything older than the purge/embargo cut-off).
"""
import numpy as np


def purged_walk_forward(n, min_train, step, horizon, embargo):
    start = min_train
    while start < n:
        stop = min(start + step, n)
        last_train = start - 1 - horizon - embargo           # last allowed training row
        if last_train > 0:
            yield np.arange(0, last_train + 1), np.arange(start, stop)
        start = stop
