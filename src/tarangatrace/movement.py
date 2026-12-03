"""Inclusive FLAT band for close-to-close simple returns."""
import numpy as np


def movement_sign(returns, threshold_bps):
    bound = threshold_bps / 10000
    # Division followed by subtraction can shift an exact boundary by a few ulps.
    tolerance = 4 * np.finfo(float).eps * (1 + bound)
    return np.select([returns > bound + tolerance, returns < -bound - tolerance],
                     [1, -1], default=0)
