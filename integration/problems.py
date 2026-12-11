import math

import numpy as np

from .methods import gauss

TABLE_X = np.linspace(0.0, 2.0, 9)
TABLE_Y = np.array([1.000000, 0.989616, 0.958851, 0.908852, 0.841471, 0.759188, 0.664997, 0.562278, 0.454649])


def sinc(x):
    return np.sinc(np.asarray(x, dtype=float) / np.pi)


def si(x, terms=40):
    return sum((-1) ** k * x ** (2 * k + 1) / ((2 * k + 1) * math.factorial(2 * k + 1)) for k in range(terms))


SINC_EXACT = si(2.0)


def cos_over_sqrt(x):
    return np.cos(x) / np.sqrt(x)


def cos_over_sqrt_regular(x):
    x = np.asarray(x, dtype=float)
    positive = np.where(x > 0, x, 1.0)
    return np.where(x > 0, -2 * np.sin(positive / 2) ** 2 / np.sqrt(positive), 0.0)


def cos_of_square(t):
    return 2 * np.cos(np.asarray(t, dtype=float) ** 2)


SINGULAR_EXACT = sum((-1) ** k / (math.factorial(2 * k) * (2 * k + 0.5)) for k in range(20))

OMEGA = 100.0


def envelope(x):
    return 1 / (1 + np.asarray(x, dtype=float))


def oscillating(x):
    return np.sin(OMEGA * x) * envelope(x)


OSCILLATING_REFERENCE = gauss(oscillating, 0.0, 1.0, 10, 4000)

REGION_BOX = [(-3.0, 1.0), (-7.0, 2.0)]
REGION_EXACT = 64 / 15


def region_integrand(x, y):
    return x - y


def region_inside(x, y):
    return (y >= 2 * x - 1) & (y <= 2 - x * x)
