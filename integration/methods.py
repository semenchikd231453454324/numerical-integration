import math

import numpy as np

CHUNK = 1 << 20


def nodes(a, b, n):
    return np.linspace(a, b, n + 1)


def left_rectangles(f, a, b, n):
    h = (b - a) / n
    return h * np.sum(f(a + h * np.arange(n)))


def midpoint(f, a, b, n):
    h = (b - a) / n
    total = 0.0
    for start in range(0, n, CHUNK):
        k = np.arange(start, min(n, start + CHUNK))
        total += np.sum(f(a + h * (k + 0.5)))
    return h * total


def trapezoid(f, a, b, n):
    x = nodes(a, b, n)
    return trapezoid_table(x, f(x))


def simpson(f, a, b, n):
    x = nodes(a, b, n)
    return simpson_table(x, f(x))


def trapezoid_table(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    h = x[1] - x[0]
    return h * (y.sum() - (y[0] + y[-1]) / 2)


def midpoint_table(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return (x[2] - x[0]) * y[1::2].sum()


def simpson_table(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (len(x) - 1) % 2:
        raise ValueError(len(x))
    h = x[1] - x[0]
    return h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


def runge_error(fine, coarse, order):
    return (fine - coarse) / (2 ** order - 1)


def richardson(fine, coarse, order):
    return fine + runge_error(fine, coarse, order)


def legendre(n, x):
    previous, current = np.ones_like(x), np.array(x, dtype=float)
    for k in range(2, n + 1):
        previous, current = current, ((2 * k - 1) * x * current - (k - 1) * previous) / k
    derivative = n * (x * current - previous) / (x * x - 1)
    return current, derivative


def gauss_legendre(n):
    x = np.cos(np.pi * (np.arange(1, n + 1) - 0.25) / (n + 0.5))
    for _ in range(100):
        value, derivative = legendre(n, x)
        step = value / derivative
        x = x - step
        if np.max(np.abs(step)) < 1e-15:
            break
    _, derivative = legendre(n, x)
    weights = 2 / ((1 - x * x) * derivative ** 2)
    return x[::-1], weights[::-1]


def gauss(f, a, b, points, panels=1):
    t, w = gauss_legendre(points)
    h = (b - a) / panels
    total = 0.0
    step = max(1, CHUNK // points)
    for start in range(0, panels, step):
        left = a + h * np.arange(start, min(panels, start + step))
        x = left[:, None] + h / 2 * (1 + t)
        total += np.sum(w * f(x))
    return h / 2 * total


def filon_coefficients(theta):
    if theta < 0.05:
        t2 = theta * theta
        alpha = theta * t2 * (2 / 45 - t2 * (2 / 315 - t2 * 2 / 4725))
        beta = 2 / 3 + t2 * (2 / 15 - t2 * (4 / 105 - t2 * 2 / 567))
        gamma = 4 / 3 - t2 * (2 / 15 - t2 * (1 / 210 - t2 / 11340))
    else:
        s, c = math.sin(theta), math.cos(theta)
        alpha = 1 / theta + s * c / theta ** 2 - 2 * s * s / theta ** 3
        beta = 2 * ((1 + c * c) / theta ** 2 - 2 * s * c / theta ** 3)
        gamma = 4 * (s / theta ** 3 - c / theta ** 2)
    return alpha, beta, gamma


def filon_sin(f, a, b, omega, n):
    if n % 2:
        raise ValueError(n)
    x = nodes(a, b, n)
    h = (b - a) / n
    alpha, beta, gamma = filon_coefficients(omega * h)
    y = f(x)
    s = y * np.sin(omega * x)
    even = s[::2].sum() - (s[0] + s[-1]) / 2
    odd = s[1::2].sum()
    return h * (alpha * (y[0] * math.cos(omega * a) - y[-1] * math.cos(omega * b)) + beta * even + gamma * odd)


def monte_carlo(f, box, n, rng, inside=None):
    lower = np.array([low for low, _ in box], dtype=float)
    upper = np.array([high for _, high in box], dtype=float)
    points = rng.uniform(lower, upper, size=(n, len(box))).T
    values = f(*points)
    if inside is not None:
        values = np.where(inside(*points), values, 0.0)
    volume = float(np.prod(upper - lower))
    return volume * values.mean(), volume * values.std(ddof=1) / math.sqrt(n)
