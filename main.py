from pathlib import Path

import numpy as np

np.seterr(divide="ignore", invalid="ignore", over="ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from integration import methods as m
from integration import problems as p

HERE = Path(__file__).parent
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
GRAY = "#9a9a9a"
COLORS = {"left": GRAY, "mid": "#a0714f", "trap": "#eb6834", "simp": "#2a78d6",
          "g2": "#8fd3b4", "g3": "#3fb486", "g4": "#13795b", "filon": "#8e5bd6", "subtract": "#d64545", "substitute": "#8e5bd6"}


def sci(value, digits=2):
    if value == 0:
        return "0"
    if 1 <= abs(value) < 1000:
        return f"{value:.{digits}g}".replace(".", ",").replace("-", "−")
    mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
    return f"{mantissa.replace('.', ',').replace('-', '−')}·10{str(int(exponent)).translate(SUPERSCRIPT)}"


def num(value, digits=7):
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def count(value):
    return f"{value:,}".replace(",", " ")


def sweep(rule, evaluations, exact, start=2, stop=1e-12, budget=2 ** 22):
    points = []
    n = start
    while True:
        value = rule(n)
        error = abs(value - exact)
        points.append((n, evaluations(n), value, error))
        if error < stop or evaluations(n) >= budget:
            return points
        n *= 2


def observed_order(points):
    pairs = [(a[3], b[3]) for a, b in zip(points, points[1:]) if b[3] > 1e-11]
    return float(np.log2(pairs[-1][0] / pairs[-1][1])) if pairs else float("nan")


def first_below(points, eps):
    stable = [i for i in range(len(points)) if all(pt[3] < eps for pt in points[i:])]
    return points[stable[0]] if stable else None


def table_task():
    x, y = p.TABLE_X, p.TABLE_Y
    t_h, t_2h = m.trapezoid_table(x, y), m.trapezoid_table(x[::2], y[::2])
    s_h, s_2h = m.simpson_table(x, y), m.simpson_table(x[::2], y[::2])
    mid = m.midpoint_table(x, y)
    return [("Трапеции, h = 0,5", t_2h, None),
            ("Трапеции, h = 0,25", t_h, m.runge_error(t_h, t_2h, 2)),
            ("Ричардсон: T(0,25) + (T(0,25) − T(0,5))/3", m.richardson(t_h, t_2h, 2), None),
            ("Прямоугольники с центральной точкой, h = 0,5", mid, None),
            ("(T(0,5) + 2·M(0,5))/3", (t_2h + 2 * mid) / 3, None),
            ("Симпсон, h = 0,25", s_h, m.runge_error(s_h, s_2h, 4))]


def smooth_rules(f, a, b):
    return [("Левые прямоугольники", "left", 1, 1, lambda n: m.left_rectangles(f, a, b, n), lambda n: n),
            ("Центральные прямоугольники", "mid", 2, 1, lambda n: m.midpoint(f, a, b, n), lambda n: n),
            ("Трапеции", "trap", 2, 1, lambda n: m.trapezoid(f, a, b, n), lambda n: n + 1),
            ("Симпсон", "simp", 4, 2, lambda n: m.simpson(f, a, b, n), lambda n: n + 1),
            ("Гаусс, 2 точки", "g2", 4, 1, lambda n: m.gauss(f, a, b, 2, n), lambda n: 2 * n),
            ("Гаусс, 3 точки", "g3", 6, 1, lambda n: m.gauss(f, a, b, 3, n), lambda n: 3 * n),
            ("Гаусс, 4 точки", "g4", 8, 1, lambda n: m.gauss(f, a, b, 4, n), lambda n: 4 * n)]


def convergence():
    f, a, b, exact = p.sinc, 0.0, 2.0, p.SINC_EXACT
    result = []
    for name, key, order, start, rule, evaluations in smooth_rules(f, a, b):
        points = sweep(rule, evaluations, exact, start=start, stop=1e-13)
        at_table = (rule(8), evaluations(8))
        result.append({"name": name, "key": key, "order": order, "points": points,
                       "observed": observed_order(points), "table": at_table})
    return result


def single_panel():
    f, a, b, exact = p.sinc, 0.0, 2.0, p.SINC_EXACT
    rows = []
    for n in range(1, 10):
        own = abs(m.gauss(f, a, b, n) - exact) if n <= 6 else None
        trap = abs(m.trapezoid(f, a, b, n - 1) - exact) if n >= 2 else None
        simp = abs(m.simpson(f, a, b, n - 1) - exact) if n >= 3 and n % 2 else None
        rows.append((n, own, trap, simp))
    return rows


def singular():
    eps, exact = 1e-4, p.SINGULAR_EXACT
    rules = [("Центральные прямоугольники, как есть", "mid", 1,
              lambda n: m.midpoint(p.cos_over_sqrt, 0.0, 1.0, n), lambda n: n),
             ("Гаусс, 4 точки, как есть", "g4", 1,
              lambda n: m.gauss(p.cos_over_sqrt, 0.0, 1.0, 4, n), lambda n: 4 * n),
             ("Вычитание особенности + Симпсон", "subtract", 2,
              lambda n: 2.0 + m.simpson(p.cos_over_sqrt_regular, 0.0, 1.0, n), lambda n: n + 1),
             ("Замена x = t² + Симпсон", "simp", 2,
              lambda n: m.simpson(p.cos_of_square, 0.0, 1.0, n), lambda n: n + 1),
             ("Замена x = t² + Гаусс, 4 точки", "substitute", 1,
              lambda n: m.gauss(p.cos_of_square, 0.0, 1.0, 4, n), lambda n: 4 * n)]
    result = []
    for name, key, start, rule, evaluations in rules:
        points = sweep(rule, evaluations, exact, start=start, stop=1e-11, budget=2 ** 26)
        result.append({"name": name, "key": key, "points": points, "hit": first_below(points, eps),
                       "observed": observed_order(points)})
    return eps, result


def oscillating():
    eps, exact, f = 1e-6, p.OSCILLATING_REFERENCE, p.oscillating
    rules = [("Трапеции", "trap", lambda n: m.trapezoid(f, 0.0, 1.0, n), lambda n: n + 1),
             ("Симпсон", "simp", lambda n: m.simpson(f, 0.0, 1.0, n), lambda n: n + 1),
             ("Гаусс, 4 точки", "g4", lambda n: m.gauss(f, 0.0, 1.0, 4, n), lambda n: 4 * n),
             ("Филон", "filon", lambda n: m.filon_sin(p.envelope, 0.0, 1.0, p.OMEGA, n), lambda n: n + 1)]
    result = []
    for name, key, rule, evaluations in rules:
        points = sweep(rule, evaluations, exact, stop=1e-11, budget=2 ** 20)
        result.append({"name": name, "key": key, "points": points, "hit": first_below(points, eps)})
    return eps, result


def monte_carlo(seeds=30):
    sizes = np.unique(np.round(np.logspace(1, 6, 16)).astype(int))
    cases = [("∫₀² sin x / x dx", lambda n, rng: m.monte_carlo(p.sinc, [(0.0, 2.0)], n, rng), p.SINC_EXACT, "simp"),
             ("∬_G (x − y) dx dy", lambda n, rng: m.monte_carlo(p.region_integrand, p.REGION_BOX, n, rng,
                                                               p.region_inside), p.REGION_EXACT, "trap")]
    result = []
    for name, run, exact, key in cases:
        errors = np.zeros((len(sizes), seeds))
        sigmas = np.zeros((len(sizes), seeds))
        for i, n in enumerate(sizes):
            for seed in range(seeds):
                value, sigma = run(int(n), np.random.default_rng(seed))
                errors[i, seed], sigmas[i, seed] = abs(value - exact), sigma
        rows = []
        for n in (100, 10_000, 1_000_000):
            value, sigma = run(n, np.random.default_rng(2026))
            rows.append((n, value, sigma, abs(value - exact)))
        result.append({"name": name, "exact": exact, "key": key, "sizes": sizes, "errors": errors,
                       "sigmas": sigmas, "rows": rows})
    return result


def markdown(table, conv, panel, sing, osc, mc):
    eps_s, sing_rows = sing
    eps_o, osc_rows = osc
    lines = ["# Результаты", "",
             "## VII.9.5 а: таблица с шагом 0,25 (это sin x / x на [0, 2])", "",
             f"Точное значение Si(2) = {num(p.SINC_EXACT, 10)} (по степенному ряду).", "",
             "| Формула | Значение | Ошибка | Оценка по Рунге |", "| :--- | ---: | ---: | ---: |"]
    for name, value, runge in table:
        lines.append(f"| {name} | {num(value)} | {sci(abs(value - p.SINC_EXACT))} | "
                     f"{sci(abs(runge)) if runge is not None else ''} |")
    lines += ["", "## Методы на самой функции sin x / x", "",
              "| Метод | Ошибка при h = 0,25 | Вычислений f | Порядок, теория | Порядок, расчёт |",
              "| :--- | ---: | ---: | ---: | ---: |"]
    for row in conv:
        value, evaluations = row["table"]
        lines.append(f"| {row['name']} | {sci(abs(value - p.SINC_EXACT))} | {evaluations} | {row['order']} | "
                     f"{num(row['observed'], 2)} |")
    lines += ["", "## Одна формула на всём отрезке [0, 2]", "",
              "| Узлов | Гаусс | Трапеции | Симпсон |",
              "| ---: | ---: | ---: | ---: |"]
    for n, own, trap, simp in panel:
        cells = [sci(v) if v is not None else "" for v in (own, trap, simp)]
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines += ["", "Узлы Гаусса — корни многочлена Лежандра, найденные методом Ньютона, "
                  "веса 2 / ((1 − x²)·P′ₙ(x)²).",
              "", f"## VII.9.10 б: ∫₀¹ cos x / √x dx, точность {sci(eps_s, 1)}", "",
              f"Точное значение {num(p.SINGULAR_EXACT, 10)} (по степенному ряду).", "",
              "| Способ | Вычислений f до ошибки < 10⁻⁴ | Значение | Ошибка | Порядок по расчёту |",
              "| :--- | ---: | ---: | ---: | ---: |"]
    for row in sing_rows:
        _, evaluations, value, error = row["hit"]
        lines.append(f"| {row['name']} | {count(evaluations)} | {num(value)} | {sci(error)} | "
                     f"{num(row['observed'], 2)} |")
    lines += ["", f"## VII.9.12 а: ∫₀¹ sin 100x / (1 + x) dx, точность {sci(eps_o, 1)}", "",
              f"Эталон {num(p.OSCILLATING_REFERENCE, 12)} (Гаусс, 10 точек на 4000 отрезках).", "",
              "| Способ | Вычислений f до ошибки < 10⁻⁶ | Значение | Ошибка |", "| :--- | ---: | ---: | ---: |"]
    for row in osc_rows:
        _, evaluations, value, error = row["hit"]
        lines.append(f"| {row['name']} | {count(evaluations)} | {num(value, 9)} | {sci(error)} |")
    lines += ["", "## Монте-Карло", ""]
    for case in mc:
        lines += [f"{case['name']}, точное значение {num(case['exact'], 7)}.", "",
                  "| N | Оценка | σ (по выборке) | Ошибка |", "| ---: | ---: | ---: | ---: |"]
        for n, value, sigma, error in case["rows"]:
            lines.append(f"| {count(n)} | {num(value, 5)} | {sci(sigma)} | {sci(error)} |")
        lines.append("")
    sigma_one = mc[1]["rows"][-1][2] * np.sqrt(mc[1]["rows"][-1][0])
    lines.append(f"Для области G из методички σ одной точки ≈ {num(sigma_one, 1)}, поэтому ошибка 10⁻² "
                 f"требует N ≈ (σ / 10⁻²)² ≈ {sci((sigma_one / 1e-2) ** 2, 1)} точек.")
    return "\n".join(lines) + "\n"


def style(ax):
    ax.grid(True, which="major", color="#e6e6e6")
    ax.set_axisbelow(True)


def plot_convergence(conv, panel, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    ax = axes[0]
    for row in conv:
        pts = np.array([(e, err) for _, e, _, err in row["points"] if err > 0])
        ax.loglog(pts[:, 0], pts[:, 1], "o-", ms=3.5, lw=1.6, color=COLORS[row["key"]],
                  label=f"{row['name']}, порядок {row['order']}")
    ax.set_xlabel("число вычислений f")
    ax.set_ylabel("|ошибка|")
    ax.set_title("∫₀² sin x / x dx: составные формулы", fontsize=11)
    ax.set_ylim(1e-16, 1e5)
    ax.legend(fontsize=8.5, loc="upper right")
    style(ax)
    ax = axes[1]
    data = {k: [(n, v) for n, *vals in panel for kk, v in zip(("own", "trap", "simp"), vals)
                if kk == k and v is not None] for k in ("own", "trap", "simp")}
    for key, label, color in (("trap", "Трапеции", COLORS["trap"]), ("simp", "Симпсон", COLORS["simp"]),
                              ("own", "Гаусс", COLORS["g4"])):
        pts = np.array(data[key])
        ax.semilogy(pts[:, 0], pts[:, 1], "o-", ms=6, lw=1.6, color=color, label=label)
    ax.set_xlabel("число узлов на всём отрезке")
    ax.set_ylabel("|ошибка|")
    ax.set_title("Одна формула на [0, 2]: Гаусс против Ньютона–Котеса", fontsize=11)
    ax.set_xticks(range(1, 10))
    ax.legend(fontsize=8.5, loc="lower left")
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_errors(ax, rows, eps, title, legend, label_x):
    for row in rows:
        pts = np.array([(e, err) for _, e, _, err in row["points"] if err > 0])
        ax.loglog(pts[:, 0], pts[:, 1], "o-", ms=3.5, lw=1.6, color=COLORS[row["key"]], label=row["name"])
        if row["hit"] is not None:
            ax.plot(row["hit"][1], row["hit"][3], "o", ms=9, mfc="none", mec=COLORS[row["key"]], mew=1.6)
    ax.axhline(eps, color="#141414", lw=1, ls="--")
    ax.text(label_x, eps * 1.6, f"ε = {sci(eps, 1)}", fontsize=9)
    ax.set_xlabel("число вычислений f")
    ax.set_ylabel("|ошибка|")
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8.5, loc=legend)
    style(ax)


def plot_singular(sing, path):
    eps, rows = sing
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150, gridspec_kw={"width_ratios": [1, 1.4]})
    x = np.linspace(1e-4, 1, 2000)
    axes[0].plot(x, p.cos_over_sqrt(x), color=COLORS["simp"], lw=1.8, label="cos x / √x")
    axes[0].plot(x, 1 / np.sqrt(x), color=GRAY, lw=1.4, ls="--", label="1/√x (интегрируется точно)")
    axes[0].plot(x, p.cos_over_sqrt_regular(x), color=COLORS["subtract"], lw=1.8, label="остаток (cos x − 1)/√x")
    axes[0].set_ylim(-0.6, 6)
    axes[0].set_xlabel("x")
    axes[0].set_title("Подынтегральная функция и вычитание особенности", fontsize=11)
    axes[0].legend(fontsize=8.5)
    style(axes[0])
    plot_errors(axes[1], rows, eps, "∫₀¹ cos x / √x dx: кружок — с этой точки ошибка < ε", "lower right", 1e3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_oscillating(osc, path):
    eps, rows = osc
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150, gridspec_kw={"width_ratios": [1, 1.4]})
    x = np.linspace(0, 1, 4000)
    axes[0].plot(x, p.oscillating(x), color=COLORS["simp"], lw=1)
    axes[0].plot(x, p.envelope(x), color=COLORS["filon"], lw=1.6, ls="--", label="±1/(1 + x)")
    axes[0].plot(x, -p.envelope(x), color=COLORS["filon"], lw=1.6, ls="--")
    axes[0].set_xlabel("x")
    axes[0].set_title("sin 100x / (1 + x): 16 периодов на [0, 1]", fontsize=11)
    axes[0].legend(fontsize=8.5, loc="upper right")
    style(axes[0])
    plot_errors(axes[1], rows, eps, "∫₀¹ sin 100x / (1 + x) dx: кружок — с этой точки ошибка < ε", "lower left", 2e4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_monte_carlo(mc, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    rng = np.random.default_rng(1)
    pts = rng.uniform([-3, -7], [1, 2], size=(3000, 2))
    inside = p.region_inside(pts[:, 0], pts[:, 1])
    ax = axes[0]
    ax.scatter(*pts[~inside].T, s=4, color="#cfcfcf", label="мимо области")
    ax.scatter(*pts[inside].T, s=4, color=COLORS["trap"], label="попали в G")
    xs = np.linspace(-3, 1, 200)
    ax.plot(xs, 2 * xs - 1, color="#141414", lw=1.2)
    ax.plot(xs, 2 - xs ** 2, color="#141414", lw=1.2)
    ax.set_xlim(-3, 1)
    ax.set_ylim(-7, 2)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Область G: 2x − 1 ≤ y ≤ 2 − x², 3000 случайных точек", fontsize=11)
    ax.legend(fontsize=8.5, loc="lower right", markerscale=3)
    ax = axes[1]
    for case in mc:
        color = COLORS[case["key"]]
        sizes = case["sizes"]
        ax.loglog(np.repeat(sizes, case["errors"].shape[1]), case["errors"].ravel(), ".", ms=2.5, color=color,
                  alpha=0.25)
        ax.loglog(sizes, case["errors"].mean(axis=1), "o-", ms=4, lw=1.8, color=color,
                  label=f"{case['name']}: средняя ошибка 30 запусков")
        ax.loglog(sizes, np.sqrt(2 / np.pi) * case["sigmas"].mean(axis=1), "--", lw=1.4, color=color,
                  label="ожидаемая ошибка σ₁·√(2/π)/√N")
    ax.set_xlabel("число точек N")
    ax.set_ylabel("|ошибка|")
    ax.set_title("Метод Монте-Карло: ошибка убывает как 1/√N", fontsize=11)
    ax.legend(fontsize=8.5, loc="lower left")
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    table, conv, panel = table_task(), convergence(), single_panel()
    sing, osc, mc = singular(), oscillating(), monte_carlo()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    text = markdown(table, conv, panel, sing, osc, mc)
    (HERE / "results" / "results.md").write_text(text, encoding="utf-8")
    plot_convergence(conv, panel, HERE / "figures" / "convergence.png")
    plot_singular(sing, HERE / "figures" / "singular.png")
    plot_oscillating(osc, HERE / "figures" / "oscillating.png")
    plot_monte_carlo(mc, HERE / "figures" / "monte_carlo.png")
    print(text)


if __name__ == "__main__":
    main()
