"""同一初始条件下，比较吸收、无吸收和增益三种情况。"""

from pathlib import Path

from solve import Config, solve, total_intensity
from support import line_plot


def main():
    curves = []
    for delta in (0.01, 0, -0.01):
        solution = solve(Config(delta=delta))
        intensity = total_intensity(solution)
        curves.append((rf"$\delta={delta:g}$", intensity))
        print(f"delta={delta:g}, M(0)={intensity[0]:.8f}, M(10)={intensity[-1]:.8f}")

    output = Path("results")
    output.mkdir(exist_ok=True)
    line_plot(output / "comparison.png", solution.t, curves,
              "Интегральная интенсивность при разных значениях δ", "$t$", "$M(t)$")


if __name__ == "__main__":
    main()
