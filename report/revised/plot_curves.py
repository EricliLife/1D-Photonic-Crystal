"""Redraw Figure 1 from results/field.npz and the two control simulations."""
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, MultipleLocator


def draw(project):
    sys.path.insert(0, str(project.resolve()))
    from solve import Config, solve, total_intensity

    with np.load(project / "results" / "field.npz", allow_pickle=False) as data:
        t, z = data["t"], data["z"]
        intensity = np.abs(data["field"]) ** 2
        total = data["total_intensity"]
        if not (np.allclose(data["epsilon"], 2.5) and np.allclose(data["delta"], 0.01)
                and np.allclose(z, np.linspace(0, 40, 401))
                and np.allclose(t, np.linspace(0, 10, 501))):
            raise ValueError("Figure 1 requires the default main case.")

    fig = Figure(figsize=(9.2, 6.05), facecolor="white")
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.093, bottom=.088, right=.97, top=.962, hspace=.37, wspace=.32)
    a, b, c, d = axes.flat
    styles = ["-", "--", "-.", ":"]
    for i, ax in enumerate(axes.flat):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=10, length=3, pad=3)
        ax.set_xlabel("$z$" if i == 0 else "$t$", fontsize=12, labelpad=2)
        ax.set_ylabel(r"$|A|^2$" if i < 2 else "$M(t)$", fontsize=12, labelpad=4)
        ax.set_xlim((0, 40) if i == 0 else (0, 10))
        ax.xaxis.set_major_locator(MultipleLocator(10 if i == 0 else 2))
        ax.text(0, 1.029, f"({chr(97+i)})", transform=ax.transAxes, fontsize=11)
        if i < 2:
            ax.set_ylim(0, 1.045)
            ax.yaxis.set_major_locator(MultipleLocator(.2))
        else:
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    for j, style in zip([0, 125, 250, 500], styles):
        a.plot(z, intensity[j], style, color="black", lw=1.45, label=rf"$t={t[j]:g}$")
    for k, style in zip([200, 220, 240], styles):
        b.plot(t, intensity[:, k], style, color="black", lw=1.45, label=rf"$z={z[k]:g}$")
    c.plot(t, total, color="black", lw=1.55)
    c.set_ylim(4.969, 5.001)
    c.set_yticks([4.97, 4.98, 4.99, 5.00])

    # Reserve a strip above the maximum in (d) so its legend belongs to this panel.
    d.set_ylim(4.967, 5.045)
    d.set_yticks([4.97, 4.98, 4.99, 5., 5.01, 5.02, 5.03])
    for delta, style in zip([.01, 0., -.01], styles):
        values = total if delta == .01 else total_intensity(solve(Config(delta=delta)))
        d.plot(t, values, style, color="black", lw=1.45, label=rf"$\delta={delta:g}$")
        print(f"delta={delta:g}  M(10)={values[-1]:.8f}")
    for ax in [a, b]:
        ax.legend(loc="upper right", frameon=False, fontsize=10, handlelength=2.45,
                  borderaxespad=0.2, handletextpad=.5, labelspacing=.45)
    d.legend(loc="upper center", ncol=3, frameon=False, fontsize=9, handlelength=2.2,
             borderaxespad=.16, columnspacing=.95, handletextpad=.4)
    fig.savefig(Path(__file__).with_name("curves.png"), dpi=300)


if __name__ == "__main__":
    draw(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2])
