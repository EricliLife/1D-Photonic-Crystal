"""Solve the one-dimensional optical propagation assignment."""

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


@dataclass(frozen=True)
class Config:
    length: float = 40.0
    final_time: float = 10.0
    dispersion: float = 1.0
    beta: float = 0.25
    epsilon: object = 2.5
    delta: object = 0.01
    space_intervals: int = 400
    time_steps: int = 500
    rtol: float = 1e-11
    atol: float = 1e-13
    max_iterations: int = 100

    def __post_init__(self):
        for name in ("length", "final_time", "dispersion", "beta", "rtol", "atol"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("{} must be a real number".format(name))
            if not math.isfinite(value):
                raise ValueError("{} must be finite".format(name))
        if self.length <= 0 or self.final_time <= 0 or self.beta <= 0:
            raise ValueError("length, final_time and beta must be positive")
        if self.rtol < 0 or self.atol <= 0:
            raise ValueError("rtol must be nonnegative and atol must be positive")
        for name, minimum in (("space_intervals", 2), ("time_steps", 1),
                              ("max_iterations", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError("{} must be an integer >= {}".format(name, minimum))


@dataclass
class Solution:
    z: np.ndarray
    t: np.ndarray
    epsilon: np.ndarray
    delta: np.ndarray
    field: np.ndarray
    iterations: np.ndarray
    scaled_residual: np.ndarray


class ConvergenceError(RuntimeError):
    """The requested time grid failed to converge."""


def coefficient(values, node_count, name):
    values = np.asarray(values)
    if values.dtype.kind not in "fiu":
        raise ValueError("{} values must be real numbers".format(name))
    values = values.astype(float)
    if values.ndim == 0:
        values = np.full(node_count, values.item())
    if values.shape != (node_count,) or not np.all(np.isfinite(values)):
        raise ValueError("{} requires one finite value per node or a scalar".format(name))
    return values


def check_initial(initial, z):
    initial = np.asarray(initial, dtype=complex)
    if initial.shape != z.shape or not np.all(np.isfinite(initial)):
        raise ValueError("initial field requires one finite value per node")
    if initial[0] != 0 or initial[-1] != 0:
        raise ValueError("custom initial field must vanish at both endpoints")
    return initial


def total_intensity(solution):
    h = solution.z[1] - solution.z[0]
    return h * np.sum(solution.epsilon * np.abs(solution.field)**2, axis=1)


def balance_defect(solution, beta):
    h = solution.z[1] - solution.z[0]
    tau = solution.t[1] - solution.t[0]
    old, new = solution.field[:-1, 1:-1], solution.field[1:, 1:-1]
    loss = (beta * tau * h / 4) * np.sum(
        solution.delta[1:-1] * (np.abs(old)**2 + np.abs(new)**2)
        * np.abs(old + new)**2, axis=1)
    return np.diff(total_intensity(solution)) + loss


def sine_initial(config, mode):
    z = np.linspace(0, config.length, config.space_intervals + 1)
    initial = np.sin(mode * np.pi * z / config.length)
    initial[[0, -1]] = 0
    return initial


def convergence_study(solve, name, config, mesh, refine_space=False, nonlinear=False):
    rows = []
    previous_error = None
    for count in mesh:
        parameter = "space_intervals" if refine_space else "time_steps"
        current = replace(config, **{parameter: count})
        h = current.length / current.space_intervals
        tau = current.final_time / current.time_steps
        initial = sine_initial(current, mode=2)
        if nonlinear:
            gamma = current.beta * current.delta / current.epsilon
            exact = (initial * np.exp(-1j * current.beta * current.final_time)
                     / np.sqrt(1 + 2 * gamma * np.abs(initial)**2 * current.final_time))
        else:
            wave_number = 2 * np.pi / current.length
            eigenvalue = (wave_number**2 if refine_space else
                          4 * (np.sin(wave_number * h / 2) / h)**2)
            omega = current.dispersion * eigenvalue / current.epsilon - current.beta
            exact = initial * np.exp(1j * omega * current.final_time)
        solution = solve(current, initial)
        error = float(np.linalg.norm(solution.field[-1] - exact) / np.linalg.norm(exact))
        order = None if previous_error is None else math.log2(previous_error / error)
        if order is not None and not 1.85 <= order <= 2.15:
            raise RuntimeError("{} order outside tolerance: {:.6f}".format(name, order))
        rows.append({"study": name, "space_intervals": current.space_intervals,
                     "time_steps": current.time_steps, "h": h, "tau": tau,
                     "relative_l2_error": error, "order": order})
        previous_error = error
    return rows


def verify(solve):
    linear = Config(length=math.pi, final_time=1.6, delta=0,
                    space_intervals=64, time_steps=1024)
    rows = convergence_study(solve, "linear_space", linear, (20, 40, 80, 160),
                             refine_space=True)
    rows += convergence_study(solve, "linear_time", linear, (10, 20, 40, 80))
    local_absorption = replace(linear, dispersion=0, delta=0.7)
    rows += convergence_study(solve, "nonlinear_time", local_absorption, (10, 20, 40, 80),
                              nonlinear=True)

    z = np.linspace(0, 10, 81)
    epsilon = 2.5 + 0.4 * np.cos(2 * np.pi * z / 10)
    coefficient_case = Config(length=10, final_time=1, epsilon=epsilon,
                              space_intervals=80, time_steps=50)
    initial = sine_initial(coefficient_case, mode=1) * np.exp(0.8j * z)
    checks = {}
    for name, delta in (("conservation", 0), ("absorption", 0.1), ("gain", -0.1)):
        config = replace(coefficient_case, delta=delta)
        solution = solve(config, initial)
        intensity = total_intensity(solution)
        increments = np.diff(intensity) / intensity[0]
        drift = float(np.max(np.abs(intensity / intensity[0] - 1)))
        defect = float(np.max(np.abs(balance_defect(solution, config.beta))) / intensity[0])
        direction_ok = (drift < 1e-10 if delta == 0 else
                        np.all(increments * delta < 0))
        max_residual = float(np.max(solution.scaled_residual))
        if (not direction_ok or not defect < 1e-10 or not max_residual < 1e-11
                or np.any(solution.field[:, [0, -1]] != 0)):
            raise RuntimeError("{} balance, residual or boundary check failed".format(name))
        checks[name] = {
            "relative_final_change": float(intensity[-1] / intensity[0] - 1),
            "max_relative_drift": drift,
            "max_relative_balance_defect": defect,
            "max_scaled_residual": max_residual,
        }
    return rows, checks


def write_verification(output, rows, checks):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "convergence.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "checks.json", checks)


def smoke_check(solve, output):
    config = Config(length=10, final_time=0.4, space_intervals=40, time_steps=8)
    solution = solve(config)
    intensity = total_intensity(solution)
    max_residual = float(np.max(solution.scaled_residual))
    if (solution.field.shape != (9, 41) or np.any(solution.field[:, [0, -1]] != 0)
            or np.any(np.diff(intensity) >= 0) or not max_residual < 1e-11):
        raise RuntimeError("smoke check failed")
    write_json(output / "_smoke.json", {
        "shape": list(solution.field.shape),
        "total_intensity_initial": float(intensity[0]),
        "total_intensity_final": float(intensity[-1]),
        "max_scaled_residual": max_residual,
    })


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_main_case(solve, config):
    retry_history = []
    for attempt in range(4):
        try:
            return config, solve(config), retry_history
        except ConvergenceError as error:
            if attempt == 3:
                raise
            retry_history.append({"time_steps": config.time_steps, "reason": str(error)})
            config = replace(config, time_steps=2 * config.time_steps)
            print("{}; retrying with {} time steps".format(error, config.time_steps),
                  file=sys.stderr)


def summarize(config, solution, intensity, retries):
    initial_intensity = float(intensity[0])
    if initial_intensity > 0:
        relative_change = float(intensity[-1] / initial_intensity - 1)
        max_step_increase = float(np.max(np.diff(intensity)) / initial_intensity)
        relative_defect = float(
            np.max(np.abs(balance_defect(solution, config.beta))) / initial_intensity
        )
    else:
        relative_change = max_step_increase = relative_defect = None
    peak = np.max(np.abs(solution.field)**2, axis=1)
    return {
        "config": asdict(config),
        "h": config.length / config.space_intervals,
        "tau": config.final_time / config.time_steps,
        "shape": list(solution.field.shape),
        "max_boundary_amplitude": float(np.max(np.abs(solution.field[:, [0, -1]]))),
        "initial_total_intensity": initial_intensity,
        "final_total_intensity": float(intensity[-1]),
        "relative_total_intensity_change": relative_change,
        "max_relative_step_increase": max_step_increase,
        "max_relative_balance_defect": relative_defect,
        "initial_peak_intensity": float(peak[0]),
        "final_peak_intensity": float(peak[-1]),
        "max_scaled_residual": float(np.max(solution.scaled_residual)),
        "min_iterations": int(np.min(solution.iterations)),
        "max_iterations": int(np.max(solution.iterations)),
        "mean_iterations": float(np.mean(solution.iterations)),
        "retry_history": retries,
    }


def line_plot(path, x, curves, title, xlabel, ylabel, *, start_at_zero=False):
    """用实线、虚线、点划线和点线区分曲线，适合黑白打印。"""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 4.8), facecolor="white")
    ax = fig.subplots()
    styles = ["-", "--", "-.", ":"]
    for style, (label, values) in zip(styles, curves):
        ax.plot(x, values, color="black", linestyle=style, linewidth=1.7, label=label)

    ax.set_title(title, fontsize=15, pad=14)
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_xlim(x[0], x[-1])
    if start_at_zero:
        ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=11, length=5)
    ax.ticklabel_format(useOffset=False, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if len(curves) > 1:
        ax.legend(frameon=False, fontsize=12, handlelength=3.5)
    fig.tight_layout(pad=1.3)
    fig.savefig(path, dpi=240)


def write_plots(output, solution, intensity):
    z, t = solution.z, solution.t
    power = np.abs(solution.field)**2

    # 固定时间，沿空间方向取一行。
    times = sorted({int(np.argmin(abs(t - f * t[-1]))) for f in (0, 0.25, 0.5, 1)})
    profiles = [(f"$t={t[j]:.6g}$", power[j, :]) for j in times]
    line_plot(output / "profiles.png", z, profiles,
              "Распределение интенсивности в разные моменты времени",
              "$z$", "$|A(t,z)|^2$", start_at_zero=True)

    # 固定位置，沿时间方向取一列。默认网格取 z = 20, 22, 24。
    positions = sorted({int(np.argmin(abs(z - f * z[-1]))) for f in (0.5, 0.55, 0.6)})
    traces = [(f"$z={z[l]:.6g}$", power[:, l]) for l in positions]
    line_plot(output / "intensity.png", t, traces,
              "Интенсивность в фиксированных точках",
              "$t$", "$|A(t,z)|^2$", start_at_zero=True)

    line_plot(output / "total_intensity.png", t, [(None, intensity)],
              "Изменение интегральной интенсивности", "$t$", "$M(t)$")


def write_solution(output, solution, intensity, summary):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".staging-", dir=str(output.resolve())) as folder:
        staging = Path(folder)
        if os.environ.get("MPLCONFIGDIR"):
            write_plots(staging, solution, intensity)
        else:
            with TemporaryDirectory(prefix="photon-mpl-", dir=folder) as cache:
                os.environ["MPLCONFIGDIR"] = cache
                try:
                    write_plots(staging, solution, intensity)
                finally:
                    del os.environ["MPLCONFIGDIR"]
        np.savez_compressed(str(staging / "field.npz"), z=solution.z, t=solution.t,
                            epsilon=solution.epsilon, delta=solution.delta, field=solution.field,
                            iterations=solution.iterations, scaled_residual=solution.scaled_residual,
                            total_intensity=intensity)
        write_json(staging / "summary.json", summary)
        for name in ("intensity.png", "profiles.png", "total_intensity.png",
                     "field.npz", "summary.json"):
            (staging / name).replace(output / name)


def main(solve):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="run a small solver check")
    modes.add_argument("--verify", action="store_true", help="run checks and the main case")
    modes.add_argument("--verify-only", action="store_true", help="run checks only")
    parser.add_argument("--config", type=Path, help="JSON overrides for the main case")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.config is not None and (args.smoke or args.verify_only):
        parser.error("--config applies to the main case")

    if args.smoke:
        smoke_check(solve, args.output)
        return

    if args.verify or args.verify_only:
        rows, checks = verify(solve)
        write_verification(args.output, rows, checks)
        print("Verification passed")
        if args.verify_only:
            return

    try:
        overrides = ({} if args.config is None else
                     json.loads(args.config.read_text(encoding="utf-8-sig")))
        if not isinstance(overrides, dict):
            raise ValueError("config must be a JSON object")
        config, solution, retries = run_main_case(solve, Config(**overrides))
    except (ValueError, TypeError, OSError, ConvergenceError) as error:
        parser.exit(1, "Main case failed: {}\n".format(error))

    intensity = total_intensity(solution)
    summary = summarize(config, solution, intensity, retries)
    if args.config is None and (
            not summary["initial_total_intensity"] > 0
            or summary["max_boundary_amplitude"] != 0
            or summary["max_relative_step_increase"] > 0
            or not summary["max_relative_balance_defect"] < 1e-10
            or not summary["max_scaled_residual"] < 1e-11):
        parser.exit(1, "Default case failed the boundary, balance or residual check\n")
    write_solution(args.output, solution, intensity, summary)
    print("Completed {} time steps on {} spatial intervals. Results: {}"
          .format(config.time_steps, config.space_intervals, args.output))
