"""Independently verify the assignment's saved numerical results using SciPy."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BETA = 0.25


def read_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def second_difference(field):
    return np.diff(field, n=2, axis=-1)


def replay(length, end, intervals, steps, dispersion, epsilon, delta, initial):
    """LAPACK band solve on the equation multiplied by epsilon and tau."""
    h, tau = length / intervals, end / steps
    z = np.linspace(0, length, intervals + 1)
    eps = np.broadcast_to(epsilon, z.shape)[1:-1]
    loss = np.broadcast_to(delta, z.shape)[1:-1]
    spatial = 0.5j * dispersion * tau / h**2
    band = np.zeros((3, intervals - 1), dtype=complex)
    band[0, 1:] = spatial
    band[1] = eps - 2 * spatial
    band[2, :-1] = spatial
    field = np.zeros((steps + 1, intervals + 1), dtype=complex)
    field[0, 1:-1] = initial(z[1:-1])
    iterations = np.zeros(steps, dtype=int)
    for step in range(steps):
        old = field[step, 1:-1]
        base = eps * old - spatial * second_difference(field[step])
        estimate = old
        for count in range(1, 101):
            reaction = BETA * (0.5j * eps + 0.25 * loss * (abs(estimate)**2 + abs(old)**2))
            candidate = solve_banded((1, 1), band, base - tau * reaction * (estimate + old))
            if np.all(abs(candidate - estimate) < 1e-11 * abs(estimate) + 1e-13):
                field[step + 1, 1:-1] = candidate
                iterations[step] = count
                break
            estimate = candidate
        else:
            raise AssertionError("Independent iteration failed at step {}".format(step + 1))
    return field, iterations


def diagnostics(field, h, tau, dispersion, epsilon, delta):
    intensity = h * np.sum(epsilon * abs(field)**2, axis=1)
    midpoint = 0.5 * (field[1:] + field[:-1])
    amplitude = midpoint[:, 1:-1]
    pair_power = abs(field[1:, 1:-1])**2 + abs(field[:-1, 1:-1])**2
    eps = np.broadcast_to(epsilon, field.shape[1:])[1:-1]
    loss = np.broadcast_to(delta, field.shape[1:])[1:-1]
    residual = (
        np.diff(field[:, 1:-1], axis=0)
        + tau * (1j * dispersion * second_difference(midpoint) / (eps * h**2)
                 + 1j * BETA * amplitude + 0.5 * BETA * loss * pair_power * amplitude / eps)
    )
    defect = np.diff(intensity) + BETA * tau * h * np.sum(
        loss * pair_power * abs(amplitude)**2, axis=1
    )
    return intensity, np.max(abs(residual), axis=1), defect


def check_main():
    summary = read_json("summary.json")
    assert summary["config"] == {
        "length": 40, "final_time": 10, "dispersion": 1, "beta": BETA,
        "epsilon": 2.5, "delta": 0.01, "space_intervals": 400, "time_steps": 500,
        "rtol": 1e-11, "atol": 1e-13, "max_iterations": 100,
    }
    assert summary["h"] == 0.1 and summary["tau"] == 0.02 and summary["retry_history"] == []
    with np.load(str(RESULTS / "field.npz"), allow_pickle=False) as data:
        for name, reference in (
            ("z", np.linspace(0, 40, 401)),
            ("t", np.linspace(0, 10, 501)),
            ("epsilon", np.full(401, 2.5)),
            ("delta", np.full(401, 0.01)),
        ):
            np.testing.assert_array_equal(data[name], reference)
        field = data["field"]
        recovery, counts = replay(40, 10, 400, 500, 1, 2.5, 0.01,
                                  lambda z: 1 / np.cosh(z - 20))
        np.testing.assert_allclose(field, recovery, rtol=0, atol=2e-12)
        np.testing.assert_array_equal(data["iterations"], counts)
        np.testing.assert_array_equal(field[:, [0, -1]], 0)
        m, residual, defect = diagnostics(field, 0.1, 0.02, 1, 2.5, 0.01)
        np.testing.assert_allclose(data["total_intensity"], m, atol=2e-14, rtol=0)
        np.testing.assert_allclose(data["scaled_residual"], residual, atol=2e-15, rtol=0)
        assert np.max(abs(residual)) < 1e-11
        assert np.max(abs(defect)) / m[0] < 1e-10
        assert np.all(np.diff(m) < 0)
        computed = {
            "max_boundary_amplitude": 0.0,
            "initial_total_intensity": m[0],
            "final_total_intensity": m[-1],
            "relative_total_intensity_change": m[-1] / m[0] - 1,
            "max_relative_step_increase": np.max(np.diff(m)) / m[0],
            "max_relative_balance_defect": np.max(abs(defect)) / m[0],
            "initial_peak_intensity": np.max(abs(field[0])**2),
            "final_peak_intensity": np.max(abs(field[-1])**2),
            "max_scaled_residual": np.max(residual),
            "min_iterations": int(np.min(counts)),
            "max_iterations": int(np.max(counts)),
            "mean_iterations": np.mean(counts),
        }
        assert list(field.shape) == summary["shape"] == [501, 401]
        for key, value in computed.items():
            np.testing.assert_allclose(summary[key], value, rtol=0, atol=2e-14, err_msg=key)
        computed["max_field_difference_from_banded_replay"] = np.max(abs(field - recovery))
        power = abs(field)**2
        center = np.sum(data["z"] * power, axis=1) / np.sum(power, axis=1)
        width = np.sqrt(
            np.sum((data["z"] - center[:, None])**2 * power, axis=1)
            / np.sum(power, axis=1)
        )
        assert np.all(np.diff(width) > 0)
        computed["intensity_rms_width_initial"] = width[0]
        computed["intensity_rms_width_final"] = width[-1]
        return computed


def check_convergence():
    with (RESULTS / "convergence.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    errors = {}
    for study, meshes in (
        ("linear_space", [(intervals, 1024) for intervals in (20, 40, 80, 160)]),
        ("linear_time", [(64, steps) for steps in (10, 20, 40, 80)]),
        ("nonlinear_time", [(64, steps) for steps in (10, 20, 40, 80)]),
    ):
        selected = [row for row in rows if row["study"] == study]
        assert len(selected) == 4 and len(rows) == 12
        previous_error = None
        errors[study] = []
        for row, (intervals, steps) in zip(selected, meshes):
            assert (int(row["space_intervals"]), int(row["time_steps"])) == (intervals, steps)
            h, tau = np.pi / intervals, 1.6 / steps
            np.testing.assert_allclose([float(row["h"]), float(row["tau"])], [h, tau])
            mode = np.sin(2 * np.arange(1, intervals) * h)
            eigenvalue = 4 * (np.sin(h) / h)**2
            if study == "nonlinear_time":
                replayed, _ = replay(np.pi, 1.6, intervals, steps, 0, 2.5, 0.7,
                                     lambda z: np.sin(2 * z))
                numerical = replayed[-1, 1:-1]
                exact = mode * np.exp(-0.4j) / np.sqrt(1 + 0.224 * mode**2)
            else:
                phase = (0.4 * eigenvalue - 0.25) * tau / 2
                numerical = mode * ((1 + 1j * phase) / (1 - 1j * phase))**steps
                continuous = 4 if study == "linear_space" else eigenvalue
                exact = mode * np.exp(1.6j * (0.4 * continuous - 0.25))
            error = np.linalg.norm(numerical - exact) / np.linalg.norm(exact)
            np.testing.assert_allclose(float(row["relative_l2_error"]), error,
                                       atol=2e-12, rtol=0)
            if previous_error is None:
                assert row["order"] == ""
            else:
                np.testing.assert_allclose(float(row["order"]), np.log2(previous_error / error),
                                           atol=1e-6, rtol=0)
            previous_error = error
            errors[study].append(error)
    return errors


def check_variable_and_smoke():
    persisted = read_json("checks.json")
    eps = 2.5 + 0.4 * np.cos(2 * np.pi * np.linspace(0, 10, 81) / 10)
    computed = {}
    for case, delta in (("conservation", 0), ("absorption", 0.1), ("gain", -0.1)):
        field, _ = replay(10, 1, 80, 50, 1, eps, delta,
                          lambda z: np.sin(np.pi * z / 10) * np.exp(0.8j * z))
        m, residual, defect = diagnostics(field, 0.125, 0.02, 1, eps, delta)
        normalized = m / m[0] - 1
        if delta:
            assert np.all(delta * np.diff(m) < 0)
        else:
            assert np.max(abs(normalized)) < 1e-10
        computed[case] = {
            "relative_final_change": normalized[-1],
            "max_relative_drift": np.max(abs(normalized)),
            "max_relative_balance_defect": np.max(abs(defect)) / m[0],
            "max_scaled_residual": np.max(residual),
        }
        for key, value in computed[case].items():
            np.testing.assert_allclose(persisted[case][key], value, atol=2e-12, rtol=0)
    if (RESULTS / "_smoke.json").is_file():
        field, _ = replay(10, 0.4, 40, 8, 1, 2.5, 0.01, lambda z: 1 / np.cosh(z - 5))
        m, residual, _ = diagnostics(field, 0.25, 0.05, 1, 2.5, 0.01)
        smoke = read_json("_smoke.json")
        assert smoke["shape"] == list(field.shape)
        np.testing.assert_allclose(
            [smoke["total_intensity_initial"], smoke["total_intensity_final"], smoke["max_scaled_residual"]],
            [m[0], m[-1], np.max(residual)], atol=2e-12, rtol=0
        )
    return computed


if __name__ == "__main__":
    files = ("field.npz", "summary.json", "convergence.csv", "checks.json",
             "intensity.png", "profiles.png", "total_intensity.png")
    result = {
        "main_case": check_main(),
        "convergence_errors": check_convergence(),
        "variable_epsilon": check_variable_and_smoke(),
        "result_sha256": {name: hashlib.sha256((RESULTS / name).read_bytes()).hexdigest()
                          for name in files},
    }
    print(json.dumps({"verdict": "pass", **result}, indent=2, allow_nan=False))
