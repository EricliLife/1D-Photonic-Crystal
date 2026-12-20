"""Reproduce report tables 2 and 3 plus the fixed-grid controls.
Run python -B verify_report.py PATH_TO_PROJECT > verification.json.
No project files are modified. NumPy and the project's solve.py are required.
"""
import json
import sys
from pathlib import Path
import numpy as np

def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))

def reference(n, steps):
    # Odd extension enforces zero endpoints and realizes sine propagation via FFT.
    z = np.linspace(0., 40., n+1)
    u = np.zeros(2*n, complex)
    u[1:n] = 1 / np.cosh(z[1:-1] - 20)
    dt = 10. / steps
    k = np.fft.fftfreq(2*n, d=40./n) * (2*np.pi)
    phase = np.exp(1j * dt * (k**2 / 2.5 - .25))
    half = dt * .25 * .01 / 2.5
    for _ in range(steps):
        u[1:n] /= np.sqrt(1 + half * np.abs(u[1:n])**2)
        u[n+1:] = -u[n-1:0:-1]
        u = np.fft.ifft(np.fft.fft(u) * phase)
        u[[0,n]] = 0.
        u[1:n] /= np.sqrt(1 + half * np.abs(u[1:n])**2)
    return u[:n+1].copy()

def measures(y):
    intensity = abs(y)**2
    z = np.linspace(0., 40., len(y))
    mean = np.average(z, weights=intensity)
    return dict(M=float(2.5 * 40/(len(y)-1)*intensity.sum()),
                peak=float(intensity.max()), center=float(intensity[len(y)//2]),
                peak_z=float(z[intensity.argmax()]),
                width=float(np.sqrt(np.average((z-mean)**2, weights=intensity))))

def check(project):
    sys.path.insert(0, str(project.resolve()))
    from solve import Config, solve, verify
    result = {}
    tests, _ = verify()
    for name in sorted(set(row["study"] for row in tests)):
        rows = [r for r in tests if r["study"] == name]
        orders = [r["order"] for r in rows[1:]]
        result[name] = [rows[0]["relative_l2_error"], rows[-1]["relative_l2_error"],
                        min(orders), max(orders)]
    ref = reference(1600,4000)
    result["reference"] = measures(ref)
    result["ref_relative_difference_801_nodes"] = relative(reference(800,2000),ref[::2])
    result["ref_relative_difference_1601_nodes_finer"] = relative(ref,reference(3200,8000)[::2])
    grid = []
    for n in [400, 800, 1600, 3200]:
        steps = 5*n//4
        print("Computing", n, steps, file=sys.stderr, flush=True)
        sol = solve(Config(space_intervals=n, time_steps=steps))
        row = dict(N=n, steps=steps, **measures(sol.field[-1]))
        row["error_percent"] = 100*relative(sol.field[-1,::n//400],ref[::4])
        if grid:
            row["reduction"] = grid[-1]["error_percent"]/row["error_percent"]
            row["order"] = float(np.log2(row["reduction"]))
        grid.append(row)
        if n == 400:
            with np.load(project/"results"/"field.npz",allow_pickle=False) as data:
                a = data["field"]
                result["saved_field_max_difference"] = float(np.max(abs(a-sol.field)))
                result["iterations"] = np.unique(data["iterations"]).tolist()
                result["boundary"] = float(np.max(abs(a[:,[0,-1]])))
                result["mirror_difference"] = float(np.max(abs(a-a[:,::-1])))
                result["profiles"] = {str(j/50):measures(a[j]) for j in (0,125,250,500)}
                result["width_ratio"] = row["width"]/measures(a[0])["width"]
                result["peak_drop_percent"] = 100*(1-row["peak"])
                result["loss_percent"] = 100*(1-row["M"]/5)
                for pos in [20,22,24]:
                    trace = abs(a[:,pos*10])**2
                    result["trace_"+str(pos)] = dict(max_t=float(data["t"][trace.argmax()]),
                        peak=float(trace.max()), end=float(trace[-1]), rises=int((np.diff(trace)>0).sum()))
                mid = (a[1:]+a[:-1])/2
                p = (abs(a[1:])**2+abs(a[:-1])**2)/2
                rhs = (.4j*np.diff(mid,n=2,axis=1)/.01 +
                       ((.25j+.001*p)*mid)[:,1:-1])
                res = np.diff(a[:,1:-1], axis=0) + .02*rhs
                total = .25*np.sum(abs(a)**2,axis=1)
                loss = 2*.25*.01*.02*.1*np.sum(p*abs(mid)**2,axis=1)
                result["rearranged_residual_max"] = float(np.max(abs(res)))
                result["balance_defect_relative_max"] = float(np.max(abs(np.diff(total)+loss))/total[0])
                result["total_max_step"] = float(np.max(np.diff(total)))
        del sol
    result["grid"] = grid
    for delta in (0., -.01):
        sol = solve(Config(delta=delta))
        m = .25*np.sum(abs(sol.field)**2,axis=1)
        result["delta_"+str(delta)] = dict(**measures(sol.field[-1]),
            min_change=float(np.min(np.diff(m))), max_change=float(np.max(np.diff(m))),
            max_drift=float(np.max(abs(m-5))))
    return result

if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
    print(json.dumps(check(folder), indent=2, allow_nan=False))
