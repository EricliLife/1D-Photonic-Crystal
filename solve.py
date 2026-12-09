"""题目 2：对称差分、简单迭代和追赶法。运行 python solve.py 生成三张图。"""

import numpy as np

import support
from support import Config, ConvergenceError, Solution, balance_defect, total_intensity
from support import coefficient, sine_initial, summarize, write_json, write_plots, write_solution, write_verification


def second_difference(y):
    # B y_l = y_{l+1} - 2 y_l + y_{l-1}，系数 r 已包含 1/h²。
    return y[2:] - 2 * y[1:-1] + y[:-2]


class Tridiagonal:
    """追赶法。左端矩阵固定，消元系数只需算一次。"""

    def __init__(self, lower, diagonal, upper):
        self.upper = upper.copy()
        self.pivots = diagonal.copy()
        self.multipliers = np.empty_like(lower)
        for i in range(1, len(diagonal)):
            # 第 i 行减去前一行的 m 倍，消去下对角元素。
            m = lower[i - 1] / self.pivots[i - 1]
            self.multipliers[i - 1] = m
            self.pivots[i] -= m * upper[i - 1]

    def solve(self, rhs):
        # 正向消元更新右端，再从最后一个未知量向前回代。
        v = rhs.copy()
        for i, m in enumerate(self.multipliers, 1):
            v[i] -= m * v[i - 1]
        v[-1] /= self.pivots[-1]
        for i in range(len(v) - 2, -1, -1):
            v[i] = (v[i] - self.upper[i] * v[i + 1]) / self.pivots[i]
        return v


def right_hand_side(base, a, u, c, g):
    # F_l(u) 中的相位项与非线性项都取自同一次近似。
    return base - (c + g * (abs(u)**2 + abs(a)**2)) * (u + a)


def solve(config, initial=None):
    # 第 1、4 页。y[j, l] ≈ A(t_j, z_l)，首尾两列始终为零。
    z = np.linspace(0, config.length, config.space_intervals + 1)
    t = np.linspace(0, config.final_time, config.time_steps + 1)
    h = config.length / config.space_intervals
    tau = config.final_time / config.time_steps
    epsilon = coefficient(config.epsilon, len(z), "epsilon")
    delta = coefficient(config.delta, len(z), "delta")
    if np.any(epsilon <= 0):
        raise ValueError("epsilon must be positive")

    y = np.zeros((len(t), len(z)), dtype=complex)
    if initial is None:
        with np.errstate(over="ignore"):
            y[0, 1:-1] = 1 / np.cosh(z[1:-1] - config.length / 2)
    else:
        y[0] = support.check_initial(initial, z)

    # 第 2、3 页。方程乘 τ，左端为 r_l v_{l-1} + (1-2r_l) v_l + r_l v_{l+1}。
    eps = epsilon[1:-1]
    r = 1j * tau * config.dispersion / (2 * eps * h**2)
    c = 0.5j * tau * config.beta
    g = tau * config.beta * delta[1:-1] / (4 * eps)
    system = Tridiagonal(r[1:], 1 - 2 * r, r[:-1])

    # 第 5 页。外层 j 推进时间，内层 s 只更新同一个新时间层。
    iterations = np.empty(config.time_steps, dtype=int)
    residuals = np.empty(config.time_steps)
    for j in range(config.time_steps):
        a = y[j, 1:-1]                       # 已知的旧层
        base = a - r * second_difference(y[j])
        u = a                               # 初始近似 u^(0) = a
        for s in range(config.max_iterations):
            # 第 3 页。右端用第 s 次近似 u，求出第 s+1 次近似 v。
            with np.errstate(over="ignore", invalid="ignore"):
                F = right_hand_side(base, a, u, c, g)
                v = system.solve(F)
            if not np.all(np.isfinite(v)):
                raise ConvergenceError(f"non-finite iterate at step {j + 1}")

            # 所有内部节点都满足 |v-u| < ξ|u| + η 后才接受新层。
            if np.all(abs(v - u) < config.rtol * abs(u) + config.atol):
                y[j + 1, 1:-1] = v
                iterations[j] = s + 1
                break
            u = v
        else:
            raise ConvergenceError(f"iteration limit at step {j + 1}, dt={tau:.6g}")

        # 将新层代回第 2 页原差分式，检查左右两边的最大差值。
        left = v + r * second_difference(y[j + 1])
        right = right_hand_side(base, a, v, c, g)
        residuals[j] = np.max(abs(left - right))

    return Solution(z, t, epsilon, delta, y, iterations, residuals)


def run_main_case(config):
    return support.run_main_case(solve, config)


def smoke_check(output):
    return support.smoke_check(solve, output)


def convergence_study(name, config, mesh, refine_space=False, nonlinear=False):
    return support.convergence_study(solve, name, config, mesh, refine_space, nonlinear)


def verify():
    return support.verify(solve)


def main():
    support.main(solve)


if __name__ == "__main__":
    main()
