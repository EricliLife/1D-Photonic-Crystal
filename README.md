# Light Propagation in a 1D Photonic Crystal

一维光子晶体中的光辐射传播数值作业。程序用两层对称差分离散含非线性吸收或增益的方程，以固定点迭代推进时间层，每轮用复数三对角追赶法求解。

题给主算例采用常介电系数，求解器也接受逐节点系数。三组解析基准的观测收敛阶均接近二阶。主算例中，脉冲展宽，加权总强度从 5.0000 降至 4.9713。

![不同时刻的光强分布](results/profiles.png)

## 黑白二维曲线

- [空间剖面](results/profiles.png) 固定时间 $t=0,2.5,5,10$，横坐标为位置 $z$。
- [定点光强](results/intensity.png) 固定位置 $z=20,22,24$，横坐标为时间 $t$。前两幅图的纵坐标均为 $|A(t,z)|^2$。
- [加权总强度](results/total_intensity.png) 显示主算例的 $M(t)$，纵轴放大到总强度变化区间。
- [补充对照](results/comparison.png) 运行 `python compare_delta.py` 生成。只改变 $\delta$，比较吸收、无吸收和增益。

## 课堂讲解

运行 `python solve.py` 即可生成主算例的三张图。打开 [solve.py](solve.py)，先读 `solve`，遇到 `system.solve(F)` 再看上方的追赶法。配置、绘图和拓展验证集中在 [support.py](support.py)。

题目第 4 页给出 $\varepsilon=2.5,\delta=0.01,\beta=0.25$。本算例另取 $D=1,L_z=40,L_t=10$，空间分 400 段，时间分 500 步。因此 $h=0.1,\tau=0.02$。在 `support.py` 的 `Config` 中可以查看这些取值。

1. **第 1、4 页，初边值。** `y[j, l]` 表示 $A(t_j,z_l)$。每行是一个时刻，`1:-1` 只取内部节点。初始行取 $1/\cosh(z-L_z/2)$，两端按边界条件置零。
2. **第 2 页，对称差分。** `second_difference` 计算 $By_l=y_{l+1}-2y_l+y_{l-1}$。新旧两层各占一半，$1/h^2$ 已并入 $r$。
3. **第 3 页，简单迭代。** 旧层 $a$ 固定，初猜 $u=a$。每次用 $u$ 计算右端 $F(u)$，解出 $v$。记 $r=iD\tau/(2\varepsilon h^2)$，$c=i\beta\tau/2$，$g=\beta\delta\tau/(4\varepsilon)$。

$$
\begin{aligned}
F_l(u)&=a_l-r_l Ba_l-[c+g_l(|u_l|^2+|a_l|^2)](u_l+a_l),\\
r_l v_{l-1}+(1-2r_l)v_l+r_l v_{l+1}&=F_l(u).
\end{aligned}
$$

4. **追赶法。** 每行只含相邻三个未知数。先消去左下角的系数，再从右向左回代。固定网格上左端矩阵相同，所以消元系数只计算一次。
5. **第 3、5 页，停止判据。** 所有内部点都满足 $|v_l-u_l|<\xi|u_l|+\eta$ 时，将 $v$ 存入下一层。否则令 $u=v$，继续当前层的迭代。相对容差 $\xi=10^{-11}$，绝对容差 $\eta=10^{-13}$。
6. **读图。** 光强是 $|y_l^j|^2$，加权总强度为 $M_j=h\sum_l\varepsilon_l|y_l^j|^2$。将原方程乘以共轭场、取实部并积分，零边界下得到 $M'(t)=-2\beta\int_0^{L_z}\delta|A|^4\,dz$。本题 $\delta>0$，所以总强度下降。光强峰值还受脉冲展宽影响。

## 运行与复核

```sh
python -m pip install -r requirements.txt
python -X utf8 solve.py --verify
python -B -X utf8 audit_data.py
```

`solve.py --verify` 运行内置验证和默认主算例，写出复场、图表与诊断。`audit_data.py` 使用 SciPy 独立复算已保存的数值结果。快速检查可单独运行 `python -X utf8 solve.py --smoke`。

- 题目、项目目标和数值推导见 [题目说明](题目2.md)、[项目目标](PROJECT_GOALS.md)与[进展及审核报告](PROGRESS.md)。
- 数值结果包括[原始复场](results/field.npz)、[收敛表](results/convergence.csv)、[空间剖面](results/profiles.png)与[总强度图](results/total_intensity.png)。
- 2026-11-19 的历史审核记录保留当时的彩图哈希，见[数据审核摘要](results/EXPERIMENT_AUDIT.json)和[独立复算记录](results/audit_recompute.json)。
