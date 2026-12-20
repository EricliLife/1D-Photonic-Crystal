# 一维光子晶体中光辐射传播的数值研究

[修订版 PDF](一维光子晶体数学报告-修订版.pdf) · [Overleaf 源文件](Overleaf.zip) · [原版 PDF](../一维光子晶体数学报告.pdf)

本版补充了非线性吸收系数的定义、参数来源和常系数假设。图 1(d) 的图例已移入图内。第 4 节增加了有无吸收时的峰值对照，第 5 节区分终时复场的收敛阶与单点峰值的变化。

## 编译

将 `Overleaf.zip` 导入 Overleaf，选择 XeLaTeX，主文件为 `main.tex`。压缩包包含源码和插图，直接编译即可。下方的数值复算脚本与数据单独保存在本目录。

## 复算

使用装有 NumPy 和 Matplotlib 的 Python，从仓库根目录运行以下命令。图和复算程序使用仓库随附的默认算例 `results/field.npz`。

```sh
python -B report/revised/verify_report.py .
python -B report/revised/plot_curves.py .
```

第一条命令将 JSON 写到标准输出。已保存的计算结果见 [verification.json](verification.json)。第二条命令重绘本目录的 `curves.png`。

| 报告 | 复算记录 |
| --- | --- |
| 表 2 | `linear_space`、`linear_time`、`nonlinear_time` 各按最粗误差、最细误差、最小阶、最大阶排列。 |
| 图 1 与第 4 节 | `profiles`、`trace_20`、`trace_22`、`trace_24` 记录主算例。另两组对照见 `delta_0.0` 和 `delta_-0.01`。 |
| 表 3 | `grid` 保存四档差分结果，`error_percent` 单位为百分数。`reference` 是 1600 段、4000 步的谱解。 |

脚本调用仓库的差分求解器，并用奇延拓、快速傅里叶变换和 Strang 分裂独立计算谱参考解。误差比较限制在 401 个共有节点上，峰值、宽度和加权总强度按各自原网格计算。第 3 节的离散残差与平衡缺陷取自原始 `results/summary.json`，复算脚本采用等价的中点表达式，浮点运算顺序会使末位数值略有差异。
