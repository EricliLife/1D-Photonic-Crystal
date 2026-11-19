# Light Propagation in a 1D Photonic Crystal

一维光子晶体中的光辐射传播数值作业。程序用两层对称差分离散含非线性吸收或增益的方程，以固定点迭代推进时间层，每轮用复数三对角追赶法求解。

题给主算例采用常介电系数，求解器也接受逐节点系数。三组解析基准的观测收敛阶均接近二阶。主算例中，脉冲展宽，加权总强度从 5.0000 降至 4.9713。

![主算例光强时空图](results/intensity.png)

## 运行与复核

```sh
python -m pip install -r requirements.txt
python -X utf8 solve.py --verify
python -B -X utf8 audit_data.py
```

`solve.py --verify` 运行内置验证和默认主算例，写出复场、图表与诊断。`audit_data.py` 使用 SciPy 独立复算已保存的数值结果。快速检查可单独运行 `python -X utf8 solve.py --smoke`。

- 题目、项目目标和数值推导见 [题目说明](题目2.md)、[项目目标](PROJECT_GOALS.md)与[进展及审核报告](PROGRESS.md)。
- 数值结果包括[原始复场](results/field.npz)、[收敛表](results/convergence.csv)、[空间剖面](results/profiles.png)与[总强度图](results/total_intensity.png)。
- 审核记录见[数据审核摘要](results/EXPERIMENT_AUDIT.json)和[独立复算记录](results/audit_recompute.json)。
