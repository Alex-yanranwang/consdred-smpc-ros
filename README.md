# ConsDRED-SMPC 四旋翼跟踪复现

基于 [consdred-smpc-ros 的 8fafcc1](https://github.com/Alex-yanranwang/consdred-smpc-ros/tree/8fafcc1523d134c7822ffd1796a03931255650a7) 和 Wang、Boyle 的 [IEEE T-ASE 论文](https://doi.org/10.1109/TASE.2024.3432405) 重建。独立仿真可在 CPU 上训练和评估，附带一份本次训练的策略权重。另提供 ROS 1 接口。

**结果的适用范围**　本机复现了随风扰增强而增加的跟踪误差，以及相对无补偿 SMPC 的误差下降。表 III 的成功率、误差绝对值和约束回报仍有差异。原仓未包含原始训练权重、Kino-JSS 轨迹、RotorS 风场插件和 VID-Fusion 记录。本实验使用重建场景，没有做真机验证。

[离线图表](results/report.html) · [逐次记录](results/trials.csv) · [汇总](results/summary.csv) · [训练记录](results/training.csv) · [实现与差异](docs/reproduction.md) · [ROS 集成](docs/ros.md)

## 快速运行

在本机项目根目录直接执行下列命令。启动脚本自动识别本项目旁已配好的 Python 3.12 环境。

```bash
./run.sh eval
./run.sh report
./run.sh test
```

换机器后先安装依赖。建议 Python 3.11 或 3.12，测试环境见 [environment.txt](results/environment.txt)。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt pytest
./run.sh eval --trials 2
./run.sh reproduce
```

- `./run.sh eval` 加载 `models/actor.pt`，默认评估三组风和四种控制器，共 880 条轨迹。结果写到 `runs/eval/`。加 `--trials 2` 可做快速检查。
- `./run.sh report` 根据上一次评估生成 `runs/eval/report.html`。在浏览器中打开即可，所有图均离线绘制。
- `./run.sh reproduce` 从零训练 1,000 回合，按验证集选策略，评估并生成 `runs/reproduction/report.html`。指定其他输出目录可用 `./run.sh reproduce runs/another`。
- `./run.sh stress` 单独检查 MPC 约束生效和不可行情形。只在命令行打印诊断并写入 `runs/stress/active.csv`。
- 所有学习与评估命令都不依赖 ROS。可用 `PYTHON=/path/to/python ./run.sh test` 指定解释器。原始归档结果在 `results/`，默认命令不会覆盖它们。

## 主结果

风扰为世界系加速度，单位 m/s²。RMSE 先对每条轨迹计算三维位置误差的均方根，再对成功轨迹取平均，单位 m。最后两列采用同一重建环境。

| 风扰 | 论文成功次数 | 本次成功次数 | 论文 RMSE | 本次 RMSE | 只用风估计 RMSE |
|---|---:|---:|---:|---:|---:|
| F1 (0, 3, 0) | 53/60 | 60/60 | 0.16 | 0.1215 | 0.1403 |
| F2 (−3, 3, 0) | 67/80 | 80/80 | 0.26 | 0.1744 | 0.1818 |
| F3 (−4, 4, 0) | 69/80 | 80/80 | 0.31 | 0.2229 | 0.2116 |

论文列取自[表 III](https://arxiv.org/html/2302.11694v4)。F3 的学习策略比只用观测器多出约 1.13 cm 误差。重建场景较简单，默认训练中两项代价都未触发约束优化，无法据此验证论文报告的约束收敛或相对 GP-SMPC 的提升比例。报告在读取仿真 CSV 后才引用论文数字，训练和控制代码不读取这些目标值。

## 其他设置

```bash
./run.sh train --seed 11 --out runs/seed11
./run.sh train --seed 23 --out runs/seed23
./run.sh train --direct --out runs/direct
./run.sh train --limit 0.1 --tolerance 0 --out runs/stress-final
./run.sh eval --checkpoint runs/direct/actor.pt --out runs/direct/eval
./run.sh report runs/direct/eval
```

默认策略对风观测做有界的乘性残差修正。这个先验是重建选择，论文没有指定。使用 `--direct` 可切换为全连接网络直接输出三维残差。也可以用 `./run.sh train --batch 1` 将每次更新的并行轨迹数从 20 改为 1，使每个环境步都对应一次更新。该选项不改变经验回放批量 128。不同设置的训练日志、权重与逐次评估见 [variants](results/variants/)。

## 引用和许可

Yanran Wang and David Boyle. *Constrained Reinforcement Learning Using Distributional Representation for Trustworthy Quadrotor UAV Tracking Control*. IEEE Transactions on Automation Science and Engineering 22 (2025), 5877–5894. [DOI 10.1109/TASE.2024.3432405](https://doi.org/10.1109/TASE.2024.3432405) · [项目页](https://alex-yanranwang.github.io/ConsDRED-SMPC.html) · [公开稿](https://arxiv.org/abs/2302.11694)

原仓作者 Yanran (Alex) Wang。代码延续 [MIT 许可](LICENSE)。
