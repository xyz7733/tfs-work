# TFS 代码审阅与复现说明

本仓库为 IEEE Transactions on Fuzzy Systems 稿件 *Certifying the Minimum Rule Count of a Gaussian Takagi–Sugeno Model with Free Antecedents* 提供代码、证书与结果记录，供投稿前代码审阅和结果复算。仓库不包含稿件 LaTeX/PDF、作者信息或原始测量数据的副本；期刊投稿包另行封存。

## 内容批次

| 批次 | 内容 | 完整性 |
| --- | --- | --- |
| 2026-11-21 审稿复现包 | 由 `reproduction.zip` 原样解压，共 855 个受清单保护的文件 | `SHA256SUMS.json`；`python verify_files.py` 核验 |
| 2026-11-29 当前稿新增 | `oscillation_pilot/`、`partition_pilot.py` 及对应结果 JSON，共 6 个文件 | `SHA256SUMS_addendum_20261129.json` |

2026-11-21 包已在独立 Linux 环境（Python 3.14.10；numpy 2.5.3；scipy 1.18.1；python-flint 0.9.0）中按 `README.md` 的 8 条命令逐条通过。2026-11-29 的 6 个文件从当前工作树复制，未改写原复现包中的任何文件。

## 目录

| 路径 | 内容 |
| --- | --- |
| `research/shared_budget/` | 共享激活核心模型、求解器、区间核验、冻结协议与案例清单 |
| `research/free_gate_cost/` | 精确最小性、刚性、标量下界、三点证书、重放与测试 |
| `research/free_gate_cost/submission/extended/` | 六条曲线 18 个条件的 census、标量排除证书与搜索入口 |
| `research/free_gate_cost/submission/controls/` | 重复标签合成控制 |
| `research/free_gate_cost/revision/` | M4/M5/M6 修订实验、计时与 2026-11-29 激活合并先导结果 |
| `research/free_gate_cost/oscillation_pilot/` | 交替穿越下界与双输出共享代价试验（2026-11-29） |
| `experiments/` | 实验入口与 UIUC 数据清单 |
| `results/uiuc_v6/evaluation/` | 30 个拟合模型参数（投影后的审计输入） |
| `results/uiuc_exact/records/` | 585 个格点教师与证书记录 |
| `fetch_uiuc.py`、`verify_files.py`、`verify_lattice.py` | 数据获取、包完整性与格点核验 |
| `requirements.txt` | 固定版本的科学依赖 |

## 环境与快速核验

使用独立环境（Python 3.12 或更高），先安装依赖：

```text
python -m pip install -r requirements.txt
python fetch_uiuc.py
python verify_files.py
python -B -m research.free_gate_cost.replay
python -B -m research.free_gate_cost.submission.extended.census
python -B research/free_gate_cost/submission/controls/repeated_labels.py
python -B -m pytest -q -p no:cacheprovider research/free_gate_cost
python -B verify_lattice.py
python -B -m research.free_gate_cost.revision.replay_revision
```

- `fetch_uiuc.py` 从 Illinois 站点取得 6 个原始测量文件并按 `uiuc_sources.json` 的 SHA-256 逐一校验；已有本地文件时可用 `--from-dir PATH`。
- `verify_files.py` 核验 855 个包内文件及 6 个原始测量文件。
- `replay` 复算 1,740 个精确最小性与刚性案例；`census` 关闭 18 个联合、推力单输出和功率单输出最小值；`verify_lattice.py` 枚举 585 个教师、7,020 份证书和 2,394,990 个更小支撑；`replay_revision` 重放 65 份 M4 证书，单核约 7 分钟。
- 单元测试为 26 项及 2 个子测试，约 25 秒。所有下界均由证书给出；浮点搜索本身不构成下界。

### 2026-11-29 新增命令

两条命令都先要求完成 `fetch_uiuc.py`，并写入新的输出路径：

```text
python -B -m research.free_gate_cost.oscillation_pilot.run --out <new.json>
python -B -m research.free_gate_cost.partition_pilot --out <new.json>
```

- `oscillation_pilot` 对每条曲线、每档容差扫描 64 个投影方向，得到 18 行 UIUC 结果，并生成合成 4/6/8 规则与一阶 3/5/7 条规则的对照；所有严格符号与误差界用 192 位 Arb 复核。
- `partition_pilot` 对每条曲线评估 15 种成对合并（共 90 个提案），输出先导拟合、对偶下界与全区间上界；脚本拒绝覆盖已有输出。
- 合并先导的浮点 LP 在等价最优解之间可能返回不同拟合，单个 `output_only` 对照的证书会随之变化；稿件引用的数值以 `revision/results/20261129_partition/certified.json` 为准。重跑时应核对各曲线选中五规则合并的归一化激活上界不超过 0.000376、尺度化输出上界不超过 0.01。

本次上传前在 Windows、Python 3.12.8、相同固定依赖下完成了以下核验：`verify_files.py` 通过 855 + 6 项；单元测试 26 项及 2 个子测试通过；`oscillation_pilot` 重跑结果与仓库中 `results.json` 逐字节一致；`partition_pilot` 重跑复现了六条曲线选中合并的激活与输出上界。

## 主张与证据映射

| 稿件主张 | 代码与入口 | 结果记录 |
| --- | --- | --- |
| 自由前件下的精确最小性与最小表示刚性（1,740 个模型） | `research/free_gate_cost/audit_exact.py`、`rigidity.py`、`replay.py` | `exact_results.json`、`rigidity_results.json` |
| 等距格点教师例外与固定字典最小值（585 个教师） | `verify_lattice.py`、`three_point.py`、`tri_search.py` | `results/uiuc_exact/records/` |
| 六条曲线 18 个条件的联合、推力和功率最小值 | `submission/extended/census.py`、`research/shared_budget/{core,solver,verify}.py` | `submission/extended/census.json`、`results/uiuc_v6/evaluation/` |
| 连续域误差上界与可复验证书 | `research/shared_budget/verify.py`、`core.py` | `submission/extended/scalar_uiuc_*.json`、各 `*_summary.json` |
| 受界后件、训练范围后件与无界后件的自由前件模型（M4） | `revision/bounded_free.py`、`replay_revision.py` | `revision/results/20261120T112754Z/m4/`、`m4b/` |
| 教师保真与数据层面两规则排除（M5） | `revision/teacher_fidelity.py` | `revision/results/20261120T112754Z/m5_teacher_fidelity.*` |
| 规则选择、后向消除、相似度合并与 SVD 对照（M6） | `revision/baselines_rr.py` | `revision/results/20261120T112754Z/m6/`、`m6_summary.*` |
| 交替穿越下界与双输出严格共享代价 | `oscillation_pilot/run.py` | `oscillation_pilot/results.json` |
| 保持分组归一化激活的规则合并先导 | `partition_pilot.py` | `revision/results/20261129_partition/certified.json` |

2026-11-29 结果的关键数值：合成参考模型的联合最少规则数为 4、6、8，对应单输出最少为 (3,2)、(4,3)、(5,4)，共享额外 1、2、3 条；一阶对照为 3、5、7 条。六条 UIUC 曲线在 0.01、0.02、0.05 三档容差和 64 个投影方向下，交替下界均为 (2,2,2)，更强的计数仍由原有几何与四点证书给出。激活合并先导中，各曲线选中的五规则合并的全区间归一化激活误差上界不超过 0.000376，尺度化输出误差上界不超过 0.01。

## 完整性说明

- `SHA256SUMS.json` 只覆盖 2026-11-21 复现包的 855 个文件；2026-11-29 新增的 6 个文件及本说明由 `SHA256SUMS_addendum_20261129.json` 覆盖。两个清单互不修改。
- `results/uiuc_v6/evaluation/` 只保留审计所需的拟合模型参数；`source_archives.json` 另外记录原始档案哈希和完整报告输入摘要。
- 原始 UIUC 测量文本不随仓库分发，由 `fetch_uiuc.py` 按固定哈希获取。
- `revision/results/20261120T112754Z/` 为 M4/M4b/M5/M6 与计时的正式记录；`revision/results/20261129_partition/` 为当前稿新增的激活合并先导结果。

## 建议阅读顺序

1. `research/shared_budget/core.py`：模型/问题模式、区间算术与外向舍入证书。
2. `research/shared_budget/verify.py`：独立证书重放与误差界组合。
3. `research/free_gate_cost/audit_exact.py`、`rigidity.py`：精确最小性与刚性判据。
4. `research/free_gate_cost/submission/extended/census.py`：18 条件计数。
5. `research/free_gate_cost/revision/`、`oscillation_pilot/run.py`、`partition_pilot.py`：修订实验与当前稿新增试验。

本仓库是代码与证据仓库，不是期刊投稿包；稿件正文与投稿信不在本仓库。
