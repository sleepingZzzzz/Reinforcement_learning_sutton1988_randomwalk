## 详细版 Pitfalls（Sutton 1988 Figure 3–5 复现）

---

### Pitfall 1 — 不同 Figure 的实验协议不一致（update level + training paradigm）

（Records exp path: __N/A，早期搭建阶段__ ）

- **现象**：曲线在“形状/趋势”上明显不对（例如 Figure 4 的曲线过于乐观或过于不稳定），或 Figure 3 的收敛 RMS 与 Sutton 差别很大，即使 TD(λ) 的更新公式看起来写对了。
- **根因**：Sutton (1988) 在不同图里使用了**不同的更新层级（update level）**与**训练范式（training paradigm）**：
  - **Figure 4**：每个 training set 只呈现一次，采用**按序列更新（per-sequence）**（序列内累积，序列结束时更新一次）。
  - **Figure 3**：对同一个 training set **重复呈现直到收敛**，采用**按训练集更新（training-set-level）**（每个 epoch 内保持 \(w\) 不变，计算完所有序列的增量后每个 epoch 更新一次）。
  - **Figure 5**：不是新的训练协议，而是从 Figure 4 的误差面上对每个 \(\lambda\) 选取最优 \(\alpha\) 得到的边界曲线。
- **排查方法**：
  - 回到 Sutton 原文逐句核对“更新发生在序列内/序列后/训练集后”。
  - 对比关键中间量：如果在一个序列内部更新（online），其动力学会明显不同于“序列内固定 \(w\)”的设定。
- **修复/取舍**：
  - 为 Figure 3 与 Figure 4 分别实现**两套独立训练循环**，而不是复用一个“统一 TD(λ) trainer”。
  - 将 Figure 5 固定为对 Figure 4 误差面的确定性后处理。
- **验证方式**：
  - 修复后，Figure 4 恢复了随 \(\alpha\) “先下降后上升”的典型形状；Figure 3 恢复了随 \(\lambda\) 单调上升并趋近 Widrow–Hoff baseline 的趋势。

---

### Pitfall 2 — 终止步（terminal step）的处理方式（边界条件 vs 显式 terminal 特征）

（Records exp path: __N/A，早期搭建阶段__ ）

- **现象**：Figure 4 的折线整体偏移（系统性偏高/偏低），或某些 \(\lambda\) 在 episode 末尾的行为很怪；仅修改 terminal 处理就能导致明显变化。
- **根因**：随机游走在 A/G 终止，终止回报 \(z\in\{0,1\}\)。Sutton 的设定等价于通过**边界条件**强制终止预测：
  - \(P(A)=0\)、\(P(G)=1\)，等价于将 \(P_{m+1}=z\)。
  - 若代码将 terminal 当作普通特征向量（或忘记应用边界条件），最后一步 TD 误差以及 eligibility trace 的贡献会被算错。
- **排查方法**：
  - 在最后一个非终止步记录 \(\delta_t=P_{t+1}-P_t\)，检查 \(P_{t+1}\) 是否等于 \(z\)。
  - 确认 RMS 虽然只在 **B–F** 上计算，但 terminal 仍会通过 \(\delta_t\) 影响更新。
- **修复/取舍**：
  - 显式强制 \(P(A)=0\)、\(P(G)=1\)，并在 \(\delta_t\) 中使用该边界预测。
- **验证方式**：
  - 减少 Figure 4 误差面的无解释偏差，并保证 terminal 行为在不同实现中一致。

---

### Pitfall 3 — 累加迹（accumulating trace） vs 替换迹（replacing trace）：结果“比论文还好”

（Records exp path: __Records\Figure_4\exp5\Figure_4.ipynb__ ）

- **现象**：某些实现（尤其是 replacing traces / online 更新）得到的曲线明显“优于 Sutton”（大部分 \(\alpha/\lambda\) 区域 RMS 更低），从而引发对复现“是否跑偏”的担忧。
- **根因**：
  - Sutton 主实验采用的是 backward view 下的**累加资格迹（accumulating eligibility traces）**。
  - 替换迹（以及/或 online 更新）会改变 credit assignment 的方式，等效地对更新做了“正则化/抑制”，在这个 toy task 上往往能更稳、更低误差。
- **排查方法**：
  - 在相同 \(\alpha/\lambda\) 网格下，仅切换 trace 类型重复实验。
  - 若提升呈现系统性而非 seed 偶然波动，则说明是协议差异而非随机性。
- **修复/取舍**：
  - 主复现图坚持 accumulating traces；replacing traces / online 更新仅作为可选消融（如有篇幅再展示）。
- **验证方式**：
  - 主结果与 Sutton 保持定性一致；变体被明确标注为“非原协议”。

---

### Pitfall 4 — Online 更新 vs per-sequence 更新：另一个“更好但不一致”的陷阱

（Records exp path: __Records\Figure_4\exp5\Figure_4.ipynb__ ）

- **现象**：切换到 online TD(λ)（每一步都更新 \(w\)）后，RMS 往往显著下降，但曲线形状与 Sutton 的 Figure 4 不再匹配。
- **根因**：
  - Sutton 的 Figure 4 明确使用 per-sequence update（序列内固定 \(w\)，序列结束更新一次）。online 更新会改变有效优化过程与稳定区域。
- **排查方法**：
  - 验证在单条序列内部，online 更新会立刻改变后续预测 \(P_{t+1}\)，从而使 \(\delta_t\) 不再对应 Sutton 的“序列内固定 \(w\)”计算。
- **修复/取舍**：
  - Figure 4 主复现保持 per-sequence update；online 仅作为敏感性对照。
- **验证方式**：
  - per-sequence 版本恢复了 Sutton 的“随 \(\alpha\) 先降后升”定性趋势。

---

### Pitfall 5 — 负的“RMS”（其实是 mean − std 误差带）

（Records exp path: __RMS为负数太离谱了，源代码已被删除__ ）

- **现象**：图里出现了标注类似 “RMS” 的负值（通常出现在误差带下界），而 RMS 不可能为负。
- **根因**：
  - RMS 本身非负，但绘制不确定性时下界使用了 \( \text{mean}-\text{std} \)，该值可能小于 0。
- **排查方法**：
  - 检查原始 RMS 数组：均 ≥ 0；只有误差带下界计算会产生负值。
- **修复/取舍**：
  - 可视化时把下界裁剪到 0：\(\max(\text{mean}-\text{std},0)\)。
- **验证方式**：
  - 不影响均值曲线；图形物理一致且更易读。

---

### Pitfall 6 — 增大 n_sets 后 Figure 4 出现“怪异尖峰”（长 episode 罕见事件主导）

（Records exp path: __Records\Figure_4\exp8\Figure_4.ipynb__ ）

- **现象**：将 `n_sets`（如 100→1000）增大后，曲线反而看起来更差，并在某些 \(\alpha\) 位置出现尖峰；与“更多平均会更平滑”的直觉相反。
- **根因**：
  - 该随机游走 episode 长度是**重尾（heavy-tailed）**的（无上界、几何尾）。采样越多，遇到极长 episode 的概率越高。
  - 在 per-sequence update 下，长 episode 会让 eligibility trace 累积和变得很大；在较大 \(\alpha\) 时会导致参数跳变，从而产生 RMS 尖峰。
  - 因此，更大的样本规模可能暴露更多极端事件，使高 \(\alpha\) 区域的波动更明显。
- **排查方法**：
  - 记录 episode length，定位尖峰对应的 outlier 序列。
  - 观察尖峰是否集中在高 \(\alpha\)（稳定边界更紧的区域）。
- **修复/取舍**：
  - 主复现遵循 Sutton 的基准设定（`n_sets=100`）。
  - 用 multi-seed 统计（均值/方差带）来表达不确定性，而不是盲目增大 `n_sets` 并放大极端事件影响。
- **验证方式**：
  - 使用 Sutton-like 设定时均值曲线回归合理形状；方差通过 multi-seed band 明确展示。

---

### Pitfall 7 — Figure 5 的 best-α 提取：网格分辨率 + winner’s curse

（Records exp path: __N/A，早期搭建阶段__ ）

- **现象**：
  - 对每个 \(\lambda\) 选出来的最优 \(\alpha\) 往往比 Sutton 的 Figure 5 更小。
  - Figure 5 的拐点/节点数量与 Sutton 不同（Sutton 似乎使用了更密的 \(\alpha\) 网格或额外候选点）。
- **根因**：
  - Figure 5 依赖于 Figure 4 使用的**离散 \(\alpha\) 网格**。网格不同会改变最优 \(\alpha\) 以及最优误差。
  - 在有限样本噪声下做 \( \min_{\alpha} \) 会产生 **winner’s curse**：最小值对噪声存在向下偏差。
- **排查方法**：
  - 对比由（i）单 seed 误差面 与（ii）multi-seed 平均误差面 推导出的 Figure 5。
  - 观察 multi-seed 结果更平滑，符合“噪声更小→选择偏差表现不同”的预期。
- **修复/取舍**：
  - 若目标是更接近 Sutton 的 Figure 5，Figure 4 的 \(\alpha\) 网格需要足够细。
  - 在报告中明确写出“Figure 5 由 Figure 4 误差面派生”，并注明网格依赖性。
- **验证方式**：
  - Figure 5 保留了“中等 \(\lambda\) 最优、\(\lambda\to 1\) 变差”的定性趋势；残余差异可由网格与有限样本解释。


### Pitfall 8 — 权重初始化错误（w=0 vs w=0.5）

（Records exp path: __N/A，早期搭建阶段__ ）

- **现象**：Figure 4/5 相对 Sutton 存在系统性偏移；学习曲线或 best-α 边界看起来“整体更差/常数偏移”。
- **根因**：
  - Sutton 将非终止状态的初始预测设为 **0.5**（在 one-hot 表示下等价于 \(w_i=0.5\)）。
  - 若初始化为 0，会改变早期 TD 误差，在有限数据下可能引入可见偏移。
- **排查方法**：
  - 对照 Sutton 文字描述核对初始化；检查代码路径是否误设为 zeros。
- **修复/取舍**：
  - 统一设定 \(w \leftarrow 0.5\cdot\mathbf{1}\)。
- **验证方式**：
  - 系统性偏移减小，定性一致性增强。

---

### Pitfall 9 — Figure 3 收敛实验耗时过长（tol、稳定性与步长选择）

（Records exp path: __由于耗时过长，未运行ipynb最终的快照保存cell，因此无源代码__ ）

- **现象**：
  - Figure 3 的单 seed 运行可能需要 1 分钟甚至更久。
  - 小 \(\lambda\) 情况下收敛看起来“卡住”，需要很多 epoch。
- **根因**：
  - Figure 3 是 repeat-to-convergence，耗时与（epoch 数）×（训练集大小）×（episode 长度）成正比。
  - 过严的收敛阈值（如 `tol=1e-8`）与过小步长会显著增加所需 epoch。
- **排查方法**：
  - 记录每个 epoch 的 \(\|w_{k+1}-w_k\|\) 观察收敛速率。
  - 粗测耗时来源：episode 生成 vs 更新循环。
- **修复/取舍**：
  - 采用更实用的阈值（如 `1e-6`），并选择能稳定收敛且速度合理的 \(\alpha\)。
  - 将 `tol` 视为“固定训练集上的确定性迭代是否数值收敛”的停止判据；与深度学习早停类似但不等价（这里不是泛化选择，而是固定点求解的数值收敛）。
- **验证方式**：
  - 明显加速，同时不改变 Figure 3 的主要定性趋势。

---

### Pitfall 10 — Figure 3 溢出/发散（`RuntimeWarning: overflow encountered in add`）

（Records exp path: __由于耗时过长，未运行ipynb最终的快照保存cell，因此无源代码__ ）

- **现象**：出现 `RuntimeWarning: overflow encountered in add`，权重不稳定，RMS 可能变成 NaN/inf。
- **根因**：
  - 在 batch 的 repeat-to-convergence 设定下，某些 \((\lambda,\alpha)\) 在特定有限训练集上可能不稳定（尤其遇到长 episode 时）。
  - 一旦发散，权重/迹会爆炸，触发 overflow。
- **排查方法**：
  - 对权重增加 NaN/inf 检测，并监控 \(\|w\|\) 的振荡/爆炸模式。
  - 验证不稳定性是否集中在特定的 α/λ 区域。
- **修复/取舍**：
  - 加入发散/振荡检测；触发后对 \(\alpha\) backoff 或将该点标记为不稳定（取决于图的协议目标）。
  - 保持评估定义不变（仍然是“收敛后的 RMS”），只是确保代码在可收敛时能可靠到达收敛区间。
- **验证方式**：
  - NaN/inf 消失，跨 seed 的鲁棒性提升。

---

### Pitfall 11 — 小 \(\lambda\)（如 0/0.1）在 multi-seed 下方差带异常大

（Records exp path: __Records\Figure_4\Figure_4_seed.ipynb__ ）

- **现象**：Figure 3 或 Figure 4 的 multi-seed 图里，\(\lambda=0\) 或 \(\lambda=0.1\) 的 std band 特别大；均值曲线也可能相对单 seed 明显上移。
- **根因（最可能解释）**：
  - 在高 \(\alpha\) 区域稳定边界很紧，小 \(\lambda\) 在 per-sequence update 下可能对长 episode 更敏感，偶发极端误差抬高 std。
  - multi-seed 聚合会把单 seed 未必出现的尾部事件显露出来；若少数 seeds 遇到极端事件，均值也会被抬高。
- **排查方法**：
  - 观察每个 seed 的 RMS 分布（不仅看均值），判断是否存在重尾/离群点主导。
  - 检查方差膨胀是否与高 \(\alpha\) 强相关。
- **修复/取舍**：
  - 同时报告 mean-only 与 mean±std；必要时给出 y-limit 限制版以便阅读，同时保留不限制版保证诚实呈现。
  - 解读最小值时保持谨慎：在噪声下离散最小值可能呈现非单调假象。
- **验证方式**：
  - 将“怪异”现象解释为有限样本 + 重尾效应，而非代码错误。

---

### Pitfall 12 — 大 \(\alpha\) 区域的非单调现象（有时会“又降回去”）

（Records exp path: __Records\Figure_4\Figure_4_seed.ipynb__ ）

- **现象**：某些 \(\lambda\)（常见于 \(\lambda=0\) 或 \(\lambda\approx0.3\)）在中等 \(\alpha\) 上升后，在更大 \(\alpha\) 的 multi-seed 均值中看起来反而下降，直觉上不合理。
- **根因（最可能解释）**：
  - 这是有限样本统计伪象：在重尾噪声下，均值可能被少数极端 episode 在某个 \(\alpha\) 点拉高或拉低。
  - 另外，如果对不稳定运行存在特殊处理（裁剪、跳过、替换），也可能制造视觉上的“下降”。
- **排查方法**：
  - 回查是否对不稳定点做了裁剪/替代处理。
  - 检查 per-seed 曲线：若只有少量 seeds 驱动该形状，通常是离群/噪声而非系统机制。
- **修复/取舍**：
  - 保留 capped 与 uncapped 两种视图；必要时用更鲁棒统计（median/trimmed mean）做调试定位（不一定用于最终复现图）。
- **验证方式**：
  - 主要的中等 \(\alpha\) 区域定性趋势与 Sutton 一致；尾部异常可解释为有限样本噪声。

---

### Pitfall 13 — 无法做到“像素级一致”，但可以做到“定性复现 + 不确定性量化”

（Records exp path: __普遍化问题，所有Figure3,5的实验都有这个问题存在__ ）

- **现象**：即使把公式与协议都对齐，某些数值点仍与 Sutton 有差异，最优 \(\alpha\) 的位置也会有小幅偏移。
- **根因**：
  - Sutton 使用的有限训练集样本、随机种子、PRNG、实现细节无法从论文中完整恢复。
  - 在 episode 长度重尾 + 有限采样下，小的流程差异就可能带来可见的数值偏移。
- **修复/取舍**：
  - 将目标定义为**定性复现 + 不确定性报告**：
    - 复现总体趋势与曲线形状；
    - 通过 multi-seed 实验量化方差；
    - 清晰记录协议对齐与必要假设。
- **验证方式**：
  - 我们的图与 Sutton 在定性上匹配；差异可由有限样本 + PRNG + 选择偏差解释，而非不可解释的实现错误。

