# ProWAM 双创新点最终设计方案

## 核心定位

**论文标题候选**: *ProWAM: Quality-Noise Horizon Restriction and Phase-Adaptive Modulation for Procedural World-Action Models*

**两个创新点**：

| 维度 | 创新点 | 一句话 |
|------|--------|--------|
| **数据利用** | QNH (Quality-as-Noise-Horizon) | 质量标签决定每条 demo 被训练的**噪声范围**，而非模型输入条件 |
| **算法结构** | PAEM (Phase-Adaptive Expert Modulation) | Phase 通过 AdaLN pathway 直接调制 Action Expert 每一层的 shift/scale |

---

## 创新点 1: QNH — Quality-as-Noise-Horizon Restriction

### 1.1 核心思想

**不是π0.7的 "quality token → 条件生成"，而是 "quality → 限制训练噪声区间"。**

原理：Flow matching 中，低噪声 timestep（t→0）对应"精细结构恢复"，高噪声 timestep（t→T）对应"粗略布局恢复"。

关键洞察：
- **Expert demo (q=2)**: 在所有噪声水平都值得学习 → 训练时 t ∈ [0, T] 全范围
- **Poor demo (q=0)**: 只有粗略空间结构有参考价值，精细动作模式是错误的 → 训练时 t ∈ [t_min, T] 只取高噪声区间

效果：模型在 t→0 的精细预测**只从 expert demo 学习**，在 t→T 的粗略预测从所有数据学习。推理时从 t=T→0 去噪，最终精细输出自然是 expert quality。

### 1.2 与π0.7的本质区别

| | π0.7 | QNH (ours) |
|---|---|---|
| 质量信息作用位置 | 模型输入（context token） | 训练过程（噪声采样分布） |
| 推理时是否需要质量信息 | **需要**（传入 quality=expert） | **不需要**（推理 schedule 不变） |
| 机制 | 条件生成（学不同分布） | 优化景观塑造（限制谁教什么） |
| 创新层面 | 数据标注→模型条件 | 数据标注→训练动力学 |
| 类比 | "告诉学生看哪本书" | "只让好老师教难题，所有老师教基础" |

### 1.3 技术实现

**修改文件**: `scheduler_continuous.py`

```python
def sample_training_t_qnh(
    self,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    quality_levels: torch.Tensor,  # [B], 值 0/1/2
) -> torch.Tensor:
    """Quality-aware noise horizon restriction.
    
    quality=2 (expert): t ∈ [0, T] — 全范围, 学习精细+粗略
    quality=1 (medium): t ∈ [0.25T, T] — 排除最精细区间
    quality=0 (poor):   t ∈ [0.45T, T] — 只学粗略结构
    """
    # 每个质量等级的最小 t 占比
    t_min_ratio = torch.zeros(batch_size, device=device)
    t_min_ratio[quality_levels == 1] = 0.25
    t_min_ratio[quality_levels == 0] = 0.45
    
    # 在 [t_min, T] 区间内用 shifted phi 采样
    u = torch.rand((batch_size,), device=device, dtype=torch.float32)
    sigma = self._phi(u, self.shift)
    
    # 将 sigma 缩放到 [t_min_ratio, 1.0] 区间
    sigma_restricted = t_min_ratio + sigma * (1.0 - t_min_ratio)
    
    timestep = sigma_restricted * float(self.num_train_timesteps)
    return timestep.to(dtype=dtype)
```

**修改文件**: `fastwam_idm.py` — `training_loss` 中替换 `sample_training_t` 调用

```python
# 原始 (行72-76):
timestep_video = self.train_video_scheduler.sample_training_t(
    batch_size=batch_size, device=self.device, dtype=input_latents.dtype,
)

# 改为:
quality_levels = sample["quality_level"].to(self.device)  # [B]
timestep_video = self.train_video_scheduler.sample_training_t_qnh(
    batch_size=batch_size, device=self.device, dtype=input_latents.dtype,
    quality_levels=quality_levels,
)

# 同样修改 action 分支 (行84-87):
timestep_action = self.train_action_scheduler.sample_training_t_qnh(
    batch_size=batch_size, device=self.device, dtype=action.dtype,
    quality_levels=quality_levels,
)
```

### 1.4 推理时无需改动

推理时 `infer_joint` 使用的是 `build_inference_schedule`（与 quality 无关），从 t=T→0 完整去噪。由于低 t 区间只被 expert 训练过，最终精细输出自然倾向 expert pattern。

### 1.5 为什么这不是"只是换了采样策略"

关键区分：
- 如果只是简单丢弃 poor data → 数据量减少，model 可能 underfit
- QNH 保留了 poor data 的粗略结构贡献（高噪声区间），同时隔离了它的精细噪声
- 这改变的是 **loss landscape 的结构**——不同质量的数据对不同 denoising 阶段贡献不同梯度
- 数学上类似 curriculum learning + importance sampling 的结合

---

## 创新点 2: PAEM — Phase-Adaptive Expert Modulation

### 2.1 核心思想

**不是把 phase 作为一个普通 context token，而是让 phase 信息通过 AdaLN pathway 直接调制 Action Expert 每层的 shift/scale/gate。**

原理：DiT 的核心条件化机制是 Adaptive Layer Normalization (AdaLN)——timestep 通过 `time_projection` 生成 6 个调制参数（shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp），逐层控制每个 DiT block 的行为。

**PAEM 让 phase 信息以相同的方式注入 Action Expert**——与 timestep 并行的第二条 AdaLN 通路。

### 2.2 与"加个 phase token 到 context"的本质区别

| | Phase as context token | PAEM (AdaLN pathway) |
|---|---|---|
| 信息注入方式 | Cross-attention（间接） | AdaLN modulation（直接） |
| 影响强度 | 弱（cross-attn 是 additive residual） | 强（直接 scale/shift 每层 hidden states） |
| 每层是否不同 | 同一 token 在所有层 | 每层独立的 shift/scale（可学习不同 phase→action mapping） |
| DiT 中的先例 | 无特别优势 | 这正是 DiT 最强的条件化机制（比 cross-attn 强） |
| 训练时 | 需要 phase label | 需要 phase label |
| 推理时 | 需要 phase label（或预测） | 需要 phase label（或预测） → **加 phase predictor 解决** |

### 2.3 技术实现

**修改文件**: `action_dit.py`

```python
class ActionDiT(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        # ... 原有参数 ...
        num_phases: int = 9,          # [NEW] ERCP 有 9 个 phase
        phase_dim: int = 256,         # [NEW] phase embedding 维度
    ):
        super().__init__()
        # ... 原有初始化 ...
        
        # === PAEM: Phase-Adaptive Expert Modulation ===
        self.num_phases = num_phases
        self.phase_embedding = nn.Embedding(num_phases, phase_dim)
        self.phase_time_fuse = nn.Sequential(
            nn.Linear(phase_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Phase → 6 modulation params (same structure as time_projection)
        self.phase_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 6),
        )
    
    def pre_dit(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        phase_id: Optional[torch.Tensor] = None,  # [NEW] [B] or None
    ) -> Dict[str, Any]:
        # ... 原有验证代码 ...
        
        # 原始: timestep → t_mod
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.hidden_dim))
        
        # === PAEM: phase → p_mod, 与 t_mod 相加 ===
        if phase_id is not None:
            p_emb = self.phase_embedding(phase_id)           # [B, phase_dim]
            p = self.phase_time_fuse(p_emb)                   # [B, hidden_dim]
            p_mod = self.phase_projection(p).unflatten(1, (6, self.hidden_dim))  # [B, 6, hidden_dim]
            t_mod = t_mod + p_mod   # Additive fusion
        
        tokens = self.action_encoder(action_tokens)
        context_emb = self.text_embedding(context)
        # ... 其余不变 ...
        
        return {
            "tokens": tokens,
            "freqs": freqs,
            "t": t,
            "t_mod": t_mod,       # 现在包含了 phase 调制
            "context": context_emb,
            "context_mask": context_attn_mask,
            "meta": {"batch_size": batch_size, "seq_len": seq_len},
        }
```

**修改文件**: `fastwam_idm.py` — 传递 phase_id

```python
# 在 training_loss 中 (约行136):
action_pre = self.action_expert.pre_dit(
    action_tokens=noisy_action,
    timestep=timestep_action,
    context=context,
    context_mask=context_mask,
    phase_id=sample["phase_id"].to(self.device),  # [NEW]
)

# 在 infer_joint 的 Stage 2 中, forward_action_with_video_cache 调用前:
# 需要知道当前 phase → 由外部传入或由 phase_predictor 预测
```

### 2.4 推理时的 Phase 信息来源

方案 A（简单版，论文初版）：推理时 phase_id 由外部（手术系统/phase recognition 模块）提供。
- 这在 ERCP 场景完全合理——真实系统本身就有 phase recognition 模块
- 论文中说明这是一个合理假设

方案 B（完整版，可做 ablation）：训练时同时训练一个轻量 phase predictor head：
```python
# 从 video expert 的中间 hidden states 预测 phase
self.phase_predictor = nn.Sequential(
    nn.AdaptiveAvgPool1d(1),  # 时间维度 pool
    nn.Flatten(),
    nn.Linear(hidden_dim, num_phases),
)
# 推理时: video expert 前向 → phase_predictor → phase_id → action expert
```

### 2.5 参数量分析

```
phase_embedding:    9 × 256 = 2,304
phase_time_fuse:    256 × 1024 + 1024 × 1024 = 1,310,720
phase_projection:   1024 × 6144 = 6,291,456
────────────────────────────────────
总计:               ~7.6M 新参数 (ActionDiT 原始 ~52M 的 ~15%)
```

与 LoRA rank=64 的可训练参数相比量级相当，不会引起过拟合风险。

---

## 两个创新点的协同效应

### 3.1 为什么必须一起用

```
单独 QNH:
  ✓ 低 t 区间只从 expert 学习 → 精细预测质量高
  ✗ 但所有 phase 共享同一套精细模式 → phase 切换时可能混乱
  
单独 PAEM:
  ✓ 不同 phase 有独立的调制路径 → phase-specific 动作模式
  ✗ 但 PAEM 路径被 poor demo 的噪声污染 → phase 内的精细模式不纯

QNH + PAEM:
  ✓ QNH 保证低 t 的精细信号只来自 expert → 信号纯净
  ✓ PAEM 将纯净信号路由到 phase-specific 的调制电路
  → 每个 phase 都有来自 expert 的、独立的精细动作模式
```

**形式化**：设 θ_p 为 phase p 的 PAEM 参数，L(t, q) 为 quality q 样本在 timestep t 的 loss：

- Without QNH: ∂L/∂θ_p = Σ_{q=0,1,2} Σ_{t=0}^{T} gradient → **θ_p 被 poor data 的低 t 梯度污染**
- With QNH: ∂L/∂θ_p |_{t<0.45T} = 只包含 q=2 的梯度 → **θ_p 的精细参数只从 expert 学习**

### 3.2 超加性假设（Superadditive Hypothesis）

预期：`Δ(QNH+PAEM) > Δ(QNH) + Δ(PAEM)`

因为：QNH 清洁了梯度信号，PAEM 为这些清洁信号提供了 phase-specific 的存储空间。缺少任何一方，另一方的效果都打折扣。

---

## 实验设计

### 4.1 实验矩阵

| ID | QNH | PAEM | 说明 |
|----|-----|------|------|
| E0 | ❌ | ❌ | FastWAM-IDM baseline（原版复现） |
| E1 | ✅ | ❌ | 单独验证 QNH |
| E2 | ❌ | ✅ | 单独验证 PAEM |
| E3 | ✅ | ✅ | **ProWAM 完整方法** |
| B1 | (π0.7方式) | ❌ | Quality token conditioning baseline |
| B2 | ❌ | (cross-attn) | Phase as context token baseline |

### 4.2 核心指标

#### 主指标（论文 Table 1）

| 指标 | 含义 | 计算方式 |
|------|------|---------|
| **Action MSE ↓** | 整体动作预测精度 | 全 test set 上 `mean((pred-gt)^2)` |
| **Phase-Boundary MSE ↓** | phase 切换附近的精度 | phase 边界 ±10 帧内的 MSE |
| **Expert-Episode MSE ↓** | 在 expert 质量 episode 上的精度 | 只在 quality=2 的 test episodes 评估 |
| **Per-Phase MSE** | 9 个 phase 各自的 MSE | 分 phase 报告（雷达图） |

#### 协同效应验证指标

| 指标 | 含义 | 期望结果 |
|------|------|---------|
| **Superadditivity Δ** | `MSE(E0)-MSE(E3)` vs `[MSE(E0)-MSE(E1)] + [MSE(E0)-MSE(E2)]` | Δ(E3) > Δ(E1) + Δ(E2) |
| **Low-t Precision Gap** | 在 t<0.25T 处的 denoising loss: E0 vs E1 | E1 < E0（QNH 在低 t 精度更高） |
| **Phase Discrimination Score** | t-SNE 可视化 PAEM 的 p_mod 向量 | 9 个 phase 聚类清晰 |

#### QNH 专属验证指标

| 指标 | 含义 | 如何验证 |
|------|------|---------|
| **Noise-Level Stratified MSE** | 把 test 时 denoising 按 t 分段评估 | E1 在 t<0.25T 比 E0 低, 在 t>0.5T 持平 |
| **Quality-Noise Heatmap** | 可视化不同 quality 样本在不同 t 的 loss 贡献 | E0 全白（均匀），E1 左下角（low-t, poor）为空 |
| **Data Efficiency Curve** | 只用 expert data vs QNH 全量 data | QNH全量 ≈ expert-only + 额外的粗略结构知识 |

#### PAEM 专属验证指标

| 指标 | 含义 | 如何验证 |
|------|------|---------|
| **Phase-Specific Action Cosine** | 同 phase 内预测方向一致性 | E2 > E0（PAEM 提升 phase 内一致性） |
| **Cross-Phase Confusion** | 用 phase A 的 p_mod 去解码 phase B 的 action | 错误率高 → 证明 PAEM 学到了 phase-specific 信息 |
| **Phase Transition Smoothness** | phase 切换时 action MSE 的 spike 大小 | E2 spike < E0 spike |

### 4.3 统计方法

- **5-fold CV**: 300 episodes → 240 train / 60 test per fold
- **3 seeds per experiment**: 报告 mean ± std
- **显著性**: paired t-test across folds, 报告 p-value
- **效果量**: Cohen's d
- **总GPU时间**: ~8实验 × ~5h/实验 = ~40 GPU-hours on 2×H100

### 4.4 Gate 0 验证（在写任何代码之前做）

```python
"""
Gate 0: 验证 QNH 假设的前提条件
——低噪声区间的 denoising loss 是否与 quality 相关？

如果 expert episodes 在 low-t 的 loss 天然低于 poor episodes，
说明模型已经隐式区分质量——QNH 只是把这个现象显式化。
如果无差异，说明质量差异不体现在 denoising 难度上——QNH 可能无效。
"""
# 用已训练好的 E0 baseline checkpoint
# 对 test set 每个 episode，固定 t=100 (low-noise)，计算 denoising loss
# 然后计算 Spearman(loss, quality_level)
# 通过阈值: |ρ| > 0.15 → QNH 有信号基础
```

---

## 论文贡献列表（最终版）

1. **QNH (Quality-as-Noise-Horizon)**: 首次提出用数据质量标注限制 flow matching 的训练噪声区间，使模型精细预测自然倾向 expert 质量，推理时无需质量条件输入。
2. **PAEM (Phase-Adaptive Expert Modulation)**: 首次在 WAM 的 action expert 中引入 phase-aware AdaLN 调制通路，让每个手术阶段拥有独立的动作生成电路。
3. **QNH-PAEM 协同**: 理论分析和实验验证两者的超加性组合效应——QNH 净化梯度信号，PAEM 提供 phase-specific 存储。
4. **ERCP WAM Benchmark**: 首个在真实 ERCP 数据上建立的 WAM 评估体系，包含 multi-quality multi-phase 标注。

---

## 代码改动量估算

| 文件 | 改动行数 | 内容 |
|------|---------|------|
| `scheduler_continuous.py` | +25行 | `sample_training_t_qnh` 方法 |
| `action_dit.py` | +30行 | PAEM 模块（embedding + projection + pre_dit修改） |
| `fastwam_idm.py` | +15行 | `training_loss` 中替换采样 + 传 phase_id |
| `fastwam_idm.py` | +5行 | `infer_joint` 中传 phase_id |
| `robot_video_dataset.py` | +20行 | 加载 quality_level + phase_id |
| `configs/task/ercp_prowam.yaml` | 新文件 | 配置 |
| `scripts/gate0_verify.py` | 新文件 ~50行 | Gate 0 验证脚本 |

**总计: ~150-200 行核心代码改动**

---

## 审稿风险与应对

| 审稿人可能的攻击 | 应对 |
|-----------------|------|
| "QNH 只是 importance sampling / curriculum learning 的变种" | 不是——curriculum learning 改变训练顺序，importance sampling 改变 loss 权重。QNH 改变的是每个样本**参与训练的区间**。最接近的是 truncated diffusion training (如 progressive distillation)，但那改变推理步数，QNH 改变的是 per-sample 的噪声可见性，目的完全不同。 |
| "PAEM 只是加了一个 AdaLN 条件，很 trivial" | ①单独来看确实是工程性改动；②但 PAEM 的贡献不是"加条件"本身，而是与 QNH 的协同效应——超加性实验证明两者互相增强；③在 WAM 文献中，没有任何方法把 procedure phase 作为 expert modulation 条件（vs. as context token）。 |
| "300 episodes 太少" | ①5-fold CV + 3 seeds + 统计检验给出 confidence interval；②ERCP 是稀缺数据场景本身就是 motivation；③QNH 恰好是为数据稀缺设计的——poor data 不浪费，但也不污染精细学习。 |
| "推理时需要 phase_id 输入不现实" | ①ERCP 真实系统已有 surgical phase recognition（成熟技术）；②论文中做 ablation 加一个 phase predictor head，证明即使用预测的 phase 也有效；③这是额外信息利用而非额外依赖。 |
| "这不够通用，只是 ERCP engineering" | ①QNH 适用于任何有质量评级的 demonstration 数据（robotic surgery, assembly, cooking）；②PAEM 适用于任何有 stage/phase 结构的 task（所有手术、工业流程）；③在 discussion 中给出推广路径。 |
