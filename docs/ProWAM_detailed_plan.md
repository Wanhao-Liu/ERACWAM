# ProWAM: Quality-Aware Procedural World-Action Model
## 详细实施方案 + 评估指标体系

---

## 一、论文定位与核心叙事

**一句话定位**：面向强结构性医疗操作（ERCP），提出首个 **质量感知 + 过程自适应** 的世界动作模型，回答三个问题：
1. WAM 是否应该区分好的 demonstration 和差的 demonstration？
2. 手术操作中 diffusion 的不确定性是否应该随着阶段进展而自适应调整？
3. 完整的 dense future video 对 action prediction 是否必要？

**论文主线**：
> 现有 WAM 对所有 demonstration 一视同仁——同等权重学习 expert 操作和 poor 操作。对医疗机器人而言，这是不可接受的：模型应该想象"最优的未来"而非"平均的未来"。ProWAM 通过三个创新实现这一目标：(1) Quality-Conditioned Generation 让 world model 显式区分操作质量等级，推理时只生成 expert-quality 未来；(2) Progress-Adaptive Flow Schedule 将手术阶段的不确定性结构编码进 diffusion process；(3) Phase-Latent Bottleneck 实验性地验证 structured procedure 的最小必要 future representation。

---

## 二、方案架构总览

```
                        ProWAM 整体架构
                        ===============

输入层:
  当前帧 obs_t ──→ VAE Encoder ──→ first_frame_latent
  文本指令 ──→ T5 ──→ context_embedding
  质量标注 q ∈ {0,1,2} ──→ Quality Embedding ──→ q_token   [NEW]
  proprio ──→ Linear ──→ proprio_token

Context 拼接:
  context = [text_emb ; proprio_token ; q_token]   ← q_token 追加在末尾

训练阶段 (修改 FastWAMIDM.training_loss):
  ┌─────────────────────────────────────────────────────┐
  │ Branch A: noisy video latent                        │
  │   noise_video = randn_like(input_latents)           │
  │   t_video = scheduler.sample_training_t(progress_u) │  ← [NEW] progress-adaptive
  │   latents_noisy = add_noise(input_latents, ...)     │
  │   target_video = training_target(...)               │
  │                                                     │
  │ Branch B: cond video (teacher forcing)              │
  │   50% prob 加噪（与原版相同）                         │
  │                                                     │
  │ Branch C: noisy action                              │
  │   noise_action = randn_like(action)                 │
  │   t_action = scheduler.sample_training_t(progress_u)│  ← [NEW]
  │   noisy_action = add_noise(action, ...)             │
  │   target_action = training_target(...)              │
  └─────────────────────────────────────────────────────┘
          ↓
  MoT Forward (video expert + action expert)
          ↓
  Loss 计算:
    L_video = MSE(pred_video, target_video) * video_weight
    L_action = MSE(pred_action, target_action) * action_weights
    L_total = λ_v * L_video + λ_a * L_action

推理阶段:
  强制设置 quality = 2 (expert)  ← 只想象最优未来
  progress_u 由模型内部 phase head 估计（或设为 0 初始值）
  其余与原 FastWAMIDM.infer_joint 相同
```

---

## 三、三个创新模块的具体实现

### 模块 1: Quality-Conditioned Generation (QC)

#### 3.1.1 设计原理

你的数据中每个 episode 有：
- `outcome`: success / partial_success / failure  
- `S_stability`: 0, 1, 2
- `E_efficiency`: 0, 1, 2

将这三个维度压缩为一个 composite quality score：
```python
# 质量分数计算
q_composite = outcome_map[outcome] + S_stability + E_efficiency
# outcome_map: success=4, partial_success=2, failure=0
# q_composite 范围: [0, 8]
# 离散化为 3 级: low (0-2), medium (3-5), high (6-8)
quality_level = 0 if q_composite <= 2 else (1 if q_composite <= 5 else 2)
```

#### 3.1.2 代码改动

**文件: `action_dit.py`** — 在 ActionDiT 中添加 quality embedding

```python
# 在 ActionDiT.__init__ 中新增:
self.quality_embedding = nn.Embedding(3, hidden_dim)  # 3 levels: low/medium/high
```

**文件: `fastwam_idm.py`** — 在 training_loss 和 infer_joint 中注入 quality token

核心改动位置：`training_loss` 函数中构造 `context` 的地方。

当前代码中 context 来自 `self.build_inputs(sample)`，返回 `context: [B, L, 4096]`。

改动方式：在 context 序列末尾追加 quality token：

```python
# 在 training_loss 中, build_inputs 之后:
quality_labels = sample["quality_level"]  # [B], 值为 0/1/2
q_embed = self.action_expert.quality_embedding(quality_labels)  # [B, hidden_dim]

# 需要投影到 text_dim (4096) 才能拼到 context 上
# 方案A: 在 video expert 的 text_embedding 层之前拼接
# 方案B: 在 context 序列末尾追加一个 token（更简洁）

# 方案B 实现:
q_token = self.quality_projector(q_embed).unsqueeze(1)  # [B, 1, 4096]
context = torch.cat([context, q_token], dim=1)           # [B, L+1, 4096]
context_mask = torch.cat([
    context_mask,
    torch.ones(B, 1, dtype=torch.bool, device=device)
], dim=1)  # [B, L+1]
```

新增模块：
```python
# 在 FastWAMIDM.__init__ 或 FastWAM.__init__ 中:
self.quality_embedding = nn.Embedding(3, 256)
self.quality_projector = nn.Sequential(
    nn.Linear(256, 4096),
    nn.GELU(approximate="tanh"),
    nn.Linear(4096, 4096),
)
```

**推理时**：
```python
# 在 infer_joint 中:
quality_label = torch.tensor([2], device=self.device)  # 强制 expert quality
q_embed = self.quality_embedding(quality_label)
q_token = self.quality_projector(q_embed).unsqueeze(1)
context = torch.cat([context, q_token], dim=1)
context_mask = torch.cat([
    context_mask,
    torch.ones(1, 1, dtype=torch.bool, device=self.device)
], dim=1)
```

**Classifier-Free Guidance (可选增强)**：
训练时以 10% 概率 drop quality token（替换为零向量），推理时使用 CFG：
```python
pred = pred_conditioned + guidance_scale * (pred_conditioned - pred_unconditioned)
```

#### 3.1.3 数据侧改动

在 dataset / processor 中：
1. 读取 `episode_level_annotations/ercp_epXXX.json`
2. 计算 `quality_level` 
3. 作为 `sample["quality_level"]` 传入

**文件**: `src/fastwam/datasets/lerobot/robot_video_dataset.py` 或 processor

```python
# 在 __getitem__ 中:
ep_id = self.episodes[idx]["episode_id"]
anno = self._load_episode_annotation(ep_id)
outcome_score = {"success": 4, "partial_success": 2, "failure": 0}[anno["manual_annotation"]["outcome"]]
q_composite = outcome_score + anno["manual_annotation"]["S_stability"] + anno["manual_annotation"]["E_efficiency"]
sample["quality_level"] = 0 if q_composite <= 2 else (1 if q_composite <= 5 else 2)
```

---

### 模块 2: Progress-Adaptive Flow Schedule (ProgFlow)

#### 3.2.1 设计原理

ERCP 手术中，phase 初期（搜索目标）不确定性高，phase 末期（精确对准/插管）不确定性低。
当前 flow matching 对所有帧使用相同的噪声 schedule，忽略了这一结构。

核心思想：让模型在 phase 后期被更多地训练在低噪声水平（精确预测），在 phase 前期被更多地训练在高噪声水平（探索性预测）。

#### 3.2.2 代码改动

**文件: `scheduler_continuous.py`** — 新增 progress-aware 采样

```python
class WanContinuousFlowMatchScheduler:
    # ... 原有代码不变 ...

    def sample_training_t_progress(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        progress: torch.Tensor,  # [B], 每个样本的 phase progress ∈ [0, 1]
        progress_strength: float = 0.3,  # 控制 progress 对 schedule 的影响强度
    ) -> torch.Tensor:
        """Progress-adaptive timestep sampling.
        
        当 progress → 1 (接近 phase end)，shift 减小，
        采样更集中在低噪声区间（模型被要求做更精确的预测）。
        
        当 progress → 0 (phase 开始)，shift 不变或增大，
        采样更均匀或偏高噪声（允许更大的不确定性）。
        """
        # shift(u) = shift_base * (1 - strength * progress)
        # progress=0 → shift=5.0 (原始)
        # progress=1 → shift=5.0*(1-0.3)=3.5 (偏低噪声)
        progress = progress.to(device=device, dtype=torch.float32)
        adaptive_shift = self.shift * (1.0 - progress_strength * progress)  # [B]
        
        u = torch.rand((batch_size,), device=device, dtype=torch.float32)
        # per-sample phi with per-sample shift
        sigma = adaptive_shift * u / (1.0 + (adaptive_shift - 1.0) * u)  # [B]
        timestep = sigma * float(self.num_train_timesteps)
        return timestep.to(dtype=dtype)
```

**文件: `fastwam_idm.py`** — 在 training_loss 中使用 progress

```python
def training_loss(self, sample, tiled: bool = False):
    # ... 原有 build_inputs 代码 ...
    
    # 获取 progress 信息
    progress = sample.get("phase_progress", None)  # [B], 值 ∈ [0, 1]
    
    # Branch A: noisy video — 使用 progress-adaptive 采样
    if progress is not None:
        timestep_video = self.train_video_scheduler.sample_training_t_progress(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
            progress=progress,
        )
    else:
        timestep_video = self.train_video_scheduler.sample_training_t(...)  # fallback
    
    # Branch C: noisy action — 同样使用 progress-adaptive
    if progress is not None:
        timestep_action = self.train_action_scheduler.sample_training_t_progress(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
            progress=progress,
        )
    else:
        timestep_action = self.train_action_scheduler.sample_training_t(...)
    
    # 其余代码不变
```

#### 3.2.3 数据侧改动

在 dataset 中计算每个帧的 phase progress：

```python
# 已知: 当前帧 t 属于 phase p
# phase p 的起始帧 s, 结束帧 e (从 phase annotation 获得)
# progress = (t - s) / (e - s)
# 存入 sample["phase_progress"]
```

这需要在数据集中包含 per-frame 的 phase boundary 信息。
当前数据已有 9 个 task（实际就是 phase），只需在 parquet 或 metadata 中标注
每个 phase 的 start_frame / end_frame。

---

### 模块 3: Phase-Latent Bottleneck (PLB) — 实验性验证

#### 3.3.1 设计原理

核心实验问题：**如果我们不做完整的 video denoising，而是只生成一个 compact phase-level plan latent，action prediction 的质量会下降多少？**

这不是论文的主要贡献，而是一个 **ablation / analysis**，用来回答"dense future video 是否必要"这个问题。

#### 3.3.2 实验设计

设计三个对比条件：

| 条件 | Video Expert 输出 | Action Expert 条件 |
|------|------------------|-------------------|
| **Full-IDM** (baseline) | 完整 denoised video latent `[1, 48, T, H, W]` | 完整 video KV cache |
| **PLB-K** (实验) | 从 video expert hidden states 用 pooling 压缩为 K 个 tokens | K 个 plan tokens 作为 KV |
| **No-World** (下界) | 不做 video denoising | 无 video condition |

PLB-K 的实现方式（不需要改架构，只需在推理时做 pooling）：

```python
# 在 infer_joint 的 Stage 1 和 Stage 2 之间:
# 原始: video_pre_cond["tokens"] shape = [B, S_video, D]
# 压缩: 用 adaptive avg pooling 沿 seq 维度压缩

if plb_k is not None:
    video_tokens = video_pre_cond["tokens"]  # [B, S, D]
    # temporal-spatial adaptive pooling
    video_tokens = video_tokens.permute(0, 2, 1)  # [B, D, S]
    video_tokens = F.adaptive_avg_pool1d(video_tokens, plb_k)  # [B, D, K]
    video_tokens = video_tokens.permute(0, 2, 1)  # [B, K, D]
    video_pre_cond["tokens"] = video_tokens
    # 对应调整 freqs 和 attention mask
```

这个实验可以在 **推理时做**，不需要重新训练（尽管重新训练效果会更好）。

---

## 四、完整评估指标体系

### 4.1 Action Quality 指标（核心指标）

| 指标 | 定义 | 意义 | 计算方式 |
|------|------|------|---------|
| **Action MSE ↓** | 预测动作与 GT 动作的均方误差 | 动作精度 | `MSE(pred_action, gt_action)` 在 test set 上平均 |
| **Action MSE per Phase ↓** | 每个 phase 的 action MSE | 分阶段性能 | 按 9 个 phase 分组计算 MSE |
| **Relative Action Error (RAE) ↓** | 归一化后的动作误差 | 跨维度可比 | `\|pred - gt\| / \|gt\|` per dimension |
| **Action Cosine Similarity ↑** | 预测与 GT 方向一致性 | 动作方向正确性 | `cos(pred_action, gt_action)` |

### 4.2 Video/World Model Quality 指标

| 指标 | 定义 | 意义 | 计算方式 |
|------|------|------|---------|
| **Video Denoising Loss ↓** | 视频去噪 MSE | world model 预测质量 | Stage 1 的 `L_video` |
| **FVD (Fréchet Video Distance) ↓** | 生成视频与真实视频的分布距离 | 生成质量 | I3D feature space FVD |
| **PSNR ↑ / SSIM ↑** | 像素级重建质量 | 帧级预测精度 | decoded video vs GT |

### 4.3 Quality-Conditioning 专属指标（证明 QC 有效）

| 指标 | 定义 | 意义 | 计算方式 |
|------|------|------|---------|
| **Quality Separation Score ↑** | 不同 quality 条件下 latent 的可分离性 | QC 是否真的学到质量差异 | `d(z_{q=2}, z_{q=0}) / (σ_{q=2} + σ_{q=0})` |
| **QC Action MSE Gap ↓** | q=2 条件下的 MSE vs 无条件 MSE | quality conditioning 的提升 | `MSE_{uncond} - MSE_{q=2}` |
| **Quality-Conditioned FVD** | 不同 q 下的 FVD | 不同质量的视频差异 | 分别计算 FVD for q=0,1,2 |
| **Latent Quality Gradient** | q=0→1→2 时 latent 的有序变化 | quality 是否有序编码 | t-SNE + Spearman rank correlation |

**关键实验**: Quality Separation Experiment
```
对 test set 中的每个样本，分别用 q=0, q=1, q=2 条件生成 future latent，
然后计算:
1. Action MSE(q=0), Action MSE(q=1), Action MSE(q=2)
   期望: MSE(q=0) > MSE(q=1) > MSE(q=2) on expert test data
2. 对 expert test data 和 poor test data 分别测试
   期望: expert data 上 q=2 最好; poor data 上 q=0 最"准"（验证 conditioning 生效）
```

### 4.4 Progress-Adaptive 专属指标（证明 ProgFlow 有效）

| 指标 | 定义 | 意义 | 计算方式 |
|------|------|------|---------|
| **Phase-End Action MSE ↓** | 仅 phase 最后 20% 帧的 MSE | 关键操作精度 | MSE on frames where `progress > 0.8` |
| **Phase-Start Action MSE ↓** | 仅 phase 前 20% 帧的 MSE | 探索阶段精度 | MSE on frames where `progress < 0.2` |
| **Progress-MSE Correlation** | MSE 与 progress 的相关性 | 精度是否随进度提升 | Spearman(progress, -MSE) |
| **Effective Noise Level** | 训练时实际采样的噪声分布 | 验证 adaptive schedule | 可视化 t 的直方图 per progress bin |

**关键实验**: Progress Curve Analysis
```
将 test set 按 phase progress 分为 10 个 bin (0-0.1, 0.1-0.2, ..., 0.9-1.0)
画出 Action MSE vs Progress 的曲线
对比: baseline (flat schedule) vs ProgFlow (adaptive schedule)
期望: ProgFlow 在 progress > 0.5 区间有更低 MSE（因为在高 progress 区间
      做了更多低噪声训练）
```

### 4.5 PLB 瓶颈分析指标

| 指标 | 定义 | 意义 | 计算方式 |
|------|------|------|---------|
| **Action MSE vs K** | 不同 K 下的 action MSE | 最小必要 tokens 数 | sweep K=1,2,4,8,16,full |
| **Information Retention** | PLB tokens 保留了多少 video info | bottleneck 有效性 | 用 PLB tokens 尝试 decode video |
| **Inference Speedup** | PLB 相对 full-IDM 的加速比 | 实用性 | wall-clock time ratio |

### 4.6 综合对比实验矩阵

```
==========================================================================================================
实验 ID | 方法                              | QC | ProgFlow | 说明
==========================================================================================================
E0      | ACT baseline (no world model)     | -  | -        | 下界：纯动作预测
E1      | FastWAM-IDM baseline              | ❌ | ❌       | 基线：原版 IDM
E2      | FastWAM-IDM + QC only             | ✅ | ❌       | 验证 quality conditioning
E3      | FastWAM-IDM + ProgFlow only       | ❌ | ✅       | 验证 progress-adaptive schedule
E4      | ProWAM (QC + ProgFlow)            | ✅ | ✅       | 完整方法
E5      | ProWAM + PLB-K ablation           | ✅ | ✅       | 信息瓶颈分析 (K=1,2,4,8)
E6      | ProWAM + CFG                      | ✅ | ✅       | QC + classifier-free guidance
==========================================================================================================
```

### 4.7 统计可信度

**关键**: 300 episodes 是否足够产生显著结果？

1. **5-fold cross-validation**: 300 episodes → 5 fold, 每 fold 240 train / 60 test
2. **每个实验跑 3 个 seed**: 报告 mean ± std
3. **显著性检验**: paired t-test 或 Wilcoxon signed-rank test, p < 0.05
4. **效果量报告**: Cohen's d

**预期统计功效**:
- 300 episodes × 平均 3000 frames/ep = ~900K 帧
- 每个 fold 的 test set 有 ~60 episodes × 3000 = ~180K 帧
- 以 action chunk 为单位（每 chunk ~32 帧），约 5600 test chunks/fold
- 这个量级足以检测 5% 以上的 MSE 改善

---

## 五、实施路线图

### Phase 0: Gate 验证（1-2 天）

**目的**: 在写任何代码之前，验证核心假设是否成立。

**Gate 0.1: Quality-Loss 相关性检验**
```bash
# 用已训练好的 baseline 模型
# 对 test set 每个 episode 计算平均 denoising loss
# 检查 loss 与 quality_level 的相关性
python scripts/gate0_quality_correlation.py \
    --checkpoint runs/ercp_idm/best.pt \
    --data data/ercp_300ep_fastwam_lerobot_cropped
```

如果 Spearman ρ(loss, quality) > 0.2 → QC 方案有信号基础，继续。
如果 ρ < 0.1 → QC 可能无效，需要重新考虑。

**Gate 0.2: Phase Progress 分布检验**
```python
# 统计不同 phase 的长度分布
# 如果同一 phase 在不同 episode 中长度差异 > 3x → ProgFlow 有意义
# 如果长度非常一致 → ProgFlow 收益可能很小
```

### Phase 1: 数据准备（3-5 天）

1. 为每个 episode 计算 quality_level 并存入 metadata
2. 为每帧计算 phase_progress 并存入 parquet/metadata
3. 验证 data loader 正确输出 `sample["quality_level"]` 和 `sample["phase_progress"]`

### Phase 2: QC 实现（5-7 天）

1. 添加 quality_embedding + quality_projector 到模型
2. 修改 training_loss 中 context 拼接
3. 修改 infer_joint 中强制 quality=2
4. 训练 E1 (baseline) 和 E2 (QC only)
5. 对比 Action MSE, Quality Separation Score

### Phase 3: ProgFlow 实现（3-5 天）

1. 修改 scheduler_continuous.py 添加 sample_training_t_progress
2. 修改 training_loss 使用 progress-aware 采样
3. 训练 E3 (ProgFlow only)
4. 对比 Phase-End MSE, Progress-MSE Correlation

### Phase 4: 完整 ProWAM + Ablations（5-7 天）

1. 训练 E4 (QC + ProgFlow)
2. 运行 PLB ablation (E5)
3. 可选: CFG 实验 (E6)
4. 收集所有指标，统计检验

### Phase 5: 可视化与论文写作（5-7 天）

1. t-SNE 可视化 quality-conditioned latent space
2. Progress-MSE 曲线图
3. PLB K vs MSE 曲线图
4. 生成视频对比 (q=0 vs q=2)
5. 论文写作

**总计: 约 4-5 周**

---

## 六、审稿风险预案

### 风险 1: "Quality conditioning 只是 label conditioning，没有创新"

**预案**:
- 强调这不是分类——这是 **生成模型的条件化**。模型不是预测 quality label，而是根据 quality 条件想象不同质量的未来
- 对比: conditional GAN / conditional diffusion 中 class label conditioning 是被广泛接受的技术，但在 WAM 领域从未被应用
- 展示 quality separation 实验：不同 q 条件生成的视频/latent 有可见的质量差异

### 风险 2: "Progress-adaptive schedule 只是换了个超参"

**预案**:
- 提供理论分析：手术操作的物理不确定性模型
- 关键消融：固定 shift=3.5 (平均值) vs adaptive shift → 如果固定值也能达到类似效果，说明是超参问题；如果 adaptive 明显更好，说明是 per-sample 适应的价值
- 展示 Progress-MSE Correlation 图：evidence that model precision naturally varies with progress

### 风险 3: "300 episodes 太少，结果不 convincing"

**预案**:
- 5-fold CV + 3 seeds + statistical tests
- 在 LIBERO 数据集上做 sanity check（不需要 quality annotation，但可以验证 ProgFlow）
- 强调 medical domain 数据稀缺性本身是 motivation

### 风险 4: "这只是 ERCP 特定的工程优化"

**预案**:
- 框架设计为 general：quality conditioning 适用于任何有质量标注的操作
- ProgFlow 适用于任何有 phase/stage 标注的 structured task
- Discussion 中讨论推广到其他手术（腹腔镜）、工业装配等

---

## 七、关键代码修改清单

| 文件 | 修改内容 | 难度 |
|------|---------|------|
| `fastwam_idm.py` | training_loss 添加 quality token 拼接 + progress-adaptive t 采样 | 中 |
| `fastwam_idm.py` | infer_joint 添加 quality=2 强制 + context 拼接 | 低 |
| `fastwam.py` | build_inputs 支持 quality/progress 字段透传 | 低 |
| `action_dit.py` | 添加 quality_embedding (可选放这里或放 fastwam 层) | 低 |
| `scheduler_continuous.py` | 新增 sample_training_t_progress 方法 | 低 |
| `robot_video_dataset.py` | 加载 quality_level + phase_progress | 中 |
| `fastwam_processor.py` | 透传新字段 | 低 |
| 新文件: `configs/task/ercp_prowam.yaml` | ProWAM 训练配置 | 低 |
| 新文件: `scripts/gate0_quality_correlation.py` | Gate 验证脚本 | 低 |
| 新文件: `scripts/evaluate_prowam.py` | 完整评估脚本 | 中 |

**总改动估计**: ~300-500 行新代码 + ~100 行修改

---

## 八、成功标准

| 里程碑 | 判断标准 |
|--------|---------|
| Gate 0 通过 | quality-loss Spearman ρ > 0.15; phase 长度变异系数 > 0.5 |
| QC 有效 | Action MSE(E2) < Action MSE(E1) by > 3%, p < 0.05 |
| ProgFlow 有效 | Phase-End MSE(E3) < Phase-End MSE(E1) by > 5% |
| ProWAM 完整方法 | Action MSE(E4) < Action MSE(E1) by > 5%, Quality Separation Score > 0.5 |
| PLB 有发现 | 存在 K* << full 使得 MSE(PLB-K*) < 1.1 * MSE(full) |
| 论文可投 | 以上至少 3 项成立 |
