# FAR-WAM 综合评估分析
## 第二部分：替代方向与混合方案

---

## 7. 替代方向（2-3 个具体方案）

### 方向 1: SAM-WAM (Semantic-Aware Modulation WAM)

**核心思想**: 不用低级反馈（状态/偏差），而用**高级语义反馈**（任务进度、风险等级）来调制生成。

#### 7.1.1 技术设计

```
推理流程:
  Step 1: 初始动作生成
    a_0 = model.infer_action(obs_t, context)
  
  Step 2: 语义评估（无需执行）
    semantic_state = semantic_analyzer(obs_t, a_0)
    # 输出: {"progress": 0.3, "risk": 0.7, "phase_confidence": 0.9}
  
  Step 3: 语义引导的精化
    a_refined = model.infer_action_guided(
      obs_t, context, 
      semantic_guidance=semantic_state
    )
```

#### 7.1.2 实现方式

**新增模块**：
1. **Semantic Analyzer** — 从观测和动作预测语义状态
   - 输入：obs_t, predicted_action
   - 输出：semantic_embedding [B, semantic_dim]
   - 可用 CLIP/视觉编码器 + 规则引擎

2. **Semantic Guidance Adapter** — 将语义信息融入 context
   - 在 context 末尾追加 semantic_token
   - 类似 ProWAM 的 quality_token 机制

3. **Guided Denoising** — 在去噪过程中应用语义约束
   - 使用 energy-based guidance：
     ```
     pred_guided = pred + λ * ∇_x E(x, semantic_state)
     ```

#### 7.1.3 优势

- **无需执行反馈** — 推理时不需要真实执行
- **可解释性强** — 语义状态可视化
- **与 ProWAM 兼容** — 可以结合 QNH+PAEM
- **新颖性中等** — 语义引导是新的，但基于已知技术

#### 7.1.4 劣势

- **语义分析器的准确性** — 需要精确的语义标注
- **计算开销** — 需要额外的分析模块
- **在 ERCP 中的应用** — 手术语义定义困难

#### 7.1.5 新颖性评分

**0.55-0.65** — 中等新颖性

---

### 方向 2: DPM-WAM (Dual-Path Mixture WAM)

**核心思想**: 训练两个 action expert——一个用于**快速响应**（低延迟），一个用于**精确执行**（高精度）。推理时根据任务需求选择。

#### 7.2.1 技术设计

```
模型架构:
  ┌─────────────────────────────────────┐
  │ Video Expert (共享)                  │
  └──────────────┬──────────────────────┘
                 │
        ┌────────┴────────┐
        ▼                 ▼
  ┌──────────────┐  ┌──────────────┐
  │ Fast Expert  │  │ Precise      │
  │ (4 layers)   │  │ Expert       │
  │ (低延迟)     │  │ (30 layers)  │
  │              │  │ (高精度)     │
  └──────────────┘  └──────────────┘
        │                 │
        └────────┬────────┘
                 ▼
        ┌──────────────────┐
        │ Expert Selector  │
        │ (根据 phase)     │
        └──────────────────┘
```

#### 7.2.2 实现方式

**修改文件**: `action_dit.py`, `fastwam_idm.py`

```python
class DualPathActionExpert(nn.Module):
    def __init__(self, hidden_dim, action_dim, num_phases):
        super().__init__()
        # Fast path: 轻量级
        self.fast_expert = ActionDiT(
            hidden_dim=hidden_dim,
            num_layers=4,  # 轻量
            action_dim=action_dim,
        )
        # Precise path: 完整
        self.precise_expert = ActionDiT(
            hidden_dim=hidden_dim,
            num_layers=30,  # 完整
            action_dim=action_dim,
        )
        # Phase-based selector
        self.expert_selector = nn.Sequential(
            nn.Embedding(num_phases, 256),
            nn.Linear(256, 2),  # logits for [fast, precise]
        )
    
    def forward(self, action_tokens, timestep, context, phase_id):
        # 计算选择权重
        selector_logits = self.expert_selector(phase_id)  # [B, 2]
        selector_weights = F.softmax(selector_logits, dim=1)  # [B, 2]
        
        # 两个 expert 前向
        fast_out = self.fast_expert(action_tokens, timestep, context)
        precise_out = self.precise_expert(action_tokens, timestep, context)
        
        # 加权融合
        output = (
            selector_weights[:, 0:1] * fast_out +
            selector_weights[:, 1:2] * precise_out
        )
        return output
```

#### 7.2.3 训练策略

```python
# 训练时同时优化两个 expert
loss_fast = compute_loss(fast_out, target)
loss_precise = compute_loss(precise_out, target)

# 加权损失（鼓励 selector 学习）
loss_total = (
    selector_weights[:, 0] * loss_fast +
    selector_weights[:, 1] * loss_precise
)
```

#### 7.2.4 优势

- **灵活性高** — 可根据场景选择速度或精度
- **与 ProWAM 兼容** — 两个 expert 都可用 PAEM
- **新颖性中等** — 混合专家是已知的，但在 WAM 中的应用新
- **实验清晰** — 可以直接对标 FastWAM-IDM

#### 7.2.5 劣势

- **参数量增加** — 两个完整 expert
- **训练复杂度** — 需要平衡两个 expert
- **推理时仍需选择** — 不如单一模型简洁

#### 7.2.6 新颖性评分

**0.50-0.60** — 中等新颖性

---

### 方向 3: QAM-WAM (Quality-Aware Mixture WAM)

**核心思想**: 在 ProWAM 的基础上，进一步引入**质量预测器**，使模型能够**预测自己的预测质量**，并据此调整生成策略。

#### 7.3.1 技术设计

```
推理流程:
  Step 1: 标准 IDM 推理
    video_pred = video_expert.denoise(...)
    action_pred = action_expert.denoise(video_pred, ...)
  
  Step 2: 质量预测
    quality_pred = quality_predictor(
      video_pred, action_pred, context
    )
    # 输出: quality_score ∈ [0, 1]
  
  Step 3: 自适应精化
    if quality_pred < threshold:
      # 低质量 → 增加去噪步数或调整 guidance scale
      action_refined = action_expert.denoise_adaptive(
        video_pred, action_pred, 
        quality_score=quality_pred
      )
    else:
      action_refined = action_pred
```

#### 7.3.2 实现方式

**新增模块**：

```python
class QualityPredictor(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),  # [0, 1]
        )
    
    def forward(self, video_latent, action_latent, context):
        # 融合视频和动作特征
        combined = torch.cat([
            video_latent.mean(dim=(2, 3, 4)),  # [B, hidden_dim]
            action_latent.mean(dim=1),         # [B, hidden_dim]
        ], dim=1)
        quality_score = self.encoder(combined)  # [B, 1]
        return quality_score
```

**训练目标**：

```python
# 质量标签：根据 ground truth 动作与预测的 MSE
quality_label = 1.0 - torch.clamp(
    mse(action_pred, action_gt) / mse_threshold,
    0, 1
)

# 质量预测损失
loss_quality = F.mse_loss(quality_pred, quality_label)

# 总损失
loss_total = loss_action + loss_video + λ_q * loss_quality
```

#### 7.3.3 优势

- **自适应性强** — 模型知道自己的不确定性
- **与 ProWAM 深度整合** — 直接扩展 QNH 概念
- **新颖性中等** — 不确定性估计是已知的，但在 WAM 中的应用新
- **可解释性** — 质量分数可用于诊断

#### 7.3.4 劣势

- **质量标签的定义** — 如何定义"好的预测"
- **训练难度** — 需要精确的质量标注
- **推理开销** — 需要额外的预测器

#### 7.3.5 新颖性评分

**0.55-0.65** — 中等新颖性

---

## 8. 混合方案

### 8.1 ProWAM + SAM-WAM (推荐)

**组合方案**: 质量感知 + 语义引导

```
训练阶段:
  - 使用 QNH 限制噪声区间（质量感知）
  - 使用 PAEM 调制 phase 信息
  - 同时训练语义分析器

推理阶段:
  - 生成初步动作
  - 用语义分析器评估
  - 用语义引导精化
```

**优势**：
- 结合了 ProWAM 的训练时优化和 SAM-WAM 的推理时精化
- 新颖性提升到 0.65-0.75
- 与 ERCP 场景匹配（可以用内镜图像做语义分析）

**实验设计**：
```
E0: FastWAM-IDM baseline
E1: ProWAM (QNH+PAEM)
E2: SAM-WAM (语义引导)
E3: ProWAM + SAM-WAM (混合)
```

### 8.2 ProWAM + QAM-WAM (可选)

**组合方案**: 质量感知 + 质量预测

```
训练阶段:
  - 使用 QNH 限制噪声区间
  - 训练质量预测器

推理阶段:
  - 预测动作质量
  - 根据质量调整去噪步数
```

**优势**：
- 完全在 ProWAM 框架内
- 新颖性 0.60-0.70
- 实现相对简单

**劣势**：
- 与 SAM-WAM 相比，改进空间有限
- 质量预测的准确性难以保证

### 8.3 ProWAM + DPM-WAM (可选)

**组合方案**: 质量感知 + 双路径混合

```
模型架构:
  - 两个 action expert（快速和精确）
  - 都使用 PAEM 调制
  - 都使用 QNH 训练
  - 根据 phase 选择
```

**优势**：
- 灵活性最高
- 可以处理不同的 phase 需求

**劣势**：
- 参数量最多
- 训练最复杂
- 新颖性不如 SAM-WAM

---

## 9. 新颖性与可行性对标

```
方案                新颖性    可行性    推荐度
─────────────────────────────────────────
FAR-WAM             0.40      0.60      ❌ 不推荐
SAM-WAM             0.60      0.75      ✅ 推荐
DPM-WAM             0.55      0.70      ⚠️  可选
QAM-WAM             0.60      0.65      ⚠️  可选
ProWAM+SAM-WAM      0.70      0.70      ✅✅ 强烈推荐
ProWAM+QAM-WAM      0.65      0.75      ✅ 推荐
ProWAM+DPM-WAM      0.65      0.60      ⚠️  可选
```

---

## 10. 文献对标总结

### 10.1 SAM-WAM 的相关工作

**语义引导生成**：
- Ramesh et al. (2022) "Hierarchical Text-Conditional Image Generation with CLIP Latents" — 文本引导
- Nichol et al. (2022) "GLIDE: Towards Photorealistic Image Generation and Editing with Text-Guided Diffusion Models" — 多模态引导
- 新颖性：在 WAM 中首次用语义状态引导

**能量引导**：
- Xie et al. (2023) "Energy-based Diffusion Language Models for Text Generation" — 能量函数
- 新颖性：将能量引导应用于动作生成

### 10.2 DPM-WAM 的相关工作

**混合专家**：
- Shazeer et al. (2017) "Outrageously Large Neural Networks for Efficient Conditional Computation" — MoE
- Lepikhin et al. (2021) "GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding" — 大规模 MoE
- 新颖性：在 WAM 中应用 MoE 的速度-精度权衡

### 10.3 QAM-WAM 的相关工作

**不确定性估计**：
- Gal & Ghahramani (2016) "Dropout as a Bayesian Approximation" — MC Dropout
- Lakshminarayanan et al. (2017) "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles" — 集成
- 新颖性：在 WAM 中显式预测预测质量

---

**下一部分**: 技术设计、实验计划、最终建议
