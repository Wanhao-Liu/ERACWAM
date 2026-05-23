# FAR-WAM 综合评估分析
## 第三部分：技术设计与实验计划

---

## 11. 推荐方案：ProWAM + SAM-WAM 的技术设计

### 11.1 架构概览

```
┌─────────────────────────────────────────────────────────────┐
│                    推理流程 (ProWAM + SAM-WAM)               │
└─────────────────────────────────────────────────────────────┘

输入层:
  obs_t ──→ VAE Encoder ──→ first_frame_latent
  context ──→ T5 ──→ context_embedding
  phase_id ──→ Phase Embedding ──→ phase_token (PAEM)
  quality=2 ──→ Quality Embedding ──→ quality_token (QNH)

Stage 1: 视频去噪 (Video Expert)
  ┌──────────────────────────────────────┐
  │ Video Expert (with PAEM)             │
  │ - Phase modulation via AdaLN         │
  │ - K/V cache for efficiency           │
  └──────────────────────────────────────┘
           ↓
  video_pred_latent

Stage 2: 语义分析 (Semantic Analyzer) [NEW]
  ┌──────────────────────────────────────┐
  │ Semantic Analyzer                    │
  │ - Input: obs_t, video_pred_latent    │
  │ - Output: semantic_state             │
  │   {progress, risk, confidence}       │
  └──────────────────────────────────────┘
           ↓
  semantic_embedding

Stage 3: 动作去噪 (Action Expert)
  ┌──────────────────────────────────────┐
  │ Action Expert (with PAEM + SAM)      │
  │ - Phase modulation via AdaLN (PAEM)  │
  │ - Semantic guidance (SAM) [NEW]      │
  │ - Conditioned on video_pred          │
  └──────────────────────────────────────┘
           ↓
  action_pred

输出: action_pred
```

### 11.2 核心模块设计

#### 11.2.1 Semantic Analyzer

**文件**: `src/fastwam/models/wan22/semantic_analyzer.py` (新建)

```python
class SemanticAnalyzer(nn.Module):
    """
    从观测和预测的视频中提取语义状态。
    
    输出语义向量包含：
    - progress: 任务进度 [0, 1]
    - risk: 风险等级 [0, 1]
    - confidence: 预测置信度 [0, 1]
    """
    
    def __init__(self, hidden_dim: int = 1024, semantic_dim: int = 256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.semantic_dim = semantic_dim
        
        # 视觉编码器（可用预训练的 CLIP 或 DINOv2）
        self.visual_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
        )
        
        # 语义预测头
        self.semantic_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, semantic_dim),
            nn.GELU(),
            nn.Linear(semantic_dim, 3),  # [progress, risk, confidence]
            nn.Sigmoid(),  # 输出范围 [0, 1]
        )
        
        # 可选：用规则引擎增强
        self.use_rule_engine = True
    
    def forward(
        self,
        obs_latent: torch.Tensor,  # [B, hidden_dim, H, W]
        video_pred_latent: torch.Tensor,  # [B, hidden_dim, T, H, W]
    ) -> torch.Tensor:
        """
        Args:
            obs_latent: 当前观测的 VAE latent
            video_pred_latent: 预测的视频 latent
        
        Returns:
            semantic_state: [B, 3] (progress, risk, confidence)
        """
        # 空间池化
        obs_feat = obs_latent.mean(dim=(2, 3))  # [B, hidden_dim]
        video_feat = video_pred_latent.mean(dim=(2, 3, 4))  # [B, hidden_dim]
        
        # 编码
        obs_enc = self.visual_encoder(obs_feat)  # [B, hidden_dim//2]
        video_enc = self.visual_encoder(video_feat)  # [B, hidden_dim//2]
        
        # 融合
        combined = obs_enc + video_enc  # [B, hidden_dim//2]
        
        # 预测语义状态
        semantic_state = self.semantic_head(combined)  # [B, 3]
        
        # 可选：规则引擎调整
        if self.use_rule_engine:
            semantic_state = self._apply_rules(semantic_state)
        
        return semantic_state
    
    def _apply_rules(self, semantic_state: torch.Tensor) -> torch.Tensor:
        """
        应用领域知识规则。
        例如：如果 risk > 0.8，则 confidence 应该降低。
        """
        progress, risk, confidence = semantic_state.unbind(dim=1)
        
        # 规则 1: 高风险 → 低置信度
        confidence = confidence * (1.0 - 0.5 * risk)
        
        # 规则 2: 进度接近 1 → 风险可能增加
        risk = risk + 0.2 * progress
        risk = torch.clamp(risk, 0, 1)
        
        return torch.stack([progress, risk, confidence], dim=1)
```

#### 11.2.2 Semantic Guidance Adapter

**文件**: `src/fastwam/models/wan22/action_dit.py` (修改)

在 `ActionDiT.pre_dit` 中添加语义引导：

```python
def pre_dit(
    self,
    action_tokens: torch.Tensor,
    timestep: torch.Tensor,
    context: torch.Tensor,
    context_mask: Optional[torch.Tensor] = None,
    phase_id: Optional[torch.Tensor] = None,
    semantic_state: Optional[torch.Tensor] = None,  # [NEW]
) -> Dict[str, Any]:
    """
    Args:
        semantic_state: [B, 3] (progress, risk, confidence)
    """
    # ... 原有代码 ...
    
    # PAEM: Phase modulation (已有)
    if phase_id is not None:
        p_emb = self.phase_embedding(phase_id)
        p = self.phase_time_fuse(p_emb)
        p_mod = self.phase_projection(p).unflatten(1, (6, self.hidden_dim))
        t_mod = t_mod + p_mod
    
    # [NEW] SAM: Semantic modulation
    if semantic_state is not None:
        # 将语义状态投影到 modulation 空间
        s_emb = self.semantic_embedding(semantic_state)  # [B, semantic_dim]
        s = self.semantic_time_fuse(s_emb)  # [B, hidden_dim]
        s_mod = self.semantic_projection(s).unflatten(1, (6, self.hidden_dim))  # [B, 6, hidden_dim]
        
        # 与 phase modulation 融合
        t_mod = t_mod + s_mod * 0.5  # 权重可调
    
    # ... 其余代码 ...
    
    return {
        "tokens": tokens,
        "freqs": freqs,
        "t": t,
        "t_mod": t_mod,  # 现在包含 phase + semantic 调制
        "context": context_emb,
        "context_mask": context_attn_mask,
        "meta": {"batch_size": batch_size, "seq_len": seq_len},
    }
```

在 `ActionDiT.__init__` 中添加语义模块：

```python
# [NEW] Semantic modulation
self.semantic_embedding = nn.Sequential(
    nn.Linear(3, 128),  # 3 个语义维度
    nn.GELU(),
    nn.Linear(128, 256),
)
self.semantic_time_fuse = nn.Sequential(
    nn.Linear(256, hidden_dim),
    nn.SiLU(),
    nn.Linear(hidden_dim, hidden_dim),
)
self.semantic_projection = nn.Sequential(
    nn.SiLU(),
    nn.Linear(hidden_dim, hidden_dim * 6),
)
```

#### 11.2.3 推理流程集成

**文件**: `src/fastwam/models/wan22/fastwam_idm.py` (修改)

```python
def infer_joint(
    self,
    obs: torch.Tensor,
    context: torch.Tensor,
    context_mask: Optional[torch.Tensor] = None,
    phase_id: Optional[torch.Tensor] = None,
    use_semantic_guidance: bool = True,  # [NEW]
) -> torch.Tensor:
    """
    Args:
        use_semantic_guidance: 是否使用语义引导
    """
    batch_size = obs.shape[0]
    device = obs.device
    
    # Stage 1: 视频去噪
    video_latent = self._denoise_video(
        obs, context, context_mask, phase_id
    )
    
    # Stage 2: 语义分析 [NEW]
    semantic_state = None
    if use_semantic_guidance:
        obs_latent = self.video_expert.vae_encoder(obs)
        semantic_state = self.semantic_analyzer(
            obs_latent, video_latent
        )  # [B, 3]
    
    # Stage 3: 动作去噪（带语义引导）
    action = self._denoise_action(
        video_latent, context, context_mask, 
        phase_id, semantic_state
    )
    
    return action

def _denoise_action(
    self,
    video_latent: torch.Tensor,
    context: torch.Tensor,
    context_mask: Optional[torch.Tensor],
    phase_id: Optional[torch.Tensor],
    semantic_state: Optional[torch.Tensor],  # [NEW]
) -> torch.Tensor:
    """动作去噪，支持语义引导"""
    # ... 原有代码 ...
    
    # 在 action expert 的 pre_dit 调用中传递 semantic_state
    action_pre = self.action_expert.pre_dit(
        action_tokens=noisy_action,
        timestep=timestep_action,
        context=context,
        context_mask=context_mask,
        phase_id=phase_id,
        semantic_state=semantic_state,  # [NEW]
    )
    
    # ... 其余代码 ...
```

### 11.3 训练流程

**文件**: `src/fastwam/models/wan22/fastwam_idm.py` (修改 `training_loss`)

```python
def training_loss(self, sample: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """
    训练损失，包含 QNH + PAEM + SAM
    """
    # ... 原有代码（QNH + PAEM）...
    
    # [NEW] 计算语义标签
    # 从 ground truth 视频和动作计算语义状态
    with torch.no_grad():
        obs_latent = self.video_expert.vae_encoder(sample["obs"])
        video_latent = sample["video_latent"]  # ground truth
        semantic_label = self._compute_semantic_label(
            obs_latent, video_latent, sample["action"]
        )  # [B, 3]
    
    # [NEW] 语义分析器的前向
    semantic_pred = self.semantic_analyzer(obs_latent, video_latent)
    loss_semantic = F.mse_loss(semantic_pred, semantic_label)
    
    # ... 原有的 video 和 action 损失 ...
    
    # 总损失
    loss_total = (
        lambda_video * loss_video +
        lambda_action * loss_action +
        lambda_semantic * loss_semantic  # [NEW]
    )
    
    return {
        "loss": loss_total,
        "loss_video": loss_video,
        "loss_action": loss_action,
        "loss_semantic": loss_semantic,  # [NEW]
    }

def _compute_semantic_label(
    self,
    obs_latent: torch.Tensor,
    video_latent: torch.Tensor,
    action: torch.Tensor,
) -> torch.Tensor:
    """
    从 ground truth 计算语义标签。
    
    progress: 根据 action 的幅度估计
    risk: 根据 action 的方差估计
    confidence: 固定为 1.0（ground truth 总是可信的）
    """
    action_magnitude = torch.norm(action, dim=-1).mean(dim=1)  # [B]
    action_variance = action.var(dim=1).mean(dim=-1)  # [B]
    
    # 归一化到 [0, 1]
    progress = torch.clamp(action_magnitude / 0.5, 0, 1)
    risk = torch.clamp(action_variance / 0.1, 0, 1)
    confidence = torch.ones_like(progress)
    
    return torch.stack([progress, risk, confidence], dim=1)
```

---

## 12. 实验设计

### 12.1 实验矩阵

| ID | QNH | PAEM | SAM | 说明 |
|----|-----|------|-----|------|
| E0 | ❌ | ❌ | ❌ | FastWAM-IDM baseline |
| E1 | ✅ | ❌ | ❌ | QNH 单独 |
| E2 | ❌ | ✅ | ❌ | PAEM 单独 |
| E3 | ✅ | ✅ | ❌ | ProWAM (QNH+PAEM) |
| E4 | ❌ | ❌ | ✅ | SAM-WAM 单独 |
| E5 | ✅ | ✅ | ✅ | **ProWAM+SAM-WAM (完整)** |

### 12.2 核心指标

#### 主指标（Table 1）

| 指标 | 含义 | 计算方式 | 期望 |
|------|------|---------|------|
| **Action MSE ↓** | 整体动作预测精度 | 全 test set 上 MSE | E5 < E3 < E0 |
| **Phase-Boundary MSE ↓** | phase 切换附近的精度 | phase 边界 ±10 帧 | E5 最低 |
| **Expert-Episode MSE ↓** | expert 质量 episode 上的精度 | quality=2 的 test episodes | E5 最低 |
| **Per-Phase MSE** | 9 个 phase 各自的 MSE | 分 phase 报告 | E5 所有 phase 都改进 |

#### SAM-WAM 专属指标

| 指标 | 含义 | 计算方式 | 期望 |
|------|------|---------|------|
| **Semantic Prediction Accuracy** | 语义预测的准确性 | 与 ground truth 语义标签的相关性 | ρ > 0.7 |
| **Semantic-Guided Improvement** | 语义引导的改进幅度 | (MSE_E4 - MSE_E5) / MSE_E4 | > 5% |
| **Risk-Aware Robustness** | 高风险情况下的鲁棒性 | 在 risk > 0.7 的样本上的 MSE | E5 < E0 |
| **Confidence Calibration** | 置信度的校准性 | 预测置信度与实际准确性的一致性 | ECE < 0.1 |

#### 协同效应指标

| 指标 | 含义 | 期望结果 |
|------|------|---------|
| **Superadditivity Δ** | `MSE(E0)-MSE(E5)` vs `[MSE(E0)-MSE(E3)] + [MSE(E0)-MSE(E4)]` | Δ(E5) > Δ(E3) + Δ(E4) |
| **Semantic-Phase Interaction** | 语义信息与 phase 信息的交互 | 不同 phase 的语义分布应该不同 |

### 12.3 统计方法

- **5-fold CV**: 300 episodes → 240 train / 60 test per fold
- **3 seeds per experiment**: 报告 mean ± std
- **显著性**: paired t-test across folds, 报告 p-value
- **效果量**: Cohen's d
- **总 GPU 时间**: ~6 实验 × ~6h/实验 = ~36 GPU-hours on 2×H100

### 12.4 实验时间表

```
Week 1: 代码实现
  - Day 1-2: Semantic Analyzer 实现
  - Day 3-4: SAM 集成到 ActionDiT
  - Day 5: 训练脚本调试

Week 2: 基础实验
  - Day 1-2: E0 baseline 复现
  - Day 3-4: E1, E2, E3 训练
  - Day 5: 初步结果分析

Week 3: 完整实验
  - Day 1-2: E4, E5 训练
  - Day 3-4: 指标计算和可视化
  - Day 5: 论文初稿

Week 4: 分析和改进
  - Day 1-2: 深度分析（ablation, 可视化）
  - Day 3-4: 修改和重训
  - Day 5: 论文定稿
```

---

## 13. 代码改动量估算

| 文件 | 改动行数 | 内容 |
|------|---------|------|
| `semantic_analyzer.py` | 新建 ~150行 | SemanticAnalyzer 类 |
| `action_dit.py` | +40行 | SAM 模块（embedding + projection + pre_dit修改） |
| `fastwam_idm.py` | +50行 | 推理流程集成 + 训练损失修改 |
| `scheduler_continuous.py` | +25行 | QNH 采样（来自 ProWAM） |
| `robot_video_dataset.py` | +20行 | 加载 quality_level + phase_id |
| `configs/model/fastwam_idm_sam.yaml` | 新建 ~30行 | SAM 配置 |
| `scripts/gate0_verify.py` | 新建 ~50行 | Gate 0 验证脚本 |

**总计**: ~365 行核心代码改动

---

## 14. 论文贡献列表

1. **QNH (Quality-as-Noise-Horizon)** — 用数据质量限制训练噪声区间
2. **PAEM (Phase-Adaptive Expert Modulation)** — phase 通过 AdaLN 调制 action expert
3. **SAM (Semantic-Aware Modulation)** — 用语义状态引导动作生成 [NEW]
4. **ProWAM+SAM 协同** — 理论分析和实验验证三者的超加性组合效应
5. **ERCP WAM Benchmark** — 首个在真实 ERCP 数据上的多维度评估体系

---

**下一部分**: 最终建议、风险应对、论文定位
