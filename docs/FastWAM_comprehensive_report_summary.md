# FastWAM 世界模型综合研究报告 - 执行摘要

## 研究概览

本报告对 FastWAM 项目进行了深入的代码级分析，涵盖三种世界模型范式、完整的算法框架、数据结构设计、Awesome-WAM 综述以及 Gaze Region 内化框架的设计理念。

## 核心发现

### 1. FastWAM 的三种范式

FastWAM 通过统一的 MoT (Mixture of Tokens) 架构实现了三种不同的 WAM 范式，在推理速度、内存占用和视频-动作一致性之间进行权衡：

| 范式 | 推理速度 | 内存占用 | 一致性 | 适用场景 |
|------|---------|---------|--------|---------|
| **Unconditioned** | 最快 | 最低 | 低 | 实时应用、边缘设备 |
| **Joint** | 最慢 | 最高 | 最高 | 高精度任务、离线规划 |
| **IDM** | 中等 | 中等 | 高 | 因果推理、两阶段系统 |

### 2. 关键技术创新

#### 2.1 MoT 架构
- 两个独立的 DiT 专家（视频和动作）
- 混合注意力机制处理跨专家交互
- K/V 缓存支持高效推理

#### 2.2 三种推理范式
- **Unconditioned**: 动作仅关注第一帧，推理时无需完整视频去噪
- **Joint**: 动作关注完整视频，视频和动作联合迭代去噪
- **IDM**: 两阶段推理，先去噪视频再生成动作，清晰的因果关系

#### 2.3 训练优化
- 支持 LoRA 微调，大幅减少可训练参数
- 梯度检查点支持大批量训练
- 分布式训练支持（Accelerate + DeepSpeed ZeRO）

### 3. 数据处理流程

```
原始数据 (LeRobot 格式)
  ↓
视频处理: 帧 → VAE 编码 → latent [B, z_dim, T, H_latent, W_latent]
动作处理: 序列 → 归一化 → [B, T, action_dim]
文本处理: 指令 → T5 编码 → [B, L, text_dim]
专有感受: 状态 → 投影 → [B, T, text_dim]
  ↓
批处理 (DataLoader)
  ↓
模型前向: MoT(video_latent, action_token, context)
  ↓
损失计算: L_total = λ_v * L_video + λ_a * L_action
  ↓
优化更新
```

### 4. Awesome-WAM 生态位置

FastWAM 在 Awesome-WAM 的分类体系中属于：
- **类型**: 多流扩散 WAM (Multi-Stream Diffusion WAM)
- **耦合方式**: 隐藏状态耦合 (Hidden-State Coupling)
- **生成方式**: 扩散模型 (Diffusion-based)
- **表示空间**: 潜在空间 (Latent Space)

与其他方法的对比：
- vs. Motus: FastWAM 提供更灵活的推理范式选择
- vs. DiT4DiT: FastWAM 的 IDM 范式提供更清晰的因果关系
- vs. UWM: FastWAM 使用 MoT 而非简单拼接，更高效

### 5. Gaze Region 内化框架

**核心理念**: 将"看正确的地方"内化为模型的学习表示，而非作为额外的推理时输入或显式输出。

**实现方式**:
1. 在训练期间，从 VLA 隐藏层提取表示
2. 重建任务相关的空间注意力图
3. 添加辅助损失约束
4. 推理时无需额外输入

**优势**:
- 推理效率高（无额外处理）
- 端到端学习
- 可解释性强（可视化注视区域）
- 泛化性好

## 文件位置速查

### 核心模型文件
- `src/fastwam/models/wan22/fastwam.py` - FastWAM 基础范式
- `src/fastwam/models/wan22/fastwam_joint.py` - Joint 范式
- `src/fastwam/models/wan22/fastwam_idm.py` - IDM 范式
- `src/fastwam/models/wan22/mot.py` - MoT 架构
- `src/fastwam/models/wan22/action_dit.py` - 动作专家

### 训练和推理
- `src/fastwam/trainer.py` - 训练循环
- `src/fastwam/runtime.py` - 模型创建和推理入口
- `scripts/train.py` - 训练脚本
- `scripts/precompute_text_embeds.py` - 文本 embedding 预计算

### 数据处理
- `src/fastwam/datasets/lerobot/robot_video_dataset.py` - 数据集加载
- `src/fastwam/datasets/lerobot/processors/fastwam_processor.py` - 数据处理
- `configs/data/` - 数据配置

### 配置文件
- `configs/model/fastwam.yaml` - Unconditioned 配置
- `configs/model/fastwam_joint.yaml` - Joint 配置
- `configs/model/fastwam_idm.yaml` - IDM 配置
- `configs/train.yaml` - 训练配置

### 评估
- `experiments/libero/run_libero_manager.py` - LIBERO 评估
- `experiments/robotwin/run_robotwin_manager.py` - RoboTwin 评估

## 关键代码片段

### 三种范式的注意力掩码差异

**Unconditioned** (fastwam.py 行 444-454):
```python
# action -> first_frame_video_only
mask[video_seq_len:, :first_frame_tokens] = True
```

**Joint** (fastwam_joint.py 行 47-48):
```python
# action -> full_video
mask[video_seq_len:, :video_seq_len] = True
```

**IDM** (fastwam_idm.py 行 54-56):
```python
# action -> cond_video_only
mask[cond_end:, noisy_end:cond_end] = True
```

### 损失函数

```python
# 视频损失
loss_video = MSE(pred_video, target_video) * video_weight

# 动作损失（支持幅度加权）
action_weights = build_action_loss_weights(action, action_is_pad, weighting_cfg)
loss_action = MSE(pred_action, target_action) * action_weights * action_weight

# 总损失
loss_total = lambda_video * loss_video + lambda_action * loss_action
```

## 实验建议

### 1. 范式选择
- **实时应用**: 使用 Unconditioned（最快）
- **高精度任务**: 使用 Joint（最高一致性）
- **因果推理**: 使用 IDM（清晰的因果关系）

### 2. 超参数调优
- `lambda_video` 和 `lambda_action`: 控制视频-动作平衡
- `motion_magnitude_weighting`: 强调高动作幅度的步骤
- `mot_checkpoint_mixed_attn`: 权衡内存和速度

### 3. 数据增强
- 支持多摄像头视角
- 支持不同分辨率
- 支持变长序列（通过 padding mask）

## 未来研究方向

### 短期
1. 实现 Gaze Region 内化框架
2. 支持更多的条件化方式（目标图像、轨迹等）
3. 优化推理速度（量化、蒸馏）

### 中期
1. 真实机器人部署验证
2. 跨体现泛化研究
3. 在线学习和适应

### 长期
1. 通用具身 AI 基础模型
2. 自监督学习方法
3. 因果推理和规划能力

## 结论

FastWAM 通过三种灵活的推理范式和统一的 MoT 架构，为世界模型研究提供了一个强大的基础。其在 Awesome-WAM 生态中的位置表明，多流扩散 WAM 是当前的研究热点。Gaze Region 内化框架提供了一个有趣的方向，将空间注意力机制内化为模型的学习表示，有潜力提高推理效率和泛化性能。

---

## 附录：快速开始

### 安装
```bash
conda create -n fastwam python=3.10 -y
conda activate fastwam
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128
pip install -e .
```

### 模型准备
```bash
mkdir -p checkpoints
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/checkpoints"
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/fastwam.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda --dtype bfloat16
```

### 训练
```bash
# 预计算文本 embedding
python scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4

# 训练
bash scripts/train_zero1.sh 8 task=libero_uncond_2cam224_1e-4
```

### 推理
```bash
python experiments/libero/run_libero_manager.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/libero_uncond_2cam224.pt
```

---

**报告生成日期**: 2026-05-21
**分析工具**: Claude Code Research Agent
**代码库**: FastWAM (https://github.com/yuantianyuan01/FastWAM)
