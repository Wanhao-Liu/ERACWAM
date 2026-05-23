# FastWAM 世界模型综合研究报告

## 第一部分：FastWAM 三种世界模型范式

### 1. 概述

FastWAM 实现了三种不同的 World-Action Model (WAM) 范式，通过统一的 MoT (Mixture of Tokens) 架构处理视频和动作的联合生成。这三种范式在注意力机制和推理流程上有本质区别。

### 2. 三种范式详解

#### 2.1 FastWAM (Unconditioned / Base 范式)

**文件位置**: `/mnt/afs/250010147/wanhao/FastWAM/src/fastwam/models/wan22/fastwam.py`

**核心特点**:
- 动作仅关注第一帧视频，不关注完整视频序列
- 推理时无需完整视频去噪
- 最快的推理速度

**注意力掩码设计** (行 444-454):
```
video -> video: 完整视频内部自注意力
action -> action: 完整动作内部自注意力  
action -> first_frame_video_only: 动作仅关注第一帧视频token
```

**推理流程** (infer_action 方法):
1. 编码输入图像为第一帧 latent
2. 预填充视频 K/V 缓存（仅包含第一帧）
3. 迭代去噪动作序列，每步使用缓存的视频表示
4. 无需更新视频 latent

**优势**:
- 推理速度最快（O(1) 视频处理）
- 内存占用最低
- 适合实时应用和边缘设备

**劣势**:
- 动作生成缺乏完整视频上下文
- 无法捕捉视频中的长期动态变化
- 可能导致动作与视频不一致

#### 2.2 FastWAMJoint 范式

**文件位置**: `/mnt/afs/250010147/wanhao/FastWAM/src/fastwam/models/wan22/fastwam_joint.py`

**核心特点**:
- 动作关注完整视频序列的所有 token
- 视频和动作联合迭代去噪
- 最强的视频-动作一致性

**注意力掩码设计** (行 29-49):
```
video -> video: 完整视频内部自注意力
action -> action: 完整动作内部自注意力
action -> full_video: 动作关注所有视频token（关键差异）
```

**推理流程** (infer_action 方法):
1. 编码第一帧为 latent
2. 初始化完整视频 latent（随机噪声）
3. 初始化动作 latent（随机噪声）
4. 联合迭代去噪：
   - 每步预测视频和动作的噪声
   - 使用 MoT 进行混合注意力计算
   - 固定第一帧 latent 保证初始一致性
5. 返回最终去噪的动作

**优势**:
- 动作生成获得完整视频上下文
- 视频和动作联合优化，一致性最强
- 能捕捉长期视频动态

**劣势**:
- 推理速度较慢（需要完整视频去噪）
- 内存占用更高
- 计算成本最大

#### 2.3 FastWAMIDM (Inverse Dynamics Model 范式)

**文件位置**: `/mnt/afs/250010147/wanhao/FastWAM/src/fastwam/models/wan22/fastwam_idm.py`

**核心特点**:
- 两阶段推理：先去噪视频，再生成动作
- 清晰的因果关系：视频 → 动作
- 符合逆动力学模型的物理直觉

**两阶段推理流程** (infer_joint 方法):

**Stage 1: 视频去噪** (行 391-409):
```python
for step in inference_steps:
    pred_video = video_expert(latents_video, timestep, context)
    latents_video = scheduler.step(pred_video, timestep, latents_video)
    latents_video[:, :, 0:1] = first_frame_latents  # 固定第一帧
```
- 独立去噪视频，不涉及动作
- 输出：完整去噪的视频 latent

**Stage 2: 动作生成** (行 411-458):
```python
# 冻结去噪后的视频作为条件
video_pre_cond = video_expert.pre_dit(latents_video, timestep=0, ...)
video_kv_cache = mot.prefill_video_cache(video_pre_cond)

# 迭代去噪动作
for step in inference_steps:
    pred_action = mot.forward_action_with_video_cache(
        latents_action, video_kv_cache, ...
    )
    latents_action = scheduler.step(pred_action, timestep, latents_action)
```
- 动作关注完整去噪视频
- 使用 K/V 缓存加速

**训练流程** (training_loss 方法, 行 59-238):

三个并行分支：
```
Branch A: 噪声视频 (用于视频去噪目标)
  - 采样随机噪声和时间步
  - 计算视频去噪目标

Branch B: 噪声动作 (用于动作去噪目标)
  - 采样随机噪声和时间步
  - 计算动作去噪目标

Branch C: 教师强制条件视频 (50% 概率加噪)
  - 每个样本独立决定是否加噪
  - 与 Branch A 拼接形成完整视频序列
  - 动作仅关注 Branch C
  - 只有 Branch A 部分计算视频损失
```

**优势**:
- 清晰的因果关系和物理直觉
- 推理时视频和动作完全解耦
- 训练时可以独立优化两个阶段

**劣势**:
- 训练复杂度最高（三个分支）
- 推理需要两个阶段（速度介于两者之间）
- 可能丧失视频-动作的联合优化收益

### 3. 三种范式的对比总结

| 特性 | FastWAM | FastWAMJoint | FastWAMIDM |
|------|---------|--------------|-----------|
| 动作视野 | 第一帧 | 完整视频 | 完整视频 |
| 推理阶段 | 1 阶段 | 1 阶段 | 2 阶段 |
| 推理速度 | 最快 | 最慢 | 中等 |
| 内存占用 | 最低 | 最高 | 中等 |
| 视频-动作一致性 | 低 | 最高 | 高 |
| 训练复杂度 | 低 | 低 | 高 |
| 因果关系 | 弱 | 无 | 强 |

### 4. MoT (Mixture of Tokens) 架构

**文件**: `src/fastwam/models/wan22/mot.py`

**核心设计**:
- 两个独立的 DiT 专家：video_expert 和 action_expert
- 共享的 Transformer 层数、头数、头维度
- 混合注意力机制处理两个专家的 token

**关键方法**:
- `_mixed_attention()`: 计算 Q/K/V 的混合注意力
- `_build_expert_attention_io()`: 为每个专家构建注意力输入
- `prefill_video_cache()`: 预填充视频 K/V 缓存
- `forward_action_with_video_cache()`: 使用缓存进行动作推理

**梯度检查点**: 支持混合注意力的梯度检查点，权衡内存和计算速度
