# FastWAM 世界模型综合研究报告 - 第二部分

## 第二部分：FastWAM 整体算法框架

### 1. 训练流程

#### 1.1 数据准备

**数据加载** (`src/fastwam/datasets/lerobot/robot_video_dataset.py`):
- 支持 LeRobot 格式的视频-动作数据
- 每个样本包含：视频帧、动作序列、文本指令、专有感受信息

**数据处理** (`src/fastwam/datasets/lerobot/processors/fastwam_processor.py`):
- 视频编码：通过 VAE 编码为 latent 空间
- 动作处理：归一化、相对动作转换
- 文本编码：T5 文本编码器生成 context embedding
- 专有感受编码：线性投影到文本维度

#### 1.2 损失函数设计

**视频损失** (行 456-493 in fastwam.py):
```python
loss_video = MSE(pred_video, target_video)
- 在 latent 空间计算
- 支持 padding mask（处理变长序列）
- 支持时间加权（diffusion scheduler 权重）
- 按帧平均
```

**动作损失** (行 597-608 in fastwam.py):
```python
loss_action = MSE(pred_action, target_action)
- 在动作空间计算
- 支持动作幅度加权（motion_magnitude_weighting）
- 支持 padding mask
- 可选的 per-sample 归一化
```

**总损失**:
```python
loss_total = lambda_video * loss_video + lambda_action * loss_action
```

#### 1.3 训练配置

**文件**: `configs/train.yaml`

关键参数:
- `batch_size`: 批大小
- `num_epochs`: 训练轮数
- `learning_rate`: 学习率（通常 1e-4）
- `gradient_accumulation_steps`: 梯度累积步数
- `max_grad_norm`: 梯度裁剪阈值
- `mixed_precision`: 混合精度（bf16/fp16/no）
- `lora`: LoRA 微调配置

#### 1.4 优化器和调度器

**优化器** (trainer.py 行 111-116):
```python
optimizer = torch.optim.AdamW(
    trainable_params,
    lr=learning_rate,
    weight_decay=weight_decay,
    betas=(0.9, 0.95),
)
```

**学习率调度器** (trainer.py 行 122-126):
- 5% 预热步数
- 余弦退火衰减
- 支持多个调度器组合

#### 1.5 分布式训练

**框架**: Accelerate + DeepSpeed ZeRO

**配置** (trainer.py 行 59-75):
- 梯度累积步数
- 混合精度设置
- ZeRO 优化阶段
- 多 GPU 同步

### 2. 推理流程

#### 2.1 FastWAM 推理 (infer_action)

**步骤**:
1. 编码输入图像为第一帧 latent
2. 预填充视频 K/V 缓存
3. 构建注意力掩码
4. 迭代去噪动作：
   ```python
   for timestep in inference_schedule:
       pred_action = _predict_action_noise_with_cache(
           latents_action, timestep, context, video_kv_cache
       )
       latents_action = scheduler.step(pred_action, timestep, latents_action)
   ```
5. 返回最终动作

**推理优化**:
- K/V 缓存避免重复计算视频表示
- 第一帧固定保证初始一致性
- 支持 tiled VAE 编码处理大分辨率

#### 2.2 FastWAMJoint 推理 (infer_action)

**步骤**:
1. 编码第一帧为 latent
2. 初始化视频和动作 latent
3. 联合迭代去噪：
   ```python
   for timestep in inference_schedule:
       pred_video, pred_action = _predict_joint_noise(
           latents_video, latents_action, timestep, context
       )
       latents_video = video_scheduler.step(pred_video, timestep, latents_video)
       latents_action = action_scheduler.step(pred_action, timestep, latents_action)
       latents_video[:, :, 0:1] = first_frame_latents  # 固定第一帧
   ```
4. 返回最终动作

#### 2.3 FastWAMIDM 推理 (infer_joint)

**Stage 1: 视频去噪**
```python
for timestep in video_inference_schedule:
    pred_video = video_expert(latents_video, timestep, context)
    latents_video = video_scheduler.step(pred_video, timestep, latents_video)
    latents_video[:, :, 0:1] = first_frame_latents
```

**Stage 2: 动作生成**
```python
video_kv_cache = mot.prefill_video_cache(latents_video)
for timestep in action_inference_schedule:
    pred_action = _predict_action_noise_with_cache(
        latents_action, timestep, context, video_kv_cache
    )
    latents_action = action_scheduler.step(pred_action, timestep, latents_action)
```

### 3. 模型架构

#### 3.1 视频专家 (Video Expert)

**基础模型**: Wan2.2-TI2V-5B

**配置参数**:
```yaml
video_dit_config:
  patch_size: [1, 2, 2]
  in_dim: 48
  hidden_dim: 3072
  ffn_dim: 14336
  freq_dim: 256
  text_dim: 4096
  out_dim: 48
  num_heads: 24
  attn_head_dim: 128
  num_layers: 30
  video_attention_mask_mode: "first_frame_causal"
  action_conditioned: false
```

**关键特性**:
- 第一帧因果掩码：第一帧可以自注意，后续帧只能关注前面的帧
- 不接收动作条件（action_conditioned=false）
- 支持 VAE embedding 融合

#### 3.2 动作专家 (Action Expert)

**架构**: 轻量级 DiT

**配置参数**:
```yaml
action_dit_config:
  action_dim: 7  # 动作维度
  hidden_dim: 1024
  ffn_dim: 4096
  num_heads: 24
  attn_head_dim: 128
  num_layers: 30
  text_dim: 4096
  freq_dim: 256
```

**关键特性**:
- 与视频专家共享层数和头数
- 支持文本条件化
- 支持专有感受条件化

#### 3.3 VAE 编码器

**作用**: 将视频帧编码为紧凑的 latent 表示

**参数**:
- `z_dim`: latent 通道数（48）
- `temporal_downsample_factor`: 时间下采样因子
- `upsampling_factor`: 空间上采样因子

#### 3.4 文本编码器

**模型**: T5 (Wan2.1-T2V-1.3B)

**特性**:
- 预计算文本 embedding 缓存
- 支持 padding mask
- 可选的零填充处理

### 4. 扩散调度器

**文件**: `src/fastwam/models/wan22/schedulers/scheduler_continuous.py`

**类**: `WanContinuousFlowMatchScheduler`

**关键参数**:
- `num_train_timesteps`: 训练时间步数（1000）
- `shift`: 时间移位参数（5.0）

**关键方法**:
- `sample_training_t()`: 采样训练时间步
- `add_noise()`: 添加噪声
- `training_target()`: 计算训练目标
- `training_weight()`: 计算时间步权重
- `build_inference_schedule()`: 构建推理时间表
- `step()`: 单步去噪

### 5. LoRA 微调

**文件**: `src/fastwam/models/wan22/lora.py`

**特性**:
- 在 DiT 块中注入 LoRA
- 支持选择性冻结基础权重
- 大幅减少可训练参数

**配置示例**:
```yaml
lora:
  enabled: true
  experts:
    video:
      enabled: true
      target_modules: ["q_proj", "v_proj"]
      r: 8
    action:
      enabled: true
      target_modules: ["q_proj", "v_proj"]
      r: 8
```

### 6. 数据流总结

```
输入数据
  ↓
数据加载 (LeRobot Dataset)
  ↓
数据处理 (FastWAM Processor)
  - 视频 → VAE 编码 → latent
  - 动作 → 归一化 → 动作 token
  - 文本 → T5 编码 → context embedding
  ↓
批处理
  ↓
模型前向传播
  - 视频 latent + 动作 token → MoT
  - 输出：pred_video, pred_action
  ↓
损失计算
  - video_loss + action_loss
  ↓
反向传播 + 优化器更新
  ↓
检查点保存
```
