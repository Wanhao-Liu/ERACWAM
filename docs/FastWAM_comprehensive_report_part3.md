# FastWAM 世界模型综合研究报告 - 第三部分

## 第三部分：数据结构详解

### 1. 数据目录组织

**主目录**: `/mnt/afs/250010147/wanhao/FastWAM/data/`

```
data/
├── libero_mujoco3.3.2/          # LIBERO 数据集
│   ├── libero_10_no_noops_lerobot/
│   ├── libero_goal_no_noops_lerobot/
│   ├── libero_object_no_noops_lerobot/
│   └── libero_spatial_no_noops_lerobot/
├── robotwin2.0/                 # RoboTwin 数据集
│   ├── data/
│   ├── meta/
│   ├── videos/
│   └── dataset_stats.json
├── ercp_300ep_fastwam_lerobot_cropped/  # ERCP 数据集
│   ├── meta/
│   │   └── info.json
│   ├── videos/
│   └── dataset_stats.json
├── raw/                         # 原始数据
│   └── episode_level_annotations/
│       ├── ercp_ep001.json
│       ├── ercp_ep002.json
│       └── ...
└── ...
```

### 2. LeRobot 数据格式

**数据集类**: `src/fastwam/datasets/lerobot/lerobot/lerobot_dataset.py`

**每个样本包含**:
```python
{
    "video": torch.Tensor,           # [3, T, H, W] RGB 视频帧
    "action": torch.Tensor,          # [T, action_dim] 动作序列
    "action_is_pad": torch.Tensor,   # [T] 动作 padding 掩码
    "image_is_pad": torch.Tensor,    # [T] 图像 padding 掩码
    "context": torch.Tensor,         # [L, text_dim] 文本 embedding
    "context_mask": torch.Tensor,    # [L] 文本掩码
    "proprio": torch.Tensor,         # [T, proprio_dim] 专有感受
}
```

### 3. 数据处理流程

**处理器**: `src/fastwam/datasets/lerobot/processors/fastwam_processor.py`

#### 3.1 视频处理

**步骤**:
1. 加载视频帧（PIL Image）
2. 调整大小到目标分辨率（如 224×224）
3. 转换为张量 [3, H, W]
4. 归一化到 [-1, 1]
5. 通过 VAE 编码为 latent

**输出**: `[B, z_dim, T, H_latent, W_latent]`

#### 3.2 动作处理

**步骤**:
1. 加载原始动作序列
2. 计算相对动作（可选）
3. 归一化到 [-1, 1]
4. 应用 delta_action_dim_mask（选择性维度）

**输出**: `[B, T, action_dim]`

#### 3.3 文本处理

**步骤**:
1. 加载任务描述文本
2. 通过 T5 编码器生成 embedding
3. 应用 padding mask
4. 零填充到最大长度

**输出**: `[B, L, text_dim]`, `[B, L]`

#### 3.4 专有感受处理

**步骤**:
1. 加载专有感受数据（如关节角度）
2. 归一化
3. 线性投影到文本维度

**输出**: `[B, T, text_dim]`

### 4. 数据统计

**文件**: `dataset_stats.json`

**内容**:
```json
{
    "action": {
        "mean": [...],      # 动作均值
        "std": [...],       # 动作标准差
        "min": [...],       # 最小值
        "max": [...]        # 最大值
    },
    "proprio": {
        "mean": [...],
        "std": [...]
    }
}
```

**用途**: 数据归一化和反归一化

### 5. 数据加载配置

**配置文件**: `configs/data/ercp_2cam.yaml`

```yaml
train:
  _target_: fastwam.datasets.lerobot.robot_video_dataset.RobotVideoDataset
  dataset_repo_id: ...
  split: train
  image_transforms:
    - _target_: torchvision.transforms.Resize
      size: [224, 224]
  processor:
    _target_: fastwam.datasets.lerobot.processors.fastwam_processor.FastWAMProcessor
    action_output_dim: 7
    proprio_output_dim: 7
    text_dim: 4096
  pretrained_norm_stats: null  # 首次运行设为 null
```

### 6. 批处理

**数据加载器**: PyTorch DataLoader

**关键参数**:
- `batch_size`: 批大小（通常 8-16）
- `num_workers`: 数据加载线程数
- `shuffle`: 是否打乱
- `drop_last`: 是否丢弃最后不完整的批

**采样器**: `ResumableEpochSampler`
- 支持训练中断恢复
- 保证分布式训练的数据一致性

### 7. 数据增强

**变换**: `src/fastwam/datasets/lerobot/transforms/`

**支持的变换**:
- `image.py`: 图像缩放、裁剪、归一化
- `rotation.py`: 旋转表示转换
- `relative_action.py`: 相对动作计算
- `action_state_merger.py`: 动作和状态合并

### 8. 数据验证

**检查项** (build_inputs 方法):
- 视频形状：`[B, 3, T, H, W]`，H/W 必须是 16 的倍数
- 视频时间步：`T % 4 == 1`
- 动作形状：`[B, T_action, action_dim]`
- 动作时间步：`T_action % (T-1) == 0`
- Context 形状：`[B, L, text_dim]`
- Padding mask 形状和值范围

### 9. 数据集统计

**ERCP 数据集**:
- 总样本数：300 个 episode
- 训练/验证分割：285/15（0.05 比例）
- 视频分辨率：224×224（2 摄像头）
- 动作维度：7（机械臂关节）
- 专有感受维度：7

**LIBERO 数据集**:
- 多个子集：10, goal, object, spatial
- 视频分辨率：224×224（2 摄像头）
- 动作维度：7

**RoboTwin 数据集**:
- 视频分辨率：384×384（3 摄像头）
- 大规模真实机器人数据

### 10. 数据预处理脚本

**文本 embedding 预计算**: `scripts/precompute_text_embeds.py`

**目的**: 加速训练，避免重复编码文本

**用法**:
```bash
python scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4
```

**输出**: 缓存的 T5 embedding

---

## 第四部分：Awesome-WAM 世界模型综述

### 1. 综述概览

**项目**: Awesome-WAM - World Action Models: The Next Frontier in Embodied AI

**论文**: arXiv:2605.12090

**特点**:
- 首个系统性的 WAM 综述
- 覆盖 60+ 个 WAM 方法
- 完整的架构分类体系
- 社区驱动的持续更新

### 2. WAM 架构分类

#### 2.1 级联 WAM (Cascaded WAM)

**定义**: 先生成视频，再从视频提取动作

**子类型**:

**A. 显式像素空间表示**
- 学习动作提取：UniPi, VLP, RoboEnvision, ThisAndThat, TesserAct, Gen2Act, Vidar, MVISTA-4D, SayDreamAct, Veo-Act, VAG, pi0.7
- 几何动作提取：AVDC, Im2Flow2Act, Dreamitate, 3DFlowAction, NovaFlow, LV-P, Dream2Flow, 4DGen, RIGVid

**B. 隐式潜在表示规划**
- ARDuP, VPP, VILP, LaPA, VideoPolicy, mimic-video, villa-X, S-VAM, OmniVTA, MWM

#### 2.2 联合 WAM (Joint WAM)

**定义**: 同时生成视频和动作

**A. 自回归生成**
- 显式解耦表示：GR-1, GR-2, GR-MG
- 统一离散表示：CoT-VLA, WorldVLA, F1, RynnVLA-002
- 预测潜在表示：VLA-JEPA

**B. 扩散生成**

**B1. 统一流 (Unified Stream)**
- 显式未来生成：PAD, VideoVLA, UWM, Cosmos Policy, DreamZero, GigaWorld-Policy, X-WAM
- 隐式未来预测：FLARE, FRAPPE

**B2. 多流 (Multi-Stream)**
- 交叉注意耦合：DUST, UD-VLA, Motus, CoVAR, LingBot-VA, LDA-1B, AdaWorldPolicy, AIM, DexWorldModel, MotuBrain
- 隐藏状态耦合：Act2Goal, DiT4DiT, Fast-WAM, WAV
- 共享表示：UVA, PhysGen

### 3. FastWAM 在 WAM 生态中的位置

**分类**: 多流扩散 WAM，隐藏状态耦合

**特点**:
- 两个独立的 DiT 专家（视频和动作）
- 通过 MoT 进行隐藏状态耦合
- 支持三种推理范式

**与其他方法的对比**:
- vs. Motus: FastWAM 支持多种推理范式，更灵活
- vs. DiT4DiT: FastWAM 的 IDM 范式提供清晰的因果关系
- vs. UWM: FastWAM 使用 MoT 而非简单拼接

### 4. WAM 的关键设计维度

#### 4.1 表示空间
- 像素空间：直接生成 RGB 视频
- 潜在空间：通过 VAE 编码
- 隐式表示：学习的特征空间

#### 4.2 条件化方式
- 文本条件：任务描述
- 图像条件：初始观察
- 动作条件：过去动作
- 专有感受条件：机器人状态

#### 4.3 生成方式
- 自回归：逐 token 生成
- 扩散：迭代去噪
- 流匹配：连续轨迹

#### 4.4 耦合方式
- 级联：顺序处理
- 交叉注意：显式交互
- 隐藏状态：隐式交互
- 共享表示：完全融合

### 5. 评估协议

**开环评估** (Open-Loop):
- 给定初始观察和任务
- 模型自主生成动作序列
- 评估最终状态与目标的距离

**闭环评估** (Closed-Loop):
- 每步获得真实观察反馈
- 模型根据反馈调整动作
- 更接近真实机器人控制

**指标**:
- 成功率 (Success Rate)
- 平均轨迹长度 (Average Trajectory Length)
- 视频质量 (PSNR, SSIM)
- 动作准确性

### 6. 训练数据

**数据来源**:
- 真实机器人演示：RoboTwin, LIBERO
- 模拟环境：CALVIN, MetaWorld
- 人类视频：YouTube, 互联网视频

**数据规模**:
- 小规模：< 1K episodes
- 中规模：1K - 100K episodes
- 大规模：> 100K episodes

**多任务学习**:
- 单任务：特定机器人和任务
- 多任务：多个机器人或任务
- 跨体现：不同机器人形态

### 7. 关键研究问题

**Q1: 是否需要测试时未来想象?**
- FastWAM 的核心问题
- 答案：不一定，取决于任务复杂度

**Q2: 显式 vs 隐式表示?**
- 显式：可解释性强，但可能不够灵活
- 隐式：灵活性强，但难以解释

**Q3: 级联 vs 联合?**
- 级联：模块化，易于调试
- 联合：一致性强，端到端优化

**Q4: 自回归 vs 扩散?**
- 自回归：快速，但可能累积误差
- 扩散：质量高，但推理慢

### 8. 未来方向

**短期**:
- 更高效的推理（KV 缓存、量化）
- 更好的长期规划
- 多模态条件化

**中期**:
- 真实机器人部署
- 在线学习和适应
- 跨体现泛化

**长期**:
- 通用具身 AI
- 自监督学习
- 因果推理和规划

---

## 第五部分：Gaze Region 内化框架

### 1. 设计理念

**问题**: 
- 传统方法使用裁剪/掩码作为额外推理时输入
- 或强制模型显式输出 bboxes
- 这些都增加了推理复杂度

**解决方案**:
- 在训练期间，使用 VLA 的隐藏视觉表示重建任务相关的"注视区域"
- 将"看正确的地方"内化为模型的学习表示
- 推理时无需额外输入或显式输出

### 2. 实现方式

**训练阶段**:
1. 从 VLA 的中间层提取隐藏表示
2. 使用这些表示重建任务相关的空间注意力图
3. 添加辅助损失：`L_gaze = MSE(reconstructed_gaze, target_gaze)`
4. 总损失：`L_total = L_action + λ * L_gaze`

**推理阶段**:
- 无需额外输入
- 模型自动关注相关区域
- 通过学习的表示实现

### 3. 在 FastWAM 中的应用

**当前状态**: 代码中未找到显式的 gaze region 实现

**可能的集成点**:
1. 在 ActionDiT 的隐藏层添加辅助头
2. 在 MoT 的混合注意力中添加空间加权
3. 在视频专家的特征图上添加注意力重建

**建议的实现**:
```python
class GazeRegionHead(nn.Module):
    def __init__(self, hidden_dim, spatial_size):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, spatial_size * spatial_size)
    
    def forward(self, hidden_states):
        # hidden_states: [B, T, hidden_dim]
        gaze_map = self.proj(hidden_states)  # [B, T, H*W]
        gaze_map = gaze_map.view(B, T, H, W)
        return torch.sigmoid(gaze_map)

# 在训练中
gaze_pred = gaze_head(action_expert_hidden)
gaze_loss = MSE(gaze_pred, target_gaze_map)
total_loss = action_loss + 0.1 * gaze_loss
```

### 4. 优势

- **推理效率**: 无需额外的裁剪/掩码处理
- **端到端学习**: 注意力机制自动学习
- **可解释性**: 可视化学习的注视区域
- **泛化性**: 学习的表示可能泛化到新任务

### 5. 挑战

- **标注成本**: 需要任务相关的空间标注
- **多任务学习**: 不同任务的注视区域差异大
- **验证困难**: 难以直接验证内化效果

---

## 总结

FastWAM 通过三种推理范式（Unconditioned、Joint、IDM）和统一的 MoT 架构，提供了灵活的 WAM 实现。在 Awesome-WAM 的分类体系中，FastWAM 属于多流扩散 WAM，通过隐藏状态耦合实现视频-动作的联合生成。Gaze Region 内化框架提供了一个有趣的方向，将空间注意力机制内化为模型的学习表示，有潜力提高推理效率和泛化性能。
