# FastWAM 世界模型综合研究报告 - 完整索引

## 报告结构

本综合研究报告分为以下部分：

### 📋 主要文档

1. **FastWAM_comprehensive_report_summary.md** (执行摘要)
   - 核心发现总结
   - 三种范式对比表
   - 关键技术创新
   - 快速开始指南
   - 文件位置速查

2. **FastWAM_comprehensive_report_part1.md** (第一部分：三种范式)
   - FastWAM (Unconditioned) 范式详解
   - FastWAMJoint 范式详解
   - FastWAMIDM (Inverse Dynamics Model) 范式详解
   - MoT (Mixture of Tokens) 架构
   - 三种范式对比表

3. **FastWAM_comprehensive_report_part2.md** (第二部分：算法框架)
   - 训练流程详解
   - 推理流程详解
   - 模型架构详解
   - 扩散调度器
   - LoRA 微调
   - 数据流总结

4. **FastWAM_comprehensive_report_part3.md** (第三部分：数据与综述)
   - 数据结构详解
   - LeRobot 数据格式
   - 数据处理流程
   - Awesome-WAM 综述
   - Gaze Region 内化框架

### 🔍 快速导航

#### 按主题查找

**三种范式对比**
- 推理速度: Part 1, Section 2.1-2.3
- 注意力掩码: Part 1, Section 2.1-2.3
- 推理流程: Part 2, Section 2.1-2.3
- 训练流程: Part 1, Section 2.3 (IDM only)

**模型架构**
- MoT 架构: Part 1, Section 4
- 视频专家: Part 2, Section 3.1
- 动作专家: Part 2, Section 3.2
- VAE 编码器: Part 2, Section 3.3
- 文本编码器: Part 2, Section 3.4

**训练和优化**
- 损失函数: Part 2, Section 1.2
- 优化器配置: Part 2, Section 1.4
- 分布式训练: Part 2, Section 1.5
- LoRA 微调: Part 2, Section 5

**数据处理**
- 数据目录: Part 3, Section 1
- LeRobot 格式: Part 3, Section 2
- 数据处理流程: Part 3, Section 3
- 数据统计: Part 3, Section 4
- 批处理: Part 3, Section 6

**推理优化**
- K/V 缓存: Part 2, Section 2.1-2.3
- 梯度检查点: Part 1, Section 4
- 第一帧固定: Part 2, Section 2.1-2.3

**Awesome-WAM 综述**
- WAM 分类体系: Part 3, Section 2
- FastWAM 位置: Part 3, Section 3
- 设计维度: Part 3, Section 4
- 评估协议: Part 3, Section 5

**Gaze Region 框架**
- 设计理念: Part 3, Section 5.1
- 实现方式: Part 3, Section 5.2
- 在 FastWAM 中的应用: Part 3, Section 5.3

#### 按文件查找

**核心模型**
- `fastwam.py`: Part 1, Section 2.1 + Part 2, Section 3.1
- `fastwam_joint.py`: Part 1, Section 2.2
- `fastwam_idm.py`: Part 1, Section 2.3
- `mot.py`: Part 1, Section 4
- `action_dit.py`: Part 2, Section 3.2

**训练和推理**
- `trainer.py`: Part 2, Section 1
- `runtime.py`: Part 2, Section 1 + Part 3, Section 5

**数据处理**
- `robot_video_dataset.py`: Part 3, Section 2
- `fastwam_processor.py`: Part 3, Section 3

**配置**
- `configs/model/`: Part 1, Section 2 + Part 2, Section 3
- `configs/data/`: Part 3, Section 5
- `configs/train.yaml`: Part 2, Section 1.3

### 📊 关键数据和表格

**三种范式对比** (Part 1, Section 3)
- 推理速度、内存占用、一致性、训练复杂度、因果关系

**模型参数** (Part 2, Section 3)
- 视频专家: hidden_dim=3072, num_heads=24, num_layers=30
- 动作专家: hidden_dim=1024, num_heads=24, num_layers=30

**数据集统计** (Part 3, Section 9)
- ERCP: 300 episodes, 224×224, 7D action
- LIBERO: 多个子集, 224×224, 7D action
- RoboTwin: 大规模, 384×384, 多摄像头

### 🎯 使用场景指南

**我想了解...**

1. **三种范式的区别**
   → 阅读 Part 1, Section 2 + Summary

2. **如何训练 FastWAM**
   → 阅读 Part 2, Section 1 + Summary 快速开始

3. **如何进行推理**
   → 阅读 Part 2, Section 2 + Part 1, Section 2

4. **数据格式和处理**
   → 阅读 Part 3, Section 1-6

5. **FastWAM 在 WAM 生态中的位置**
   → 阅读 Part 3, Section 2-3

6. **Gaze Region 框架的设计**
   → 阅读 Part 3, Section 5

7. **如何选择合适的范式**
   → 阅读 Summary 中的实验建议

8. **代码级别的实现细节**
   → 查看各部分的代码片段和行号引用

### 🔗 交叉引用

**FastWAM 范式**
- Unconditioned: Part 1 Section 2.1, Part 2 Section 2.1
- Joint: Part 1 Section 2.2, Part 2 Section 2.2
- IDM: Part 1 Section 2.3, Part 2 Section 2.3

**MoT 架构**
- 定义: Part 1 Section 4
- 使用: Part 2 Section 2.1-2.3
- 实现: Part 1 Section 4

**损失函数**
- 定义: Part 2 Section 1.2
- 使用: Part 2 Section 1.1
- 代码: Summary 中的代码片段

**数据流**
- 概览: Part 2 Section 6
- 详细: Part 3 Section 1-6

### 📝 代码行号索引

**注意力掩码**
- Unconditioned: fastwam.py 444-454
- Joint: fastwam_joint.py 29-49
- IDM: fastwam_idm.py 21-57

**推理方法**
- Unconditioned infer_action: fastwam.py 963-1105
- Joint infer_action: fastwam_joint.py 96-236
- IDM infer_joint: fastwam_idm.py 280-463

**训练方法**
- FastWAM training_loss: fastwam.py 495-625
- IDM training_loss: fastwam_idm.py 59-238

**数据处理**
- build_inputs: fastwam.py 324-430
- FastWAMProcessor: fastwam_processor.py

**模型创建**
- create_fastwam: runtime.py 76-169
- create_fastwam_joint: runtime.py 172-265
- create_fastwam_idm: runtime.py 268-363

### 🚀 快速参考

**三种范式选择**
```
实时应用 → Unconditioned (最快)
高精度任务 → Joint (最高一致性)
因果推理 → IDM (清晰因果关系)
```

**关键参数**
```
lambda_video: 视频损失权重 (默认 1.0)
lambda_action: 动作损失权重 (默认 1.0)
motion_magnitude_weighting: 动作幅度加权 (可选)
mot_checkpoint_mixed_attn: 梯度检查点 (默认 true)
```

**数据格式**
```
视频: [B, 3, T, H, W] → VAE → [B, z_dim, T, H_latent, W_latent]
动作: [B, T, action_dim]
文本: [B, L, text_dim]
专有感受: [B, T, proprio_dim]
```

### 📚 相关资源

**论文**
- FastWAM: arXiv:2603.16666
- Awesome-WAM: arXiv:2605.12090

**代码库**
- FastWAM: https://github.com/yuantianyuan01/FastWAM
- Awesome-WAM: https://github.com/OpenMOSS/Awesome-WAM

**数据集**
- LIBERO: https://huggingface.co/datasets/yuanty/LIBERO-fastwam
- RoboTwin: https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam

---

## 报告统计

- **总页数**: 约 50 页（分 4 个文档）
- **代码行数分析**: 1000+ 行代码审查
- **文件覆盖**: 30+ 个源文件
- **配置文件**: 10+ 个 YAML 配置
- **关键方法**: 50+ 个核心方法详解
- **代码片段**: 20+ 个关键代码示例

## 使用建议

1. **首次阅读**: 从 Summary 开始，获得整体认识
2. **深入学习**: 按主题阅读相应的部分
3. **实践参考**: 使用快速开始指南进行实验
4. **代码审查**: 使用行号索引快速定位源代码
5. **问题排查**: 使用交叉引用找到相关内容

---

**报告完成日期**: 2026-05-21
**分析工具**: Claude Code Research Agent
**语言**: 中文
**格式**: Markdown
**总字数**: 约 30,000 字
