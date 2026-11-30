# Pattern Recognition Lab

**从手写数字到人体动作：用NumPy实现分类算法，把实验研究做成可交互的系统。**

Two complete pattern-recognition projects: handwritten digit recognition and human-motion quality analysis. Explicit classifier implementations, controlled experiments, saved models, and working local applications.

[手写数字识别](projects/digit-recognition/README.md) · [动作质量识别](projects/action-quality/README.md) · [算法实现入口](#从哪里读代码) · [运行与数据](#运行与数据)

这个作品集连接了两个不同尺度的识别问题：一张数字图像如何被表示和分类，以及一段人体动作如何在不同人员、视角和执行方式下被比较。两个项目都保留了从特征计算、训练优化、实验评价到交互推理的完整过程。

| | 手写数字识别 · 期中项目 | 动作质量识别 · 期末项目 |
|---|---|---|
| 解决的问题 | 单个手写数字分类；书写方式和数据来源变化后的泛化 | 同一动作的执行质量分类；未见人员与视角变化后的表现 |
| 输入表示 | 图像归一化、HOG、训练集拟合的PCA | 18项动作特征、312维统计/空间表示、32×18时序表示 |
| 算法覆盖 | 35种基础方法，65个可选保存模型 | 25类基础方法、29种配置，87个保存模型 |
| 实验重点 | 特征消融、参数、训练规模、扰动、相似组隔离、跨来源迁移 | 按人员划分、留一人员、视角/分组对照、模型分歧与错误分析 |
| 可实际操作 | 手写/上传、模型切换、同图比较、混淆矩阵与样本回查 | 视频/摄像头、双模型比较、左右视频/骨架、错误回放与参考动作匹配 |

## 01 · 手写数字识别：从输入到判别依据

输入一张图后，系统先规范图像，再使用各模型保存的特征变换进行推理。界面同时展示规范化结果、类别得分和邻近训练样本，可以继续用同一输入比较两个模型。

<img src="projects/digit-recognition/code/figures/demo_studio.png" width="1000" alt="真实数字识别操作台：输入图像、类别得分、邻近训练样本和测试样本">

**实际识别操作台。** 左侧为输入，右侧为模型输出；下方可以选择真实测试样本。更完整的[MNIST操作页面](assets/screenshots/digit-workbench.jpg)和[错误分析页面](assets/screenshots/digit-errors.jpg)也已保留。

### 同一输入，观察模型分歧

<img src="projects/digit-recognition/code/figures/expansion_20261022/operation_compare.jpg" width="1000" alt="真实标签为3的同一图像：MLP预测8，RBF网络预测3，并显示候选类别和推理耗时">

这张实际界面中，真实标签为3，MLP预测8，RBF网络预测3。比较页保留相同输入，显示各自的候选类别与耗时，让模型差异落实到具体样本，而不只停留在总准确率上。

### 标准MNIST上的真实结果

| 模型 | 训练图像数 | 官方测试图像数 | 测试准确率 |
|---|---:|---:|---:|
| 最近类均值 | 6,000 | 10,000 | 91.14% |
| 距离加权kNN | 6,000 | 10,000 | 96.50% |
| Gaussian LDA | 6,000 | 10,000 | 94.94% |
| Softmax | 6,000 | 10,000 | 96.08% |
| MLP | 6,000 | 10,000 | 97.20% |
| MLP · 同一已选配置扩大训练规模 | 60,000 | 10,000 | **98.05%** |

6,000图像实验使用5,000拟合、1,000验证，再合并重训。60,000图像实验复用已选配置；最后两行比较训练规模。数值来自[受控MNIST记录](projects/digit-recognition/code/results/mnist_benchmark.json)和[全量MLP记录](projects/digit-recognition/code/results/mnist_full_scale.json)。

<img src="projects/digit-recognition/code/figures/mnist_paired_errors.png" width="1000" alt="同一MNIST测试集上的配对错误分析：133个错误被纠正、48个新错误产生">

扩大训练集后，模型纠正了133个原有错误，也产生了48个新错误，净增加85个正确预测。这项[逐样本配对分析](projects/digit-recognition/code/results/mnist_paired_scale.json)比只看0.85个百分点的变化更具体。扩展算法还包含原型、子空间、GMM、提升、ELM、SRC/CRC与NMF等不同分类思想；完整结果见[项目介绍](projects/digit-recognition/README.md)。

## 02 · 动作质量识别：从动作序列到错误回放

这个项目判断的是一次动作是否符合数据中的执行要求，而不只是识别“这是深蹲”。系统把骨架转换成关节角度、相对位置和时间变化，再比较生成模型、判别模型、重构方法与神经网络的表现。

<img src="assets/motion-replay.gif" width="1000" alt="两个真实P05深蹲测试片段：参考动作与标注偏差动作按归一化进度同步回放">

**真实测试片段的骨架动态对照。** 左侧参考样本2742、右侧偏差样本2748，均来自P05、机位1，按动作进度同步。动画由[可复现脚本](projects/action-quality/scripts/render_preview.py)读取原始骨架生成。

### 从混淆矩阵回到具体动作

<img src="projects/action-quality/code/figures/demo_errors.jpg" width="1000" alt="实际动作质量系统：深蹲QDA混淆矩阵、73个误判样本和左右骨架回放">

点击混淆矩阵中的“真实偏差→预测符合”单元格，可以筛选73个对应视角样本，再选择一个样本回放参考与本次骨架。完整的[视频识别工作台](assets/screenshots/action-workbench.jpg)和[错误回放页面](assets/screenshots/action-errors.jpg)展示了实际操作流程。

### 未见人员上的真实结果

主实验在P01–P03拟合，P04验证，合并P01–P04重训，最后测试P05。三个动作分别有299、283和266个测试视角观测。

| 方法 | 右臂侧平举 | 深蹲 | 右肩后伸 |
|---|---:|---:|---:|
| 原阶段验证选定模型¹ | 63.21% | 70.32% | 64.29% |
| LVQ | 64.21% | 57.24% | 65.04% |
| Student-t判别 | 70.57% | 62.19% | 68.42% |
| 核感知机 | 72.58% | 53.00% | 54.89% |
| 简单RNN | 59.53% | 49.12% | 59.77% |

¹ 三个动作分别为SVM、QDA和LDA，由原阶段验证集选出。新增方法单独记录，没有依据测试成绩重新选择这一行的模型。原始数值见[基础45次实验](projects/action-quality/code/results/benchmark.json)与[新增42次实验](projects/action-quality/code/results/additional_benchmark.json)。

<img src="projects/action-quality/code/figures/additional_loso.png" width="1000" alt="LVQ、Student-t和CRC的五折留一人员实验，展示不同人员间的性能变化">

系统也支持摄像头或上传视频、左右镜像显示、可见关节的局部对照，以及上传自定义参考视频后的时间约束DTW匹配。分类模型输出与参考相似度分开呈现；[详细功能与实现](projects/action-quality/README.md)说明了它们分别比较什么。

## 从哪里读代码

| 想了解的技术 | 手写数字项目 | 动作质量项目 |
|---|---|---|
| 图像/骨架表示与PCA | [features.py](projects/digit-recognition/code/features.py) | [features.py](projects/action-quality/code/features.py) |
| 基础分类器 | [algorithms.py](projects/digit-recognition/code/algorithms.py) | [classifiers.py](projects/action-quality/code/classifiers.py) |
| 原型、混合、提升、稀疏等方法 | [algorithms_extended.py](projects/digit-recognition/code/algorithms_extended.py) | [additional_classifiers.py](projects/action-quality/code/additional_classifiers.py) |
| 反向传播与时序网络 | [MLP实现](projects/digit-recognition/code/algorithms.py) | [MLP/CNN](projects/action-quality/code/neural.py)、[RNN](projects/action-quality/code/additional_classifiers.py) |
| 划分、选参、模型保存与评价 | [实验程序](projects/digit-recognition/code/experiments.py) | [实验程序](projects/action-quality/code/experiments.py) |
| 数值与梯度测试 | [核心与扩展测试](projects/digit-recognition/code/tests) | [数学与扩展测试](projects/action-quality/code/tests) |

分类训练与预测的核心逻辑自行实现。NumPy负责数组和线性代数，Flask连接前端与本地推理，Matplotlib生成实验图；MediaPipe只承担预训练姿态估计，与自行训练的动作质量分类器分开。

## 运行与数据

两个项目独立运行，默认端口分别为8765和8880：

- **[启动手写数字项目](projects/digit-recognition/README.md#安装与运行)**：手写、上传、标准MNIST、课程数据与模型对照。
- **[启动动作质量项目](projects/action-quality/README.md#安装与运行)**：恢复公开研究数据后，进行视频/摄像头识别与错误回放。

仓库包含两套源码、保存模型、研究记录和图表。数据集、个人录屏、课程报告和独立Python运行包保留在本地；项目说明分别列出了资源获取与无需数据即可运行的测试。两套算法目录独立，避免同名模块互相干扰。

## 仓库与素材

本仓库保持 **Private**。个人封面、姓名学号、完整课程报告与原始数据没有纳入Git。界面图均来自实际系统；数字与动作实验分别使用各自固定协议，结果不跨任务混排名。数据及第三方组件来源见[素材与组件说明](THIRD_PARTY_NOTICES.md)，未为项目代码额外指定开源许可证。
