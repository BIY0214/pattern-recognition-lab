# Pattern Recognition Lab

**手写数字识别与人体动作质量分析：从NumPy算法实现到交互应用。**

Two interactive pattern-recognition projects, with explicit classifier implementations and reproducible experiments.

[数字识别 · 安装与实验](projects/digit-recognition/README.md) · [动作分析 · 安装与实验](projects/action-quality/README.md) · [代码入口](#实现与代码) · [运行](#在本地运行)

## 手写数字：画出来，看看模型如何判断

<img src="assets/demos/digit-interaction.gif" width="1120" alt="实际操作：逐笔写出数字7，使用标准MNIST全量MLP识别，查看规范化输入、类别得分和邻近样本">

实际运行的MLP将手写输入识别为 **7**。系统支持画布与图片上传、65个保存模型、同图双模型比较，以及从混淆矩阵回查错误样本。

**技术重点：** 自行实现HOG、PCA、SMO、反向传播及35种基础分类方法；比较特征、训练规模和数据分布对识别的影响。

[查看算法与研究结果 →](projects/digit-recognition/README.md) · [分类器实现](projects/digit-recognition/code/algorithms.py) · [扩展方法](projects/digit-recognition/code/algorithms_extended.py)

## 人体动作：对照视频，比较执行质量

<img src="assets/demos/action-comparison.gif" width="1120" alt="实际系统回放：左右显示参考与当前深蹲视频、叠加骨架，右侧比较QDA与MLP的执行质量判断">

真实研究数据片段在系统中回放：参考与当前视频并排显示，骨架随动作更新，右侧比较两个模型的判断。也支持摄像头、视频上传、自定义参考动作与错误样本回放。

**技术重点：** 从骨架提取几何与时序特征，实现25类基础方法、29种配置；用未见人员测试与留一人员实验研究泛化。预训练MediaPipe负责姿态估计，质量分类器由本项目训练。

[查看系统与研究结果 →](projects/action-quality/README.md) · [分类器实现](projects/action-quality/code/classifiers.py) · [时序网络](projects/action-quality/code/neural.py)

## 实现与代码

| 关注点 | 实际实现 | 从这里开始 |
|---|---|---|
| 算法与优化 | SVM/SMO、概率判别、树与集成、原型与子空间、SRC/CRC、MLP；动作项目另含CNN/RNN | [数字算法](projects/digit-recognition/code/algorithms_extended.py) / [动作算法](projects/action-quality/code/additional_classifiers.py) |
| 输入表示 | 图像归一化、HOG、训练集拟合的PCA；骨架角度、相对位置与时序表示 | [图像特征](projects/digit-recognition/code/features.py) / [动作特征](projects/action-quality/code/features.py) |
| 实验研究 | 验证集选参、特征消融、训练规模、扰动、跨来源/跨人员测试、逐样本错误分析 | [数字实验](projects/digit-recognition/code/expanded_analysis.py) / [动作实验](projects/action-quality/code/additional_studies.py) |
| 应用工程 | Flask推理接口、模型保存加载、双模型对照、混淆矩阵交互；摄像头姿态Worker与帧调度 | [数字应用](projects/digit-recognition/code/app.py) / [动作应用](projects/action-quality/code/app.py) |
| 数值验证 | 梯度与有限差分、SMO约束、概率密度、重构解、保存加载一致性 | [数字测试](projects/digit-recognition/code/tests) / [动作测试](projects/action-quality/code/tests) |

核心分类训练与预测使用NumPy实现，没有调用现成分类器。两套项目独立运行，保留各自的算法、特征与实验协议。

## 实验中值得看的结果

| 问题 | 真实观察 | 结果与记录 |
|---|---|---|
| 增加训练数据能改善多少？ | 同一MLP配置在MNIST上从6,000张训练的 **97.20%** 提升至60,000张训练的 **98.05%**；均测试官方10,000张 | [训练规模与配对错误](projects/digit-recognition/code/results/mnist_paired_scale.json) |
| 提升是否对每张图都成立？ | 扩大训练集纠正133个旧错误，同时引入48个新错误，净增85个正确预测 | [逐样本结果图](projects/digit-recognition/code/figures/mnist_paired_errors.png) |
| 换一批书写风格会怎样？ | 课程数据训练的MLP迁移到MNIST为 **74.32%**，说明本来源高准确率不等于跨来源泛化 | [跨来源实验](projects/digit-recognition/README.md#数据分布与失败结果) |
| 换一个人做动作会怎样？ | P05未见人员测试中，验证选定的深蹲QDA为 **70.32%**（283个视角观测）；不同动作、人员和方法差异明显 | [主实验与留一人员研究](projects/action-quality/README.md#数据与评价设计) |

<details>
<summary>展开：训练规模的逐样本分析图</summary>

<img src="projects/digit-recognition/code/figures/mnist_paired_errors.png" width="1000" alt="同一MNIST测试集上，扩大训练集前后的配对错误变化">

</details>

<details>
<summary>展开：动作系统的混淆矩阵与错误回放</summary>

<img src="projects/action-quality/code/figures/demo_errors.jpg" width="1000" alt="实际错误分析页：点击混淆矩阵筛选样本，回放参考与错误动作骨架">

</details>

## 在本地运行

两个项目均提供保存模型，原始数据需按各项目说明恢复；**克隆仓库并不等于已具备全部演示资源**。无需重新训练即可使用已保存模型。

| 项目 | 默认地址 | 安装、数据恢复与启动 |
|---|---|---|
| 手写数字识别 | `http://127.0.0.1:8765` | [运行说明](projects/digit-recognition/README.md#安装与运行)：可先恢复标准MNIST；课程原图需已有授权副本 |
| 动作质量分析 | `http://127.0.0.1:8880` | [运行说明](projects/action-quality/README.md#安装与运行)：恢复研究骨架，RGB示例另行提取；摄像头使用Chrome/Edge |

仓库包含源码、保存模型、实验记录和展示素材。个人课程报告、提交文件、原始数据和独立Python运行包保留在本地。数据来源与第三方组件见[素材说明](THIRD_PARTY_NOTICES.md)。本仓库保持 **Private**。
