# Pattern Recognition Lab

**手写数字识别与人体动作质量分析：从NumPy算法实现到交互应用。**

Two interactive pattern-recognition projects, with explicit classifier implementations and reproducible experiments.

[数字识别 · 安装与实验](projects/digit-recognition/README.md) · [动作分析 · 安装与实验](projects/action-quality/README.md) · [更多成果展示](#更多成果展示) · [代码入口](#实现与代码) · [运行](#在本地运行)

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

## 继续探索两套完整成果

| 项目 | 已保存成果 | 完整展示入口 |
|---|---|---|
| 手写数字识别 | 35种基础方法、65个界面模型；分类器内部、批量预测、训练、参数、规模、稳定性与错误分析 | [功能与研究图集](projects/digit-recognition/README.md#功能与研究图集) |
| 动作质量识别 | 25类基础方法、29种配置、87个模型；三个动作案例、人员/视角、误判类型、网络训练与参考匹配 | [动作案例与完整分析](projects/action-quality/README.md#动作案例与完整分析) |

### 从图片上传到模型内部


**实际图片上传识别。** 输入图像、规范化结果与模型输出在同一页面呈现。

<img src="projects/digit-recognition/code/figures/expansion_20261022/operation_upload.jpg" width="1000" alt="**实际图片上传识别。** 输入图像、规范化结果与模型输出在同一页面呈现。">


**决策树如何得到一个判断。** 展示真实图像经过的分裂节点、特征阈值与叶节点分布。

<img src="projects/digit-recognition/code/figures/cart_actual_path.png" width="1000" alt="**决策树如何得到一个判断。** 展示真实图像经过的分裂节点、特征阈值与叶节点分布。">


**随机森林如何汇总。** 逐棵树的输出与最终投票分布。

<img src="projects/digit-recognition/code/figures/forest_aggregation.png" width="1000" alt="**随机森林如何汇总。** 逐棵树的输出与最终投票分布。">

### 三种动作的实际阶段对照

上排参考、下排为对应真实样本，按10%、50%、90%的动作进度排列。


**右臂侧平举 · 样本1162**

<img src="projects/action-quality/code/figures/case_pose_1162.png" width="1000" alt="**右臂侧平举 · 样本1162**">


**深蹲 · 样本2748**

<img src="projects/action-quality/code/figures/case_pose_2748.png" width="1000" alt="**深蹲 · 样本2748**">


**右肩后伸 · 样本4266**

<img src="projects/action-quality/code/figures/case_pose_4266.png" width="1000" alt="**右肩后伸 · 样本4266**">

### 训练数据、随机划分与泛化


**不只比较算法，还改变训练规模。** 课程数据与MNIST分别记录，观察不同方法的数据利用情况。

<img src="projects/digit-recognition/code/figures/expansion_20261022/expanded_learning.png" width="1000" alt="**不只比较算法，还改变训练规模。** 课程数据与MNIST分别记录，观察不同方法的数据利用情况。">


**不只保留一次运行。** 通过重复划分的各次成绩、均值与波动展示稳定性。

<img src="projects/digit-recognition/code/figures/stability.png" width="1000" alt="**不只保留一次运行。** 通过重复划分的各次成绩、均值与波动展示稳定性。">

### 多模型在哪里意见不同


**深蹲模型分歧矩阵。** 在同一批测试输入上比较不同分类器的预测差异。

<img src="projects/action-quality/code/figures/model_disagreement_6.png" width="850" alt="**深蹲模型分歧矩阵。** 在同一批测试输入上比较不同分类器的预测差异。">

完整图集还包括GMM分量数、EM似然、MLP/CNN/RNN训练、逐类混淆、错误类型召回、计算代价与DTW受控验证。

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
| 换一批书写风格会怎样？ | 课程数据训练的MLP迁移到MNIST为 **74.32%**，说明本来源高准确率不等于跨来源泛化 | [跨来源实验](projects/digit-recognition/README.md#数据分布与相似样本) |
| 换一个人做动作会怎样？ | P05未见人员测试中，验证选定的深蹲QDA为 **70.32%**（283个视角观测）；不同动作、人员和方法差异明显 | [主实验与留一人员研究](projects/action-quality/README.md#数据与评价设计) |

## 更多成果展示

两个系统之外，项目还包括输入表示、分类器实现、训练实验和逐样本分析。下面按实际使用与研究过程展开；点击图片可查看原图。

[输入与特征](#输入与特征) · [预测与模型分歧](#预测与模型分歧) · [训练与算法比较](#训练与算法比较) · [消融与鲁棒性](#消融与鲁棒性) · [错误分析与动作回放](#错误分析与动作回放) · [跨人员与视角研究](#跨人员与视角研究) · [算法原理与计算代价](#算法原理与计算代价)

### 输入与特征

**同一张数字图像，如何变成分类器能够处理的表示。** 从原始BMP、裁剪与居中，到梯度方向、局部直方图和HOG向量，展示特征计算的具体中间结果。

<img src="projects/digit-recognition/code/figures/feature_pipeline.png" width="1000" alt="真实数字图像的预处理、梯度方向、cell直方图和HOG特征向量">

[图像与HOG实现](projects/digit-recognition/code/features.py) · [骨架特征实现](projects/action-quality/code/features.py)

### 预测与模型分歧

**批量预测不只给一个准确率。** 下图保留输入图像、真实标签与预测，能够直接检查具体数字的识别情况。

<img src="projects/digit-recognition/code/figures/expansion_20261022/prediction_results.png" width="650" alt="实际批量预测：逐张展示数字、真实标签和模型预测">

**同一输入交给两个模型。** 真实标签为3的样本，MLP预测为8、RBF网络预测为3。界面保留各自的候选得分与耗时，展示实际分歧。

<img src="projects/digit-recognition/code/figures/expansion_20261022/operation_compare.jpg" width="1000" alt="实际双模型比较：同一数字3被MLP判断为8、被RBF判断为3">

[批量与案例分析程序](projects/digit-recognition/code/expanded_analysis.py) · [更多识别功能](projects/digit-recognition/README.md#可以实际做什么)

### 训练与算法比较

**展示优化过程，也比较不同分类思想。** 数字项目记录了Softmax与MLP损失、感知机错分更新次数，以及不同训练规模下的MNIST训练曲线；动作项目另有时序RNN的训练记录。

<img src="projects/digit-recognition/code/figures/training_history.png" width="1000" alt="保存记录中的Softmax与MLP损失、感知机更新次数及MNIST训练曲线">

<img src="projects/action-quality/code/figures/additional_rnn_training.png" width="1000" alt="三个动作上简单RNN的实际训练与验证损失">

**扩展算法的实际结果。** 两个任务分别比较，保留各自的数据量与协议；不同训练规模在图中单独标识。

<table>
<tr><th>数字识别 · 标准MNIST</th><th>动作质量 · 深蹲</th></tr>
<tr>
<td width="50%"><img src="projects/digit-recognition/code/figures/expansion_20261022/mnist_comparison.png" width="560" alt="标准MNIST中不同基础与扩展方法的实际准确率，单独标注全量训练结果"></td>
<td width="50%"><img src="projects/action-quality/code/figures/additional_comparison_6.png" width="560" alt="深蹲未见人员测试中29个配置的真实比较"></td>
</tr>
</table>

[数字原始记录](projects/digit-recognition/code/results/expansion_20261022/mnist_benchmark.json) · [动作原始记录](projects/action-quality/code/results/additional_benchmark.json)

### 消融与鲁棒性

**保持分类器不变，检查输入表示的作用。** 对比像素、HOG与不同PCA维数，区分特征改变与分类器改变带来的影响。

<img src="projects/digit-recognition/code/figures/expansion_20261022/feature_ablation.png" width="1000" alt="数字识别的特征消融：像素、HOG、PCA维数与验证结果">

**输入出现变化时，哪些模型更容易受影响。** 平移、旋转、噪声等扰动下的真实结果按方法列出，体现准确率之外的稳定性。

<img src="projects/digit-recognition/code/figures/expansion_20261022/robustness.png" width="1000" alt="数字模型面对平移、旋转、噪声和形态变化的真实鲁棒性热图">

<details>
<summary>继续看：动作特征消融、参数研究与数字跨来源迁移</summary>

**动作表示的对照。** 三个动作分别比较特征组合，观察几何、位置与动态信息的作用。

<img src="projects/action-quality/code/figures/ablation.png" width="1000" alt="三个动作上不同特征组合的实际消融结果">

**参数选择过程。** 展示kNN、二次判别、Parzen与岭分类等配置在验证集上的变化。

<img src="projects/digit-recognition/code/figures/parameters.png" width="1000" alt="保存实验记录中的分类器参数与验证准确率">

**跨来源迁移。** 课程数据与MNIST双向迁移分别使用对应目标测试集，观察书写分布变化。

<img src="projects/digit-recognition/code/figures/expansion_20261022/cross_domain.png" width="1000" alt="课程数据与MNIST之间的双向泛化实验">

</details>

### 错误分析与动作回放

**从混淆矩阵找到具体样本。** 动作系统支持点击单元格筛选误判，再回放参考与当前骨架；图中为深蹲QDA的73个“真实偏差、预测符合”视角样本。

<img src="projects/action-quality/code/figures/demo_errors.jpg" width="1000" alt="实际错误分析工作台：深蹲QDA混淆矩阵、73个误判样本及双骨架回放">

**把动作差异放到时间中看。** 下方为P05、机位1的两个真实测试片段2742与2748，按归一化进度同步回放。

<img src="assets/motion-replay.gif" width="1000" alt="参考深蹲与偏差深蹲的真实骨架序列同步回放">

**数字项目也追踪每一次预测变化。** 扩大训练规模后，133个旧错误被纠正、48个新错误产生；总准确率提升的背后仍有样本层面的变化。

<img src="projects/digit-recognition/code/figures/mnist_paired_errors.png" width="1000" alt="MNIST训练规模变化后的配对错误分析与具体样本">

[数字错误分析完整页面](assets/screenshots/digit-errors.jpg) · [动作错误分析完整页面](assets/screenshots/action-errors.jpg) · [骨架动画重建程序](projects/action-quality/scripts/render_preview.py)

### 跨人员与视角研究

**换一个人，模型表现是否稳定。** LVQ、Student-t与CRC在五折留一人员实验中的结果，显示人员变化与方法差异。

<img src="projects/action-quality/code/figures/additional_loso.png" width="1000" alt="三种方法在三个动作、五个留出人员上的实际准确率">

<details>
<summary>继续看：观察角度、数据覆盖与分组方式</summary>

<img src="projects/action-quality/code/figures/viewpoint.png" width="1000" alt="不同视角条件下的动作质量识别实验">

<img src="projects/action-quality/code/figures/coverage.png" width="1000" alt="不同观察角度下的稳定关键点覆盖率及实际样本计数">

<img src="projects/action-quality/code/figures/grouping.png" width="1000" alt="动作数据在不同分组与划分条件下的实验对照">

[跨人员及补充研究程序](projects/action-quality/code/additional_studies.py) · [基础研究程序](projects/action-quality/code/analysis.py)

</details>

### 算法原理与计算代价

**原理与实际实现对应。** 除了结果，项目还用示意图解释近邻、判别、树模型和神经网络。下面展示原型/子空间的不同几何假设，以及MLP的前向与反向传播。

<img src="projects/digit-recognition/code/figures/expansion_20261022/prototype_geometry.png" width="1000" alt="原型学习与子空间分类的二维教学示意，不是实际测试成绩">

<details>
<summary>继续看：MLP、SVM、训练成本与无监督分析</summary>

<img src="projects/digit-recognition/code/figures/mlp_network.png" width="1000" alt="与实现对应的MLP结构、前向传播及反向传播示意">

<img src="projects/digit-recognition/code/figures/svm_margin.png" width="1000" alt="SVM分类间隔、支持向量及判别边界的教学示意">

**计算代价也是比较的一部分。** 将动作模型最终管线的拟合时间与P05测试Macro-F1放在一起看。

<img src="projects/action-quality/code/figures/cost_details.png" width="1000" alt="三个动作的最终管线拟合时间与P05 Macro-F1对照">

**无监督方法提供另一种观察角度。** K-means、FCM和GMM与真实类别的一致性作为补充研究单独评价。

<img src="projects/action-quality/code/figures/clustering.png" width="1000" alt="三个动作上聚类结果与真实标签的ARI比较">

</details>

## 在本地运行

两个项目均提供保存模型，原始数据需按各项目说明恢复；**克隆仓库并不等于已具备全部演示资源**。无需重新训练即可使用已保存模型。

| 项目 | 默认地址 | 安装、数据恢复与启动 |
|---|---|---|
| 手写数字识别 | `http://127.0.0.1:8765` | [运行说明](projects/digit-recognition/README.md#安装与运行)：可先恢复标准MNIST；课程原图需已有授权副本 |
| 动作质量分析 | `http://127.0.0.1:8880` | [运行说明](projects/action-quality/README.md#安装与运行)：恢复研究骨架，RGB示例另行提取；摄像头使用Chrome/Edge |

仓库包含源码、保存模型、实验记录和展示素材。个人课程报告、提交文件、原始数据和独立Python运行包保留在本地。数据来源与第三方组件见[素材说明](THIRD_PARTY_NOTICES.md)。本仓库保持 **Private**。
