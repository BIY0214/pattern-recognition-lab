# 手写数字识别与泛化研究

**图像表示、分类算法与交互推理的一条完整实现链。** 从手写画布或图片输入出发，经过归一化、HOG与PCA，再由自行实现的分类器输出结果，并可以回到原始测试样本分析错误。

[返回作品集首页](../../README.md) · [核心算法](code/algorithms.py) · [扩展算法](code/algorithms_extended.py) · [实验记录](code/results) · [功能与研究图集](#功能与研究图集)

## 可以实际做什么

| 操作 | 看到的结果 |
|---|---|
| 在画布书写或上传图片 | 输入图、规范化图、预测类别、各类别得分及邻近训练样本 |
| 保持输入不变，选择两个模型 | 两个预测、前三候选类别与各自推理耗时 |
| 切换课程数据与标准MNIST | 分别使用对应来源训练的模型，观察书写分布变化 |
| 点击混淆矩阵单元格 | 筛选该真实类别与预测类别对应的样本，重新送入模型 |
| 浏览实验分析 | 参数、训练历史、特征消融、鲁棒性、训练规模及扩展算法的真实记录 |

<img src="../../assets/demos/digit-interaction.gif" width="1120" alt="实际操作：画布写7，MLP预测7，并显示规范化输入与邻近训练样本">

*实际操作演示：逐笔输入 → 图像规范化 → 模型预测与得分。使用标准MNIST全量MLP；界面得分表示模型排序，不等同于校准后的正确概率。*

<img src="code/figures/expansion_20261022/operation_compare.jpg" width="1000" alt="同一真实标签3输入在MLP和RBF网络之间产生不同预测">

*同一图像上的模型差异：可以直接看到误判，而不是只展示正确样本。*

<details>
<summary>查看最新完整页面：MNIST识别结果与195个错误样本</summary>

<img src="../../assets/screenshots/digit-workbench.jpg" width="800" alt="全量MNIST MLP对真实数字8的实际推理结果">

<img src="../../assets/screenshots/digit-errors.jpg" width="800" alt="全量MLP在10000张官方测试图中的195个错误及完整混淆矩阵">

</details>

## 算法实现

原有18种基础方法扩展到35种；新增19个配置中，17个按本项目口径计为基础方法，OVR逻辑回归和随机傅里叶岭分类作为相关变体单列。65个模型文件对应界面中的可选模型；相似组隔离研究还单独保存对照模型。

| 方向 | 代表方法与具体实现 |
|---|---|
| 距离与原型 | 最近邻/kNN、加权kNN、类均值、类条件K-means原型、LVQ |
| 概率与子空间 | 高斯/伯努利/多项式朴素贝叶斯、LDA/QDA、Parzen、GMM、最近仿射子空间 |
| 线性判别 | Fisher、感知机/平均感知机、最小平方误差、Ho–Kashyap、Softmax、PA-I |
| 核方法 | 线性SVM、RBF-SVM与SMO、核岭、核感知机、核Fisher、随机傅里叶特征 |
| 集成 | 决策树、随机森林、Bagging、极端随机树、多类AdaBoost-SAMME、梯度提升 |
| 网络与重构 | MLP反向传播、RBF网络、ELM、SRC/FISTA、CRC、非负基重构 |

HOG、PCA、SMO、树的递归划分和网络梯度都能在源文件中逐步读到。NumPy提供数值运算，Pillow负责图像读写；没有以现成分类器代替核心训练和预测。

## 实验并非只有一张排行榜

### 标准MNIST与训练规模

| 配置 | 训练量 | 测试量 | 准确率 |
|---|---:|---:|---:|
| 加权kNN | 6,000 | 10,000 | 96.50% |
| MLP | 6,000 | 10,000 | 97.20% |
| RBF网络扩展配置 | 6,000 | 10,000 | 96.75% |
| 最近仿射子空间扩展配置 | 6,000 | 10,000 | 96.05% |
| MLP · 扩大训练规模 | 60,000 | 10,000 | **98.05%** |

扩展方法遵循各自验证选择并记录实际有效训练量，例如部分核方法使用受限字典，不能把所有配置都解释成相同计算预算。数值和设置见[基础MNIST](code/results/mnist_benchmark.json)、[扩展MNIST](code/results/expansion_20261022/mnist_benchmark.json)及[全量MLP](code/results/mnist_full_scale.json)。

<img src="code/figures/expansion_20261022/mnist_comparison.png" width="1100" alt="不同MNIST配置的真实测试结果，包含弱结果与全量训练设置">

### 数据分布与相似样本

课程数据上的高准确率，需要与标准MNIST和相似组隔离一起看。相似度阈值0.97的隔离实验有247张测试图，与主实验250张测试图是不同协议。SAMME在课程主测试中为70.00%，在该隔离测试中为52.63%；这类结果也完整保留。

跨来源实验中，课程数据训练的MLP迁移到MNIST为74.32%，MNIST训练后迁移到课程数据为97.60%。两个方向使用不同测试分布，反映的是迁移的不对称性，而不能拿二者的差值当同一测试集上的性能提升。

<img src="code/figures/expansion_20261022/cross_domain.png" width="1000" alt="课程数据与MNIST之间的双向迁移实验">

### 扰动、特征和错误变化

<img src="code/figures/expansion_20261022/robustness.png" width="1000" alt="平移、旋转与噪声条件下的真实鲁棒性实验">

特征消融比较不同表示和PCA维数；参数研究记录验证集选择；训练规模分析还追踪纠正了哪些错误、新增了哪些错误。相关入口为[expanded_analysis.py](code/expanded_analysis.py)、[保存的特征消融](code/results/expansion_20261022/feature_ablations.json)和[逐样本配对计数](code/results/mnist_paired_scale.json)。

## 功能与研究图集

[上传与界面](#上传与界面) · [表示与降维](#表示与降维) · [分类器内部](#分类器内部) · [训练与参数](#训练与参数) · [规模与稳定性](#规模与稳定性) · [分类与错误](#分类与错误)

### 上传与界面


**图片上传。** 载入实际数字图像后，查看规范化输入、MLP输出与类别得分。

<img src="code/figures/expansion_20261022/operation_upload.jpg" width="1000" alt="**图片上传。** 载入实际数字图像后，查看规范化输入、MLP输出与类别得分。">


**实验分析页面。** 在同一系统中读取已完成的扩展算法实验，查看配置、数据来源与结果。

<img src="code/figures/expansion_20261022/demo_expansion.png" width="1000" alt="**实验分析页面。** 在同一系统中读取已完成的扩展算法实验，查看配置、数据来源与结果。">

### 表示与降维


**HOG计算过程。** 从图像梯度、局部方向直方图到最终特征向量。

<img src="code/figures/feature_pipeline.png" width="1000" alt="**HOG计算过程。** 从图像梯度、局部方向直方图到最终特征向量。">


**PCA表示。** 二维投影观察类间分布，累计解释方差展示降维保留的信息。

<img src="code/figures/pca_representation.png" width="1000" alt="**PCA表示。** 二维投影观察类间分布，累计解释方差展示降维保留的信息。">


**特征消融。** 在对应验证协议中比较像素、HOG和PCA维数，分析表示与分类方法的配合。

<img src="code/figures/expansion_20261022/feature_ablation.png" width="1000" alt="**特征消融。** 在对应验证协议中比较像素、HOG和PCA维数，分析表示与分类方法的配合。">

### 分类器内部


**CART实际判别路径。** 将测试图像、真实/预测类别、逐节点特征阈值和叶节点分布联系起来。

<img src="code/figures/cart_actual_path.png" width="1000" alt="**CART实际判别路径。** 将测试图像、真实/预测类别、逐节点特征阈值和叶节点分布联系起来。">


**随机森林逐树投票。** 同一输入经过多棵树的类别输出，汇总为集成投票结果。

<img src="code/figures/forest_aggregation.png" width="1000" alt="**随机森林逐树投票。** 同一输入经过多棵树的类别输出，汇总为集成投票结果。">


**不同几何假设。** 用教学示意比较类均值、多个原型、LVQ与仿射子空间的分类思想。

<img src="code/figures/expansion_20261022/prototype_geometry.png" width="1000" alt="**不同几何假设。** 用教学示意比较类均值、多个原型、LVQ与仿射子空间的分类思想。">


**近邻投票。** 展示邻域、距离与类别决策的关系。

<img src="code/figures/knn_vote.png" width="1000" alt="**近邻投票。** 展示邻域、距离与类别决策的关系。">


**贝叶斯判别。** 用概率分布与决策区域解释生成模型如何得到分类边界。

<img src="code/figures/bayes_decision.png" width="1000" alt="**贝叶斯判别。** 用概率分布与决策区域解释生成模型如何得到分类边界。">


**Fisher投影。** 将类间分离与类内离散联系到判别方向。

<img src="code/figures/fisher_projection.png" width="1000" alt="**Fisher投影。** 将类间分离与类内离散联系到判别方向。">


**SVM间隔。** 展示判别超平面、支持向量和间隔约束。

<img src="code/figures/svm_margin.png" width="1000" alt="**SVM间隔。** 展示判别超平面、支持向量和间隔约束。">


**MLP网络。** 展示前向传播与反向传播的对应关系。

<img src="code/figures/mlp_network.png" width="1000" alt="**MLP网络。** 展示前向传播与反向传播的对应关系。">

[基础算法源码](code/algorithms.py) · [扩展算法源码](code/algorithms_extended.py)

### 训练与参数


**基础模型训练。** Softmax、MLP训练损失，感知机更新次数，以及两种训练规模下MNIST MLP的损失记录。

<img src="code/figures/training_history.png" width="1000" alt="**基础模型训练。** Softmax、MLP训练损失，感知机更新次数，以及两种训练规模下MNIST MLP的损失记录。">


**不同优化机制。** OVR逻辑回归、梯度提升、SAMME与GMM的真实训练记录；各子图纵轴分别对应各自目标。

<img src="code/figures/expansion_20261022/training_histories.png" width="1000" alt="**不同优化机制。** OVR逻辑回归、梯度提升、SAMME与GMM的真实训练记录；各子图纵轴分别对应各自目标。">


**GMM分量数。** 固定训练/验证划分比较类条件混合分量数量，展示实际验证结果。

<img src="code/figures/expansion_20261022/case_gmm_parameters.png" width="1000" alt="**GMM分量数。** 固定训练/验证划分比较类条件混合分量数量，展示实际验证结果。">


**分类器参数。** kNN、二次判别、Parzen和岭分类的验证结果随参数变化。

<img src="code/figures/parameters.png" width="1000" alt="**分类器参数。** kNN、二次判别、Parzen和岭分类的验证结果随参数变化。">


**MLP专项训练记录。** 查看保存模型中的迭代信息。

<img src="code/figures/expansion_20261022/case_mlp_training.png" width="1000" alt="**MLP专项训练记录。** 查看保存模型中的迭代信息。">

### 规模与稳定性


**基础方法学习曲线。** 改变每类训练图像数量，比较对应测试表现。

<img src="code/figures/learning_curve.png" width="1000" alt="**基础方法学习曲线。** 改变每类训练图像数量，比较对应测试表现。">


**扩展方法学习曲线。** 在课程数据与MNIST中分别记录训练规模变化。

<img src="code/figures/expansion_20261022/expanded_learning.png" width="1000" alt="**扩展方法学习曲线。** 在课程数据与MNIST中分别记录训练规模变化。">


**重复划分稳定性。** 同时查看各次运行结果、均值和波动，区分一次测试与稳定表现。

<img src="code/figures/stability.png" width="1000" alt="**重复划分稳定性。** 同时查看各次运行结果、均值和波动，区分一次测试与稳定表现。">


**扰动条件。** 观察位置、角度、噪声与形态变化对不同方法的影响。

<img src="code/figures/expansion_20261022/robustness.png" width="1000" alt="**扰动条件。** 观察位置、角度、噪声与形态变化对不同方法的影响。">

### 分类与错误


**批量预测。** 逐张展示真实输入和分类输出。

<img src="code/figures/expansion_20261022/prediction_results.png" width="850" alt="**批量预测。** 逐张展示真实输入和分类输出。">


**MNIST混淆矩阵。** 将总正确率分解到真实类别与预测类别。

<img src="code/figures/confusion_mnist_mlp.png" width="850" alt="**MNIST混淆矩阵。** 将总正确率分解到真实类别与预测类别。">


**GMM类别混淆。** 检查类条件密度模型在哪些类别之间混淆。

<img src="code/figures/expansion_20261022/case_gmm_confusion.png" width="850" alt="**GMM类别混淆。** 检查类条件密度模型在哪些类别之间混淆。">


**扩展方法的混淆对照。** 同时观察多个方法的逐类错误结构。

<img src="code/figures/expansion_20261022/expanded_confusions.png" width="850" alt="**扩展方法的混淆对照。** 同时观察多个方法的逐类错误结构。">


**训练规模前后的配对变化。** 对同一测试图像区分保持正确、纠正错误和新增错误。

<img src="code/figures/mnist_paired_errors.png" width="850" alt="**训练规模前后的配对变化。** 对同一测试图像区分保持正确、纠正错误和新增错误。">

[实验分析实现](code/expanded_analysis.py) · [固定实验与预测记录](code/results)

## 安装与运行

从仓库根目录进入项目，使用Python 3.13及记录中的依赖版本：

```bash
cd projects/digit-recognition
python -m pip install -r code/requirements.txt
```

**无需数据的算法检查**，从本项目目录执行：

```bash
cd code
python -m pytest tests/test_core.py tests/test_extended.py -q
```

该命令包含47项核心与扩展测试，覆盖梯度、SMO约束、矩阵等价式、极端输入、任意类别标签与模型保存/加载。

### 恢复图像资源

原始图像和处理缓存没有进入Git。项目中已有资源恢复脚本，不会重训或重写模型。从`projects/digit-recognition/`执行：

```bash
python scripts/prepare_resources.py --mnist
```

这会从CVDF官方镜像下载标准MNIST，核对既有SHA-256，按保存的索引和原始预处理重建缓存。只使用MNIST时，在界面切换到“标准MNIST模型”。

若拥有原课程数据，可使用`--course-source`指定原始BMP根目录；脚本会与已保存文件清单核对。也可用`--cache-dir`导入本人有权使用的两份完整处理缓存。完整界面检查：

```bash
python scripts/prepare_resources.py --check
python code/app.py --port 8765
```

浏览器打开 `http://127.0.0.1:8765`。没有课程数据时，不要选择课程来源的样本或错误浏览。标准MNIST恢复与课程数据恢复是两个独立步骤。

## 文件与继续阅读

- `code/algorithms.py`、`algorithms_extended.py`：分类器和优化过程。
- `code/features.py`：归一化、HOG、PCA和完整推理管线。
- `code/models/`：65个界面可选模型；模型为可信本地实验产物。
- `code/results/`：固定划分、基础研究与标准MNIST记录。
- `code/results/expansion_20261022/`：新增方法及隔离、消融、鲁棒性、迁移研究。
- `code/app.py`、`code/web/`：Flask接口和实际交互页面。

课程图像没有公开授权依据，因此原图不随仓库提供；相关模型和研究材料仅保存在本私人仓库中。标准MNIST来源及第三方说明见[仓库素材说明](../../THIRD_PARTY_NOTICES.md)。
