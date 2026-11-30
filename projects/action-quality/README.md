# 动作完成质量分类与跨人员研究

**同样是深蹲，怎样区分不同的执行方式？** 本项目将视频中的人体骨架转换成可比较的几何与时序表示，自行训练分类器，并把参考视频、当前输入、模型判断和错误回放放进同一操作台。

[返回作品集首页](../../README.md) · [基础分类器](code/classifiers.py) · [新增分类器](code/additional_classifiers.py) · [时序网络](code/neural.py) · [动作案例与完整分析](#动作案例与完整分析)

<img src="../../assets/demos/action-comparison.gif" width="1120" alt="实际动作系统：参考与本次视频并排回放、叠加骨架，比较QDA与MLP判断">

*实际研究片段在系统中播放；左右为参考与当前输入，右侧为两个保存模型的真实输出。此处为数据集示例回放。*

[查看真实测试片段的纯骨架动态对照](../../assets/motion-replay.gif)

## 一次实际操作

1. **选择动作与两个模型。** 内置右臂侧平举、深蹲、右肩后伸；可选择真实片段，也可打开摄像头或上传动作视频。
2. **查看左右输入。** 参考视频在左，本次视频或摄像头在右，下方分别显示骨架；镜像只改变显示。
3. **记录一次动作。** 从自然起始姿态出发，完成动作，再结束录制，比较两个模型的判断。
4. **回到错误。** 点击混淆矩阵单元格，再点击样本，左右同步回放参考与本次骨架。
5. **比较自定义参考。** “＋ 添加更多动作…”支持上传参考视频，进行共同可见关节的时序匹配与差异片段分析。

<img src="code/figures/demo_errors.jpg" width="1100" alt="真实操作台中的混淆矩阵筛选、样本列表与配对骨架回放">

<details>
<summary>查看最新完整操作页面：视频工作台与错误回放</summary>

<img src="../../assets/screenshots/action-workbench.jpg" width="800" alt="真实视频、双模型预测与左右骨架的完整工作台">

<img src="../../assets/screenshots/action-errors.jpg" width="800" alt="筛选真实偏差被预测符合的73个样本并回放其中一个动作">

</details>

摄像头识别把MediaPipe推理放在Worker中，优先使用GPU，失败时回退CPU。一次只提交一帧，不堆积旧画面；未执行新推理的显示帧保留最近骨架。模型首次使用有预热。局部入镜时，仅比较共同可见且满足几何条件的关节；未形成完整分类表示时走局部对照，而不伪造完整分类结果。

## 从视频到分类器

```text
视频 / 摄像头
    ↓ 预训练姿态估计
33点骨架 + 可见性
    ↓ 髋中心平移、躯干尺度、近似朝向对齐
18项动作特征 / 312维统计与空间表示 / 32×18序列
    ↓ 训练集拟合变换
NumPy分类器 → 双模型判断 → 原始样本与错误回放
```

MediaPipe提供预训练人体姿态；质量分类器由本项目训练。角度参考匹配采用播放时钟约束的DTW，与监督分类的判断分开显示。

| 方法方向 | 实际实现 |
|---|---|
| 距离、概率与线性 | 类均值、加权kNN、高斯朴素贝叶斯、高斯判别、平均感知机、岭回归、Softmax、SVM |
| 原型、子空间和重尾 | LVQ、SOM分类、最近类子空间、类条件GMM、Student-t判别、PA-I |
| 集成与重构 | CART、随机森林、AdaBoost、逻辑梯度提升、SRC/FISTA、CRC |
| 网络 | ELM、RBF、MLP、时序CNN、简单RNN与显式时间展开梯度 |
| 另列的变体/对照 | QDA、核感知机、核Fisher、极端随机树；K-means/FCM/GMM聚类对照 |

计数为25类基础方法、29种配置、87个已保存模型。LDA/QDA按一个高斯判别家族、两个配置处理；参数候选不重复计数。基础45个模型与新增42个模型分别记录。

## 数据与评价设计

采用REHAB26-ViewAngles：5名人员、3种动作、3个同步机位，1665次物理动作重复形成4995个视角观测；按既定关键点规则保留4517个视角观测。主实验用P01–P03拟合、P04验证，合并P01–P04重训，最后评估P05，避免把同一人的同步视角随机分到训练和测试中。

| 方法 | 右臂侧平举 / 299观测 | 深蹲 / 283观测 | 右肩后伸 / 266观测 |
|---|---:|---:|---:|
| 原阶段验证选定模型：SVM / QDA / LDA | 63.21% | 70.32% | 64.29% |
| LVQ | 64.21% | 57.24% | 65.04% |
| Student-t判别 | 70.57% | 62.19% | 68.42% |
| 核感知机 | 72.58% | 53.00% | 54.89% |
| 简单RNN | 59.53% | 49.12% | 59.77% |

这张表展示不同方法，而不是依据测试集重新选出默认模型。界面默认模型保持基础阶段的验证选择。全部方法，包括弱结果、精确率/召回率/F1、混淆矩阵与运行时间，见[benchmark.json](code/results/benchmark.json)和[additional_benchmark.json](code/results/additional_benchmark.json)。

<img src="code/figures/additional_comparison_1.png" width="1000" alt="右臂侧平举的全部29配置真实比较">

### 为什么还需要留一人员和视角实验

单个P05测试不能代表所有人的变化。项目另保留基础45折和新增45折嵌套留一人员记录，每折都有独立的验证人员。特征消融、PCA、朝向/机位、物理重复分组及模型分歧分析，用于判断性能差异出现在哪个环节。

<img src="code/figures/additional_loso.png" width="1000" alt="不同人员上LVQ、Student-t、CRC的真实准确率变化">

<img src="code/figures/additional_rnn_training.png" width="1000" alt="新增RNN在验证与重训阶段保存的真实训练曲线">

较复杂的网络没有在所有动作上胜出；例如简单RNN的三个主测试结果均低于对应验证选定基线。重尾假设和核映射也表现出动作差异，因此同时报告人员变化、训练过程和计算代价，而不是用网络名称解释成绩。

## 动作案例与完整分析

[三个动作的阶段对照](#三个动作的阶段对照) · [时序与特征](#时序与特征) · [全部动作的模型比较](#全部动作的模型比较) · [模型分歧与错误类型](#模型分歧与错误类型) · [训练与选择](#训练与选择) · [人员视角与分组](#人员视角与分组) · [参考动作匹配](#参考动作匹配)

### 三个动作的阶段对照

每张图按10%、50%、90%的动作进度排列，上行为参考骨架、下行为所选真实样本。不同样本单独保留，便于观察执行过程。

**右臂侧平举**

<table><tr><th>样本 1151</th><th>样本 1162</th></tr><tr><td width="50%"><img src="code/figures/case_pose_1151.png" width="550" alt="右臂侧平举真实样本1151在三个阶段与参考骨架的对照"></td><td width="50%"><img src="code/figures/case_pose_1162.png" width="550" alt="右臂侧平举真实样本1162在三个阶段与参考骨架的对照"></td></tr></table>

**深蹲**

<table><tr><th>样本 2742</th><th>样本 2748</th></tr><tr><td width="50%"><img src="code/figures/case_pose_2742.png" width="550" alt="深蹲真实样本2742在三个阶段与参考骨架的对照"></td><td width="50%"><img src="code/figures/case_pose_2748.png" width="550" alt="深蹲真实样本2748在三个阶段与参考骨架的对照"></td></tr></table>

**右肩后伸**

<table><tr><th>样本 4251</th><th>样本 4266</th></tr><tr><td width="50%"><img src="code/figures/case_pose_4251.png" width="550" alt="右肩后伸真实样本4251在三个阶段与参考骨架的对照"></td><td width="50%"><img src="code/figures/case_pose_4266.png" width="550" alt="右肩后伸真实样本4266在三个阶段与参考骨架的对照"></td></tr></table>

### 时序与特征


**动作轨迹。** 在归一化进度下观察三个动作的代表性特征变化。

<img src="code/figures/trajectories.png" width="1000" alt="**动作轨迹。** 在归一化进度下观察三个动作的代表性特征变化。">


**特征组合消融。** 分别比较三个动作对不同输入信息的依赖。

<img src="code/figures/ablation.png" width="1000" alt="**特征组合消融。** 分别比较三个动作对不同输入信息的依赖。">


**PCA维数。** 比较不同保留维数与不降维时的验证Macro-F1。

<img src="code/figures/pca.png" width="1000" alt="**PCA维数。** 比较不同保留维数与不降维时的验证Macro-F1。">

### 全部动作的模型比较


**右臂侧平举：29个配置。** 将原有与新增分类思想放在该动作的统一测试协议下比较。

<img src="code/figures/additional_comparison_1.png" width="850" alt="**右臂侧平举：29个配置。** 将原有与新增分类思想放在该动作的统一测试协议下比较。">


**深蹲：29个配置。** 将原有与新增分类思想放在该动作的统一测试协议下比较。

<img src="code/figures/additional_comparison_6.png" width="850" alt="**深蹲：29个配置。** 将原有与新增分类思想放在该动作的统一测试协议下比较。">


**右肩后伸：29个配置。** 将原有与新增分类思想放在该动作的统一测试协议下比较。

<img src="code/figures/additional_comparison_7.png" width="850" alt="**右肩后伸：29个配置。** 将原有与新增分类思想放在该动作的统一测试协议下比较。">

### 模型分歧与错误类型


**右臂侧平举：预测分歧。** 同一测试输入上，不同分类器之间的判断差异。

<img src="code/figures/model_disagreement_1.png" width="800" alt="**右臂侧平举：预测分歧。** 同一测试输入上，不同分类器之间的判断差异。">


**右臂侧平举：错误类型召回率。** 按执行偏差类型拆分结果，观察总体指标中不易看到的差异。

<img src="code/figures/error_details_1.png" width="900" alt="**右臂侧平举：错误类型召回率。** 按执行偏差类型拆分结果，观察总体指标中不易看到的差异。">


**深蹲：预测分歧。** 同一测试输入上，不同分类器之间的判断差异。

<img src="code/figures/model_disagreement_6.png" width="800" alt="**深蹲：预测分歧。** 同一测试输入上，不同分类器之间的判断差异。">


**深蹲：错误类型召回率。** 按执行偏差类型拆分结果，观察总体指标中不易看到的差异。

<img src="code/figures/error_details_6.png" width="900" alt="**深蹲：错误类型召回率。** 按执行偏差类型拆分结果，观察总体指标中不易看到的差异。">


**右肩后伸：预测分歧。** 同一测试输入上，不同分类器之间的判断差异。

<img src="code/figures/model_disagreement_7.png" width="800" alt="**右肩后伸：预测分歧。** 同一测试输入上，不同分类器之间的判断差异。">


**右肩后伸：错误类型召回率。** 按执行偏差类型拆分结果，观察总体指标中不易看到的差异。

<img src="code/figures/error_details_7.png" width="900" alt="**右肩后伸：错误类型召回率。** 按执行偏差类型拆分结果，观察总体指标中不易看到的差异。">

### 训练与选择


**MLP与CNN训练/验证过程。** 每个动作分别显示，观察收敛及训练、验证之间的差距。

<img src="code/figures/learning_details.png" width="1000" alt="**MLP与CNN训练/验证过程。** 每个动作分别显示，观察收敛及训练、验证之间的差距。">


**RNN训练。** 展示时序网络的实际训练与验证损失。

<img src="code/figures/additional_rnn_training.png" width="1000" alt="**RNN训练。** 展示时序网络的实际训练与验证损失。">


**验证参数研究。** 检查近邻数、SVM正则化、QDA协方差收缩与PCA维数。

<img src="code/figures/parameter_details.png" width="1000" alt="**验证参数研究。** 检查近邻数、SVM正则化、QDA协方差收缩与PCA维数。">


**拟合成本与表现。** 最终管线拟合时间对照P05测试Macro-F1。

<img src="code/figures/cost_details.png" width="1000" alt="**拟合成本与表现。** 最终管线拟合时间对照P05测试Macro-F1。">

### 人员视角与分组


**基础阶段留一人员实验。** 比较各留出人员上的结果。

<img src="code/figures/loso.png" width="1000" alt="**基础阶段留一人员实验。** 比较各留出人员上的结果。">


**扩展阶段留一人员实验。** LVQ、Student-t与CRC在不同留出人员上的变化。

<img src="code/figures/additional_loso.png" width="1000" alt="**扩展阶段留一人员实验。** LVQ、Student-t与CRC在不同留出人员上的变化。">


**视角对照。** 检查观测方向变化时的分类表现。

<img src="code/figures/viewpoint.png" width="1000" alt="**视角对照。** 检查观测方向变化时的分类表现。">


**数据覆盖。** 展示观察角度与稳定关键点保留情况的关系。

<img src="code/figures/coverage.png" width="1000" alt="**数据覆盖。** 展示观察角度与稳定关键点保留情况的关系。">


**分组协议对照。** 比较按人员、机位及相关分组条件评价时的变化。

<img src="code/figures/grouping.png" width="1000" alt="**分组协议对照。** 比较按人员、机位及相关分组条件评价时的变化。">


**无监督聚类。** 用ARI评价聚类与真实类别的对应关系。

<img src="code/figures/clustering.png" width="1000" alt="**无监督聚类。** 用ARI评价聚类与真实类别的对应关系。">

### 参考动作匹配

动作选择中的“＋ 添加更多动作…”用于载入自定义参考视频；跟练输入与参考序列按共同可见关节比较。监督分类与参考匹配是两个独立功能：前者预测已训练类别，后者比较动作几何及时序。


**参考匹配的受控验证。** 对同一轨迹施加0.8秒时钟延迟、20°角度偏移及双肘局部输入，检查时间对齐和角度匹配行为；柱状值为匹配分，不是人体识别准确率或个人跟练成绩。

<img src="code/figures/matching_checks.png" width="1000" alt="**参考匹配的受控验证。** 对同一轨迹施加0.8秒时钟延迟、20°角度偏移及双肘局部输入，检查时间对齐和角度匹配行为；柱状值为匹配分，不是人体识别准确率或个人跟练成绩。">

[跟练与匹配实现](code/follow.py) · [补充研究与误判分析](code/additional_studies.py) · [原始实验结果](code/results)

## 安装与运行

从仓库根目录进入项目：

```bash
cd projects/action-quality
python -m pip install -r code/requirements.txt
```

与原模型最一致的环境为Python 3.13、NumPy 2.1.3。无需数据即可运行的数学测试：

```bash
cd code
python -m pytest tests/test_additional.py tests/test_math.py -k "not real_feature and not person_split" -q
```

这10项测试包括RNN有限差分、Student-t密度积分、CRC两种矩阵解的等价性、SRC已知重构、核判别顺序不变性及基础网络梯度。

### 恢复研究数据

数据及视频没有放进Git；87个模型、实验记录和预测NPZ已保留。先阅读[数据原始记录](https://zenodo.org/records/23018128)的使用条件，再从`code/`执行：

```bash
python acquire.py
python data.py
```

下载脚本核对原始文件校验值，数据程序重建完整表示；不需要重新训练分类器。要恢复12个RGB示例，另外安装FFmpeg并执行：

```bash
python video_examples.py /path/to/ffmpeg
python -c "from video_examples import repair_dimensions; repair_dimensions()"
```

该步骤从作者视频存档读取片段，需要网络，传输量可能较大。仅下载骨架不会恢复RGB视频。

回到本项目目录，启动：

```bash
python start.py
```

使用Chrome或Edge打开打印出的本机网址，通常为 `http://127.0.0.1:8880`；端口占用时尝试8881–8889。

原个人八法五步拳视频及其本地参考缓存未上传，内置该预设需要本人资源；新克隆可使用上传自定义参考。部分`test_follow.py`集成测试也依赖这份参考。完整研究安装中的24项测试与仓库无需数据的10项测试，资源条件不同。

## 重现实验与动画

恢复数据后，`experiments.py`和`additional_experiments.py`分别对应基础、新增实验；`analysis.py`和`additional_studies.py`对应进一步研究。已有记录会复用，从头训练前应自行备份相关记录和模型，并保持固定划分。

真实骨架动画可以从本项目目录重建：

```bash
python scripts/render_preview.py
```

脚本读取P05样本2742和2748，仅生成可视化，不训练或改变原始骨架。参考视频的相似分是已定义角度距离，不是专业体育教学评分。
