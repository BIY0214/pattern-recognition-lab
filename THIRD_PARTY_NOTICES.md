# 数据、图像与第三方组件

本仓库为私人研究作品集。项目代码没有额外指定开源许可证。

## 手写数字项目

- 标准MNIST通过[CVDF官方镜像](https://github.com/cvdfoundation/mnist)获取，恢复脚本保留原有文件SHA-256与IDX解析。原始MNIST文件不随Git提供。
- 课程数据原图没有获得公开授权，不随仓库提供。其研究记录、训练模型和展示截图仅保存在本Private仓库中，不据此推定公开再分发权利。
- 归一化、HOG、PCA和分类器是本项目源代码实现；Pillow、NumPy、Matplotlib、Flask等依赖通过各自包管理方式安装。

## 动作质量项目

- 研究数据来自[REHAB26-ViewAngles原始记录](https://zenodo.org/records/23018128)，[DOI 10.5281/zenodo.23018128](https://doi.org/10.5281/zenodo.23018128)。数据使用遵守原始记录的学术/非营利、非商业研究条件。
- 原始视频、原始骨架与处理缓存未上传。训练模型、预测、数值图及骨架动画属于该数据上的研究材料，不能据此推定单独的公开再分发许可。
- `assets/motion-replay.gif`读取P05、机位1的真实测试片段2742与2748，按动作进度同步；重建代码位于`projects/action-quality/scripts/render_preview.py`。
- MediaPipe Tasks Vision Web 0.10.20与Pose Landmarker Full来自Google发布资源。保留的第三方许可见[LICENSE](projects/action-quality/code/web/vendor/LICENSE)。这份Apache许可不替代研究数据或本人项目代码的许可。
- 个人参考视频、其原始缓存和本人摄像头录屏未上传。自定义参考仅由使用者选择本人有权使用的素材。

## 展示素材

界面截图来自完整本地项目，部分完整页面在本次整合时重新拍摄；图表读取既有实验和保存预测，未制作虚假结果。课程报告、封面、姓名学号及提交ZIP保留在本地。

新增演示 `assets/demos/digit-interaction.gif` 来自本地系统实际画布操作及标准MNIST模型推理；`action-comparison.gif` 来自系统播放REHAB26-ViewAngles研究片段、叠加姿态与保存模型推理的实际界面，仅用于本Private研究仓库。没有使用本人或旁人摄像头录屏，没有改变模型输出。动图对画面作裁剪、缩放和播放时长编排，不用于测量实时帧率或推理延迟。
