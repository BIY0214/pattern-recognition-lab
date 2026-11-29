# Pose Quality Recognition

**25 classifier families implemented in NumPy**, evaluated with held-out-person experiments and connected to a video, webcam, and skeleton-comparison workbench. The task is to distinguish correct execution from annotated deviations within the same exercise, rather than to predict exercise names.

中文：基于全身视频骨架的动作完成质量分类与跨人员泛化研究，包含29种配置、87个保存模型、真实实验记录和交互分析系统。

<img src="code/figures/demo_errors.jpg" width="1050" alt="Actual local application: confusion-matrix filtering and paired reference/input skeleton replay">

*Actual local application: selecting a false-negative cell opens its corresponding samples and paired skeleton replay. The screenshot was captured from the complete local installation.*

## What is implemented

| Area | Implementation | Source |
|---|---|---|
| Representation | Hip-centered coordinates, torso scaling, approximate yaw alignment, 18 frame features, 312 statistical/spatial features, 32×18 sequences, training-fitted standardization and PCA | [features.py](code/features.py), [data.py](code/data.py) |
| Classifiers | Explicit objectives, prototype updates, EM, margin updates, recursive trees, boosting, sparse reconstruction, and neural gradients | [classifiers.py](code/classifiers.py), [additional_classifiers.py](code/additional_classifiers.py), [neural.py](code/neural.py) |
| Research | Validation-based parameter selection, held-out-person evaluation, feature ablation, viewpoint/grouping studies, model disagreement and error analysis | [experiments.py](code/experiments.py), [analysis.py](code/analysis.py), [additional_studies.py](code/additional_studies.py) |
| Application | Two-model comparison, webcam/upload capture, paired videos and skeletons, confusion-matrix filtering, error replay and CSV export | [app.py](code/app.py), [web/](code/web) |
| Reference matching | Shared-visible-joint comparison, time-constrained DTW, progress reporting and difference replay for uploaded reference videos | [follow.py](code/follow.py), [partial_pose.py](code/partial_pose.py) |

NumPy provides arrays and linear algebra. Classifier training and prediction do not use ready-made classifiers or a neural-network training framework. MediaPipe supplies pretrained pose estimation; it is separate from the quality classifiers trained in this project.

## Methods

| Family | Methods |
|---|---|
| Distance and prototypes | Nearest centroid, weighted kNN, LVQ, SOM classification, nearest class subspace |
| Generative models | Gaussian naive Bayes, Gaussian discriminant analysis, class-conditional Gaussian mixtures, Student-t discriminants |
| Linear and online | Averaged perceptron, ridge classification, softmax regression, linear SVM, PA-I |
| Trees and boosting | CART, random forest, AdaBoost stumps, logistic gradient boosting |
| Reconstruction | Sparse representation classification (SRC), collaborative representation classification (CRC) |
| Neural models | ELM, RBF network, MLP, temporal CNN, simple RNN with explicit backpropagation through time |

The count is **25 base families / 29 configurations**: LDA and QDA are two Gaussian-discriminant configurations; kernel perceptron, kernel Fisher and extremely randomized trees are reported as variants. Hyperparameter candidates are not counted as separate algorithms. K-means, fuzzy C-means and diagonal-GMM clustering are additional unsupervised comparisons.

## Measured results

The main protocol fits on P01–P03, selects parameters on P04, refits on P01–P04, and evaluates once on P05. The three test sets contain 299, 283 and 266 camera observations. Synchronized views of one physical repetition stay with the same person split.

| Method | Right-arm abduction | Squat | Right-shoulder extension |
|---|---:|---:|---:|
| Validation-selected baseline¹ | 63.21% | 70.32% | 64.29% |
| LVQ | 64.21% | 57.24% | 65.04% |
| Student-t discriminant | 70.57% | 62.19% | 68.42% |
| Kernel perceptron | 72.58% | 53.00% | 54.89% |
| Simple RNN | 59.53% | 49.12% | 59.77% |

¹ SVM, QDA and LDA respectively, selected within the original 15 configurations using validation Macro-F1. The added configurations form a separately recorded experiment; this row is not a test-selected winner across all 29 configurations.

Source records: [45 baseline runs](code/results/benchmark.json), [42 added runs](code/results/additional_benchmark.json), [validation search](code/results/additional_search.json), [nested leave-one-person-out runs](code/results/additional_studies.json). Precision, recall, F1, confusion matrices, timings and saved predictions are retained, including weak results.

<img src="code/figures/additional_loso.png" width="1050" alt="Measured leave-one-person-out results for LVQ, Student-t and CRC">

The project also contains 45 baseline and 45 added leave-one-person-out evaluations. Each fold has its own held-out validation person. Differences across people are substantial; stronger performance on one exercise does not establish a generally better model.

## Run

### 1. Install dependencies

Python 3.13 and NumPy 2.1.3 match the recorded experiments and saved models. From the repository root:

```bash
python -m pip install -r code/requirements.txt
```

Run the data-independent mathematical tests immediately:

```bash
cd code
python -m pytest tests/test_additional.py tests/test_math.py -k "not real_feature and not person_split" -q
```

### 2. Restore dataset files

Raw/processed datasets and video files are **not included** in Git. The model files, aggregate records and prediction NPZs are included in this private repository. Read the [original data record](https://zenodo.org/records/23018128) and its usage terms before downloading.

From `code/`:

```bash
python acquire.py
python data.py
```

`acquire.py` downloads the authors' annotations and skeleton archive and verifies the recorded original checksums. `data.py` reconstructs the complete processed representation. No classifier retraining is needed to load the 87 included models.

### 3. Restore the optional real-video examples

Install FFmpeg separately, then provide the actual executable path:

```bash
python video_examples.py /path/to/ffmpeg
python -c "from video_examples import repair_dimensions; repair_dimensions()"
```

This obtains the twelve annotated clips from the authors' video archive through HTTP range requests. It requires network access and can transfer substantial data; the skeleton download alone does not restore RGB video examples.

### 4. Start the workbench

Return to the repository root:

```bash
python start.py
```

Open the local address printed by the launcher, normally `http://127.0.0.1:8880`, using Chrome or Edge. The launcher tries ports 8880–8889. The browser performs pose estimation locally; the webcam pipeline prefers GPU inference in a worker and falls back to CPU. Initial pose inference may require warm-up.

Choose an exercise, compare two models, or record a movement. Reference video/skeleton appears on the left; current input appears on the right. Click a confusion-matrix cell to inspect corresponding samples. Upload your own reference video through “＋ 添加更多动作…” for reference matching.

The original personal martial-arts reference video and its cached trajectory are omitted. Its built-in preset is unavailable in a fresh clone; use an uploaded custom reference instead. The bundled Windows `runtime/` and one-click course launcher also remain local; the GitHub run command is `python start.py` after dependency/data restoration.

Full integration tests require restored skeletons and the twelve clips. Some `tests/test_follow.py` cases additionally require the original local martial-arts reference and are not runnable from this distribution alone. Data-independent tests above can run without any of these resources.

## Reproduce research

After restoring the dataset, commands from `code/` include:

```bash
python experiments.py
python additional_experiments.py
python analysis.py
python additional_studies.py
python research_details.py
python additional_figures.py
```

Existing result records are reused. For a clean retraining run, back up and remove the corresponding model/result files first. Preserve the fixed person/group splits. The original research used two BLAS threads; the environment is recorded in [environment.json](code/results/environment.json). Parameter selection uses validation Macro-F1, never test accuracy. SRC/CRC dictionaries are capped at 100 training atoms per class; recurrent models consume 32×18 sequences.

## Repository contents and data terms

- `code/`: classifier, feature, experiment, test and application source.
- `code/models/`: 87 saved research pipelines; load only trusted pickle files.
- `code/results/`: protocols, numerical results, training histories and predictions.
- `code/figures/`: real experimental charts and selected skeleton-only illustrations.
- `code/web/vendor/`: offline MediaPipe runtime/model with its retained license.

REHAB26-ViewAngles is credited through [DOI 10.5281/zenodo.23018128](https://doi.org/10.5281/zenodo.23018128). Saved models, prediction records and dataset-derived plots do not establish separate redistribution rights; follow the source record's conditions. This repository is private. No license for the author's project code has been selected.

Personal reports, submission archives, recordings of the author, raw datasets, third-party example videos, runtime bundles and internal browser-check records are excluded. The complete course installation remains local.
