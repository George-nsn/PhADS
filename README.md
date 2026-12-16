# PHADS 推理软件使用说明

本目录提供可直接运行的 PHADS 风格推理流水线，源码入口脚本是 phads.py；安装后命令为 phads。

支持 4 种预测模式：

- prototype: 深度模型原型预测（默认）
- instance: 深度模型实例最近邻预测
- hmm: 仅 HMM 注释
- foldseek: 仅结构相似性搜索

深度模式支持 3 条模型路线：

- --model-type ESM2: 仅 ESM2 residue 特征
- --model-type ProtT5: 仅 ProtT5 residue 特征
- --model-type mix: ESM2 + ProtT5 residue 融合（默认）

## 1. 运行前准备

### 1.1 依赖环境

使用 `environment.yml` 创建 Linux/WSL Conda 环境：

```bash
conda env create -f environment.yml
conda activate PhADS
python scripts/check_env.py --profile all --backend auto
```

`environment.yml` 默认安装 `onnxruntime-gpu`；仅 CPU 环境将 pip 列表中的该项替换为 `onnxruntime`。`prost.yml` 已弃用，仅保留兼容入口。

脚本运行还依赖以下外部可执行程序：

- hmmscan（HMMER）: prototype/instance/hmm 模式都需要
- foldseek: foldseek 模式需要

DNA 输入自动翻译还需要 Python 包：

- pyrodigal
- pyrodigal-gv
- biopython

### 1.2 下载 embedding 模型

第一次运行深度模式前，先下载 ESM2 与 ProtT5 ONNX 模型：

```powershell
phads database --path D:\models\phads_embeddings
```

下载后 --db 指向的目录应包含：

```text
esm2_t33_650M_UR50D/
prot-t5-xl-uniref50-enc-onnx/
```

## 2. 最常用命令

### 2.1 自检

```powershell
phads -v --model-type ESM2 --db D:\models\phads_embeddings
phads -v --model-type ProtT5 --db D:\models\phads_embeddings
phads -v --model-type mix --db D:\models\phads_embeddings
```

### 2.2 单个 FASTA 深度预测（推荐）

```powershell
phads -i input.faa --db D:\models\phads_embeddings -o result_mix --model-type mix --predict-mode prototype --device cuda --filter-mode moderate --topk 5 --use-multiprototype --judge-mode heuristic
```

仅 ESM2：

```powershell
phads -i input.faa --db D:\models\phads_embeddings -o result_esm2 --model-type ESM2 --predict-mode prototype --device cuda
```

仅 ProtT5：

```powershell
phads -i input.faa --db D:\models\phads_embeddings -o result_prott5 --model-type ProtT5 --predict-mode prototype --device cuda
```

### 2.3 批量目录预测

```powershell
phads -d fasta_dir --db D:\models\phads_embeddings -o result_batch --model-type mix --predict-mode prototype --device cuda
```

### 2.4 HMM-only 与 Foldseek-only

```powershell
phads -i input.faa --predict-mode hmm -o result_hmm
phads -i structures_dir --predict-mode foldseek -o result_foldseek
```

## 3. 参数速查（高频）

phads 常用参数：

- -i, --input-fasta: 单个输入 FASTA（蛋白或 DNA）
- -d, --dir: 输入目录（批处理）
- -o, --work-dir: 输出目录
- -temp, --temp: 临时目录（默认 <work-dir>/temp）
- --db: embedding 模型根目录
- --predict-mode: prototype | instance | hmm | foldseek
- --model-type: ESM2 | ProtT5 | mix
- --device: auto | cpu | cuda | cuda:0
- --topk: TopK 候选数量
- --filter-mode: strict | moderate | loose | none
- --use-multiprototype: 启用小原型
- --judge-mode: off | heuristic
- --ads-detection-threshold-mode: auto | global | cluster-guarded

## 4. 输出文件说明

深度模式（prototype/instance）输出：

```text
prediction_results.tsv
prediction_topk.tsv
qc_report.txt
qc_report.json
```

若使用目录批处理，还会额外输出：

```text
all_results.tsv
topk/all_prediction_topk.tsv
```

HMM-only 输出：

```text
hmm_result.tsv
```

Foldseek-only 输出：

```text
foldseek_result.tsv
```

### 4.1 prediction_results.tsv 关键列

- query_id
- pred_cluster / pred_label / pred_cluster_rep
- pred_distance2 / confidence
- hmm_gate / esm_gate
- hmm_score / judge_score
- pred_ads_function
- ads_detection_score / ads_detection_threshold / ads_detection_status
- ads_detection_threshold_mode / ads_detection_threshold_rule / ads_detection_threshold_cluster
- prediction_reliability（A_high / B_moderate / C_low / D_very_low）
- cluster_func_*（来自 cluster_annotation.tsv）

### 4.2 四级预测可靠性

`prediction_reliability` 是便于结果筛选的启发式综合等级，不是正确率或校准概率：

- A_high：高可靠，通常具有明显的 ADS 阈值余量，并获得较好的家族距离、HMM 或最近邻证据支持
- B_moderate：中等可靠，具有多项支持证据，但证据强度或完整性低于 A
- C_low：低可靠，仅有有限支持，建议结合原始 HMMER、结构或基因邻域进一步验证
- D_very_low：极低可靠、临界结果、家族距离过滤失败，或未通过 ADS 判定

等级综合使用以下因素：

1. `ads_detection_score - ads_detection_threshold` 的相对余量
2. `filter_status`、`pred_distance2` 与 `threshold_limit`
3. `hmm_score` 支持强度
4. `confidence` 相对于候选家族均匀概率的倍数
5. 最近实例标签与最终预测标签是否一致

其中 `NoThreshold` 表示该家族没有可用距离阈值；此时仅将绝对距离作为较弱的辅助证据。`hmm_score` 是行内归一化分数，不能替代原始 HMMER E-value、bit score 和覆盖度。

### 4.3 ADS 判定阈值

每个模型目录都可提供：

- ads_detection_threshold.tsv（全局阈值）
- ads_detection_cluster_thresholds.tsv（按 cluster 的 guard 阈值，mix 常用）

auto 模式策略：

- model-type=mix 且存在 cluster 阈值文件: 使用 cluster-guarded
- 其他情况: 使用 global

## 5. 数据流简述

prototype/instance 模式内部顺序：

1. 读取 FASTA（DNA 时先调用 pyrodigal_viral.py 翻译为蛋白）
2. 生成 residue embedding（ESM2 和/或 ProtT5）
3. hmmscan + hmm_to_npy.py 得到定长 HMM 特征
4. mix 模式调用 pair_residue_embeddings.py 对齐两路 residue 特征
5. predict_residue_pool_gate.py 输出预测、TopK、ADS 判定
6. 生成 QC 报告

更完整的脚本级流程与数学推导见 description.md。

## 6. 常见问题

1) 报错找不到 hmmscan 或 foldseek

- 确认外部程序已安装并在 PATH 中。

2) 深度模式报错缺少 embedding 模型目录

- 先执行 database 子命令下载模型，并确保 --db 指向包含两个子目录的根目录。

3) mix 模式配对失败

- 查看输出目录中的 residue_pair_manifest.tsv 与 missing_residue_pairs.log。

4) DNA 输入结果为空

- 检查 pyrodigal / pyrodigal-gv / biopython 是否安装。

## 7. 版本信息

- APP_VERSION: 0.6-best-ablation-triple-route
- 默认模型类型: mix

## 8. Bioconda 发布准备

本仓库已包含 Bioconda 打包骨架：

```text
pyproject.toml
MANIFEST.in
bioconda-recipe/meta.yaml
bioconda-recipe/build.sh
```

当前策略是保留仓库中的 database/，并在 conda 构建时原样复制到：

```text
$PREFIX/share/phads/database
```

phads.py 会自动查找以下资源目录：

1. 环境变量 PHADS_ROOT 指定的目录
2. 源码目录
3. $PREFIX/share/phads
4. $PREFIX/Library/share/phads

提交 Bioconda 前需要替换 bioconda-recipe/meta.yaml 中的占位符：

- REPLACE_WITH_GITHUB_OWNER
- REPLACE_WITH_REPOSITORY
- REPLACE_WITH_RELEASE_TARBALL_SHA256
- REPLACE_WITH_LICENSE

同时需要选择真实许可证并在仓库中添加 LICENSE 文件。
