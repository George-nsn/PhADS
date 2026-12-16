# pipeline 预测流程与数学推导说明

本文档基于当前仓库代码行为（phads.py 与 scripts 目录）整理，重点说明：

- 各脚本在流水线中的位置
- 从输入到输出的完整执行路径
- 深度预测中的关键数学定义与决策逻辑

## 1. 软件目标与模式

本项目是一个 ADS/anti-defense 蛋白预测流水线，输入可以是蛋白 FASTA，也可以是 DNA FASTA。

当前部署模型基于 **4,539 条训练蛋白 / 213 个 ADS cluster / 213 维 HMM 特征（`evo_dim=213`）**。`database/PhADS_model/` 的目录映射为：`mix_model -> mix_model & best_model`，`prott5_model -> prott5_model`，`esm2_model -> single_model`（ESM2 单路模型路线）。

主入口为 phads.py，安装后命令为 phads，支持四类预测模式：

- prototype: 原型空间分类
- instance: 实例最近邻分类
- hmm: 仅 HMM 注释
- foldseek: 仅 Foldseek 结构检索

深度预测（prototype/instance）支持三种模型类型：

- ESM2: 单路 ESM2 residue
- ProtT5: 单路 ProtT5 residue
- mix: ESM2 + ProtT5 residue 融合

## 2. 脚本级执行链路

### 2.1 phads.py（总调度）

phads.py 负责：

1. 解析命令行参数
2. 解析路径与模型目录
3. 按模式调度子脚本
4. 组织输出和 QC 报告

核心分支：

- 子命令 database: 调 download_model.py 下载 embedding 模型
- -v: 自检（脚本、模型、数据库、注释文件是否齐全）
- -d: 目录批处理（逐文件运行后聚合 all_results.tsv）
- -i: 单文件处理

### 2.2 深度模式 prototype/instance 调度顺序

对于每个输入 FASTA，phads.py 执行顺序为：

1. DNA 检测（核苷酸占比 > 0.9）
2. 若是 DNA: 调 pyrodigal_viral.py 翻译为蛋白并记录基因坐标
3. 调 translate_to_embedding.py 生成 residue embedding
4. 调 hmmscan 生成 domtblout
5. 调 hmm_to_npy.py 生成定长 HMM 特征
6. 若 model-type=mix: 调 pair_residue_embeddings.py 做双路配对
7. 调 predict_residue_pool_gate.py 产出预测与 TopK
8. 生成 qc_report.txt 与 qc_report.json
9. DNA 输入时回填 gene_start/gene_end 到结果表

### 2.3 hmm 模式

phads.py 直接执行 hmmscan，然后将 top hit 与注释库合并为 hmm_result.tsv。

### 2.4 foldseek 模式

phads.py 调 structure_compare.py，后者调用 foldseek easy-search，并按 prob 降序重排结果。

## 3. 各子脚本职责

### 3.1 translate_to_embedding.py

输入 FASTA，输出每条序列的 residue 向量文件 *_embedding.pt。

支持模型类型：

- esm2
- prostt5
- prostt5_onnx

行为要点：

- ESM2 读取指定 hidden layer（默认 30，可由 family_map.pth 的 esm_layer 覆盖）
- ProtT5 长序列采用窗口切分（window=1024, overlap=64）
- 输出为 CPU half 精度（float16）

### 3.2 pair_residue_embeddings.py

仅 mix 路线使用。

将 ESM2 与 ProtT5 的 residue tensor 对齐后写入 paired_pt/<id>.pt，并输出 residue_pair_manifest.tsv。

若长度不一致：

- 默认报错
- 开启 --allow-length-mismatch 时截断到最短长度

### 3.3 hmm_to_npy.py

从 hmmscan domtblout 中构造查询-特征矩阵。

步骤：

1. 用 FASTA 顺序确定 query 行顺序
2. 从 domtblout 读取 (target, query, bit_score)
3. target 名称中提取最后数字映射到列索引
4. 对同一 (query, 列) 取最大 bit_score
5. 形成稠密矩阵后做按行 min-max 归一化

最终输出 query_hmm_features_L2.npy 与同名 txt。

### 3.4 predict_residue_pool_gate.py

深度预测核心。

输入：

- 模型参数 sdh_protonet_best.pth
- family_map.pth（包含 prototypes、instance_features、labels 等）
- query_hmm_features_L2.npy
- query IDs
- 注释库与阈值表

输出：

- prediction_results.tsv
- prediction_topk.tsv
- all_results.tsv（可选，`--all-results-tsv` 写出全部输入 query 的完整审计表）

### 3.5 pyrodigal_viral.py

DNA 输入时调用，输出：

- translated .faa
- .gff
- gene position .tsv

### 3.6 structure_compare.py

包装 foldseek easy-search，输出 result.tsv，并按 prob 排序。

### 3.7 download_model.py

从 Hugging Face 下载：

- facebook/esm2_t33_650M_UR50D
- Rostlab/prot-t5-xl-uniref50-enc-onnx

## 4. 深度模型数学推导

以下符号以单个 query i 为例。

### 4.1 输入定义

ESM2 路径：

$$
E_i \in \mathbb{R}^{L_i \times 1280}
$$

ProtT5 路径：

$$
P_i \in \mathbb{R}^{L_i \times 1024}
$$

HMM 特征：

$$
h_i \in \mathbb{R}^{K},\quad K=213
$$

掩码：

$$
m_i \in \{0,1\}^{L_i}
$$

### 4.2 HMM 特征构造

记原始 bit score 矩阵为 $S$，其中 $S_{i,c}$ 为 query i 在列 c 的最大 bit score。

按行归一化：

$$
	ilde{S}_{i,c}=
\begin{cases}
\dfrac{S_{i,c}-\min_j S_{i,j}}{\max_j S_{i,j}-\min_j S_{i,j}}, & \max_j S_{i,j}>\min_j S_{i,j} \\
0, & \text{otherwise}
\end{cases}
$$

对应推理输入向量 $h_i=\tilde{S}_{i,:}$。

### 4.3 单路模型（ESM2 或 ProtT5）

单路模型类为 ResidueSingleSDHProtoNet。

投影与归一化：

$$
R_i = \mathrm{Dropout}(\mathrm{LN}(E_iW_r+b_r))
$$

其中若 model-type=ProtT5，则 $E_i$ 可理解为 ProtT5 单路 residue 张量（维度由模型权重自动适配）。

掩码均值池化：

$$
u_i = \frac{\sum_{l=1}^{L_i} m_{i,l}R_{i,l}}{\max(1,\sum_{l=1}^{L_i}m_{i,l})}
$$

HMM 分支：

$$
e_i = \mathrm{ReLU}(\mathrm{LN}(h_iW_e+b_e))
$$

门控融合：

$$
g_i = \sigma\left([u_i;e_i]W_g+b_g\right)
$$

$$
f_i = g_i\odot u_i + (1-g_i)\odot e_i
$$

输出嵌入：

$$
z_i = \frac{W_of_i+b_o}{\|W_of_i+b_o\|_2}
$$

### 4.4 双路模型（mix）

双路模型类为 ResiduePoolGateSDHProtoNet。

两路投影：

$$
A_i=\mathrm{Dropout}(\mathrm{LN}(E_iW_{esm}+b_{esm})),\;
B_i=\mathrm{Dropout}(\mathrm{LN}(P_iW_{prot}+b_{prot}))
$$

池化后得到：

$$
u_i=\mathrm{Pool}(A_i,m_i),\quad v_i=\mathrm{Pool}(B_i,m_i)
$$

序列模态门：

$$
r_i=\sigma\left([u_i;v_i]W_s+b_s\right)
$$

$$
s_i=r_i\odot u_i+(1-r_i)\odot v_i
$$

HMM 融合门：

$$
e_i=\mathrm{ReLU}(\mathrm{LN}(h_iW_e+b_e))
$$

$$
g_i=\sigma\left([s_i;e_i]W_g+b_g\right)
$$

$$
f_i=g_i\odot s_i+(1-g_i)\odot e_i,
\quad z_i=\frac{W_of_i+b_o}{\|W_of_i+b_o\|_2}
$$

输出中的 esm_gate 对应 $r_i$，hmm_gate 对应 $g_i$。

## 5. 分类与重排

### 5.1 距离与置信度

给定 gallery 向量 $g_c$（prototype、multi_prototype 或 instance）：

$$
d_{i,c}=\|z_i-g_c\|_2^2
$$

软概率（温度 T）：

$$
p_{i,c}=\frac{\exp(-d_{i,c}/T)}{\sum_j \exp(-d_{i,j}/T)}
$$

### 5.2 heuristic judge

候选集由两部分并集构成：

$$
\mathcal{C}_i=\mathrm{TopK}_{proto}(i)\cup\mathrm{TopK}_{hmm}(i)
$$

每个候选 c 的在线分数：

$$
J(i,c)=0.42\cdot\frac{1}{1+d_{i,c}}
+0.20\cdot p_{i,c}
+0.13\cdot\frac{1}{\mathrm{rank}^{proto}_{i,c}}
+0.18\cdot h_{i,c}
+0.05\cdot\frac{1}{\mathrm{rank}^{hmm}_{i,c}}
+0.02\cdot\mathbb{I}[c\text{ 同时为 proto/hmm top1}]
$$

最终用于输出的候选标签取：

$$
\hat{c}_i=\arg\max_{c\in\mathcal{C}_i}J(i,c)
$$

注意：双轴解耦后，heuristic judge 选出的候选在家族距离回退之前被冻结，用于 ADS 检测：它直接提供 `ads_detection_score`（即 `judge_score`，等于 J(i, c_hat_i)）和检测簇（写入 `ads_detection_threshold_cluster`），用于查 `ads_detection_threshold` / `ads_detection_cluster_thresholds` 并判定 `ads_detection_status`。家族距离 fallback 只更新家族归属字段，绝不覆盖 ADS 检测分数与检测簇的同源性。

### 5.3 阈值过滤

若启用 filter-mode（非 none），按 cluster 的距离阈值表过滤：

$$
	ext{Pass}\iff d_{i,\hat{c}_i}\le\tau_{\hat{c}_i}^{(mode)}
$$

若预测候选 Fail，程序只在候选集中回退到距离最近的 Pass 候选；不会回退到 NoThreshold 候选；若不存在 Pass 候选则保留 Fail 状态。

该 fallback 只作用于家族归属字段（`pred_id` / `pred_label` / `pred_cluster` / `pred_distance2` / `filter_status` / `threshold_tier` 等），与 ADS 检测轴完全解耦。`--output-tsv` 默认 `--output-policy ads_candidate`，导出所有 `ads_detection_status == "ADS_candidate"` 的记录（即使 `filter_status == "Fail"`）；`--output-policy family_supported` 才额外要求 `filter_status == "Pass"`；`Unknown_or_non_ADS` 与 `NotCalibrated` 永不导出。

### 5.4 ADS/non-ADS 判定

先读取全局阈值 $\theta_g$（`ads_detection_threshold.tsv`，`decision_rule=score_only`），可选读取 cluster-guarded 阈值 $\theta_k$（`ads_detection_cluster_thresholds.tsv`，仅 mix）。

判定逻辑：

$$
	ext{ADS\_candidate}\iff \text{judge\_score}\ge\theta
$$

其中 $\theta$ 由 `--ads-detection-threshold-mode` 决定，并按冻结检测候选的检测簇 `ads_detection_threshold_cluster` 查表：

- global: 始终用全局阈值
- cluster-guarded: 对支持的 cluster 用本地阈值，否则回退全局阈值
- auto: mix 且有 cluster 阈值文件时走 cluster-guarded，否则走 global

ADS 检测与 `filter_status` 完全解耦，开放集检测指标即 `judge_score >= applied_threshold`。`prediction_reliability` 采用双轴分级：`NotCalibrated` 或非 `ADS_candidate` 为 `D_very_low`；`ADS_candidate` + `Pass` + `empirical_n_ge_10` 可达 `A_high`；`ADS_candidate` + `Pass` + guarded/未知 tier（或 `NoThreshold`）封顶 `B_moderate`；`ADS_candidate` + `Fail` 封顶 `C_low`。

## 6. 批处理与结果聚合

当使用 -d 目录模式时，phads.py 会逐 FASTA 生成单文件结果，再聚合：

- all_results.tsv
- topk/all_prediction_topk.tsv

hmm 与 foldseek 模式分别聚合为 all_hmm_result.tsv 和 all_foldseek_result.tsv。

## 7. 质量控制（QC）

QC 包括：

- 输入序列数量与重复 ID 统计
- residue 文件成功率（mix 读 manifest，单路读 embedding 文件存在性）
- HMM 矩阵维度、零行比例、非零特征均值
- domtblout 与 query ID 匹配率

最终输出 qc_report.txt 与 qc_report.json。

## 8. 关键实现细节与注意事项

1. model-type 取值必须是 ESM2 / ProtT5 / mix（无 single 选项）。
2. deep 模式必须提供 --db（embedding 模型根目录）。
3. query_hmm 维度会被自动裁剪/补零到 family_map 需要的 evo_dim。
4. 当前 HMM 库为 213 profile，模型输入 `evo_dim=213`（4,539 蛋白 / 213 簇）；若输入维度不足会按既有逻辑裁剪/补零。
5. mix 模式若未生成完整 paired_pt，会在配对阶段直接退出并给出日志。
```

如果 top-1 被过滤（Fail），脚本只在候选集中回退到通过阈值（Pass）的最近候选，不会回退到 NoThreshold 候选；该回退仅更新家族归属字段，不改变冻结的 ADS 检测分数和检测簇。

输出字段包括：

```text
filter_mode
filter_status
threshold_limit
threshold_confidence
```

## 12.1 ADS/non-ADS 外部校准阈值

`family_thresholds.tsv` 只用于 family assignment 的距离过滤（覆盖全部 213 个 cluster）；开放集 ADS/non-ADS 判定使用独立的外部校准阈值表：

```text
database/PhADS_model/single_model/ads_detection_threshold.tsv
database/PhADS_model/prott5_model/ads_detection_threshold.tsv
database/PhADS_model/mix_model/ads_detection_threshold.tsv
database/PhADS_model/best_model/ads_detection_threshold.tsv
```

当前部署的全局 `heuristic_judge` score-only operating points（4,539 / 213 模型；`score_field=judge_score`、`score_kind=heuristic_judge`、`score_version=final_candidate_v1`、`decision_rule=score_only`）为：

```text
ESM2 (single_model): judge_score >= 0.3664706641411676
ProtT5             : judge_score >= 0.3631664097237251
mix (mix/best)     : judge_score >= 0.36209934989621245
```

这三个阈值来自 3,784 条 CD-HIT 90 外部基准的 10-split 30%/70% 分层校准（`precision >= 0.90` 下最大化 recall）；二元判定为纯分数规则 `judge_score >= applied_threshold`，不再用 `filter_status == "Pass"` 否决。

`predict_residue_pool_gate.py` 读取 `--ads-detection-threshold-tsv` 后，对每条 query 写出：

```text
ads_detection_score
ads_detection_threshold
ads_detection_status
ads_detection_threshold_source
ads_detection_threshold_mode
ads_detection_threshold_rule
ads_detection_threshold_cluster
```

全局判定规则为：

```text
ADS_candidate      if judge_score >= ads_detection_threshold
Unknown_or_non_ADS if judge_score <  ads_detection_threshold
NotCalibrated      if no ads_detection_threshold.tsv is loaded
```

外部 CD-HIT 0.9 benchmark 进一步评估了 mix 模型的 cluster-guarded threshold。该策略使用冻结检测簇（`ads_detection_threshold_cluster`）作为局部分组信息，只在 calibration 证据充分的 cluster 中调整 Judge-score 阈值；证据不足、低样本或未见过的 cluster 回退到全局阈值。该策略属于 PHADS-mix-specific enhanced operating point，因为它依赖 PHADS 的检测簇，不适用于 BLASTP/HMMER。当前 CD-HIT 90 标定得到 94 个有校准记录的 cluster，其中 6 个启用局部阈值。

当前代码路径已支持以下模式：

```text
--ads-detection-threshold-mode auto|global|cluster-guarded
--ads-detection-cluster-threshold-tsv
```

默认 `auto` 行为为：

```text
mix    -> cluster-guarded, 使用 database/PhADS_model/mix_model/ads_detection_cluster_thresholds.tsv
ESM2 (single_model) -> global
ProtT5 -> global
```

在 `predict_residue_pool_gate.py` 写 `ads_detection_status` 的位置，脚本按冻结检测候选的检测簇查局部阈值；查不到或证据不足时回退到全局阈值。输出中的 `ads_detection_threshold_mode`、`ads_detection_threshold_rule` 和 `ads_detection_threshold_cluster` 可用于审计实际使用的是局部阈值还是 global fallback。

外部传统基线使用自身原生筛选标准，而不是 PHADS Judge-score 阈值：

```text
HMMER native stringent: min(full_evalue, domain_i_evalue) <= 1e-10
BLASTP native         : evalue <= 1e-5, qcovs >= 50, pident >= 30
```

HMMER/BLASTP 的 bit score 仍可用于 AUROC/AUPRC 等连续排序评价，但 binary baseline call 采用上述原生规则。

## 13. 注释库与功能输出

注释库位于：

```text
database/anno_database/cluster_annotation.tsv
database/anno_database/ADS_function.tsv
```

`cluster_annotation.tsv` 当前格式以 `cluster_name` 和 `representative` 为主，例如：

```text
cluster_name    representative    Gene3D    Pfam    FunFam    PANTHER    SMART    ...
Cluster_0       apyc1             ...
```

`ADS_function.tsv` 当前格式为：

```text
Cluster    rep_name    Against/Function
Cluster_0  apyc1       Pycsar;Pycsa;...
```

预测脚本支持以下兼容：

```text
Cluster_0 / cluster_0 / CLUSTER_0
representative / rep_name
Against/Function / function / ads_function
```

深度预测主输出包含：

```text
pred_ads_function
nearest_sequence_function_summary
cluster_func_Gene3D
cluster_func_Pfam
cluster_func_FunFam
cluster_func_PANTHER
cluster_func_SMART
cluster_func_Hamap
cluster_func_NCBIfam
cluster_func_PRINTS
cluster_func_ProSiteProfiles
cluster_func_SUPERFAMILY
cluster_func_CDD
cluster_func_Coils
cluster_func_MobiDBLite
cluster_func_PIRSF
cluster_func_ProSitePatterns
```

Top-k 输出包含：

```text
candidate_ads_function
```

## 14. HMM-only 模式

HMM-only 模式由 `phads.py` 直接调度 `hmmscan`，不进入深度模型。

运行：

```powershell
D:\ProgramData\anaconda3\envs\prost\python.exe D:\pipeline\phads.py -i input.faa --predict-mode hmm -o result_hmm
```

流程：

```text
input.faa
  -> hmmscan
  -> 每个 query 取 acc 最高的 HMM hit
  -> 解析 target 中的 cluster label
  -> 读取 cluster_annotation.tsv 和 ADS_function.tsv
  -> 输出 hmm_result.tsv
```

若某条 query 的最佳 HMM hit 为 family `c`，则：

```text
ĉ_i^HMM = argmax_c acc(i,c)
```

输出包含：

```text
query
target
label
cluster_name
acc
qstart/qend/tstart/tend
representative
rep_ads_function
cluster_func_*
```

## 15. Foldseek 模式

Foldseek 模式使用 `scripts/structure_compare.py`，面向结构文件或结构目录。

流程：

```text
structure input
  -> foldseek easy-search
  -> result.tsv
  -> 按 prob 降序
  -> 每个 query 取 top hit
  -> 按 --prob-threshold 过滤
```

设 Foldseek 输出概率为 `prob(i,t)`，则：

```text
t*_i = argmax_t prob(i,t)
Pass if prob(i,t*_i) >= threshold
```

默认阈值：

```text
--prob-threshold 0.8
```

## 16. 输出文件

单文件 deep 预测输出：

```text
<work_dir>/prediction_results.tsv
<work_dir>/prediction_topk.tsv
<work_dir>/qc_report.txt
<work_dir>/qc_report.json
```

临时目录默认是当前工作目录下的 `temp/`，可用 `-temp` 指定。常见临时文件：

```text
protein_ids.txt
esm2_embeddings/*.pt
prost_embeddings/*.pt
paired_residue_embeddings/paired_pt/*.pt
hmm_results.domtblout
query_hmm_features_L2.npy
query_hmm_features_L2.txt
pipeline.log
```

single 模式不会生成 ProtT5 embedding 和 paired residue 目录；mix 模式会生成两套 residue embedding 和 paired residue 目录。

目录批处理时会合并：

```text
all_results.tsv
topk/all_prediction_topk.tsv
```

HMM-only 批处理会合并：

```text
all_hmm_result.tsv
```

Foldseek 批处理会合并：

```text
all_foldseek_result.tsv
```

## 17. 脚本间关系总结

```text
phads.py
  ├─ pyrodigal_viral.py             # DNA -> protein FASTA
  ├─ translate_to_embedding.py      # FASTA -> residue embedding
  ├─ hmm_to_npy.py                  # domtblout -> HMM feature matrix
  ├─ pair_residue_embeddings.py     # ESM2/ProtT5 residue pairing, mix only
  ├─ predict_residue_pool_gate.py   # single/mix 深度模型预测
  └─ structure_compare.py           # Foldseek 结构搜索
```

深度预测主路径：

```text
protein FASTA
  -> residue embedding
  -> HMM feature
  -> latent z_i
  -> prototype / multi-prototype / instance distance
  -> optional HMM+prototype judge rerank
  -> threshold filtering
  -> annotation expansion
  -> prediction_results.tsv + prediction_topk.tsv
```

整体上，`D:\pipeline` 是一个以 residue-level SDH-ProtoNet 为核心、兼容 ESM2（`single_model`）/ ProtT5 / mix 三套 4,539 蛋白 / 213 簇 / 213 维 HMM 模型、同时集成 HMM 证据、小原型、双轴解耦的 ADS 检测与家族阈值过滤、以及功能注释的端到端推理工作流。
