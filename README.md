# Scalable-Approximate-NonSymmetric-Autoencoder-for-Collaborative-Filtering-reproduction

在 [ReChorus](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5) 中复现 [SANSA，RecSys 2023](https://doi.org/10.1145/3604915.3608827)。提供两种因子分解实现、稠密 EASE 对照、三种框架基线和一个流行度校正实验。使用框架的 Amazon Grocery 与 MovieLens-1M 协议，评测每条正例与 99 个给定负例之间的排序。原论文的 MSD、Amazon Books 与本项目的评测协议不同。

## 复核已保存结果

进入本 README 所在目录。无需下载数据或训练，只需 NumPy 和 pandas 即可执行第一条命令。第二条另需 Matplotlib。

```bash
python analyze.py
python plots.py
```

第一条从匿名名次重新计算每次实验的 HR、NDCG（K 取 5、10、20），逐一对照记录，更新 results 下的 summary.csv、bootstrap.csv 和 segments.csv。第二条在 figures 下重绘报告图。请保留原有 results 作为校验基准。测试统计按事件平均，成对差值按用户整簇有放回抽样 2,000 次，种子 2026。固定已训练模型，区间不含重新选参或重新训练的不确定性。

## 从数据开始复现

实测环境为 Windows、Python 3.13.12、PyTorch 2.7.1+cu118、RTX 4060 Laptop 8 GB。使用独立环境，按硬件先安装匹配的 [PyTorch](https://pytorch.org/get-started/locally/)。无 GPU 时自动转 CPU，耗时会增加。建议至少 16 GB 内存。完整分解与 EASE 均需要平方级内存。

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

脚本从 GitHub 下载指定提交，按 rechorus_files.json 核对并取出所需源码、许可证、笔记本和 Grocery 三个划分。再从 GroupLens 获取 ML-1M 并预处理，运行数值测试，校验六个 CSV，训练基线和 SANSA 两个版本，结果写入独立的 rerun 目录。原始数据和框架缓存放在本目录的同级 tmp 下。若 CSV 已存在，仍会检查摘要。不要将包含私有数据的文件放进缓存。

若只准备环境，可运行以下命令。离线时预先将指定提交的 [ReChorus ZIP](https://codeload.github.com/THUwangcy/ReChorus/zip/c164ec4303cc20ddcfbd1b57de366a481811d1e5) 放到 ../tmp/framework.zip，把 [GroupLens 的 ml-1m.zip](https://grouplens.org/datasets/movielens/1m/) 放到 ../tmp/ml-1m.zip，或用 --movie-archive 指向本地压缩包。

```bash
python reproduce.py --prepare-only
python test_sansa.py -v
python check_runner.py --dataset Grocery_and_Gourmet_Food
python check_runner.py --dataset MovieLens_1M
```

check_runner.py 按已保存参数重新拟合，走 BaseReader → GeneralModel.Dataset → BaseRunner.predict 和 evaluate_method，将 173 行一批的结果与网格实验的 256 行一批结果逐条比较。核验新实验时加 --results rerun。不同 BLAS、PyTorch 或 GPU 版本可能产生微小数值差异，特别是近似并列分数。对照脚本采用严格校验。

也可在准备好数据后分步运行。post 路径要先读取同一输出目录中的 ICF 验证网格，以确定初始正则项。另一套数据将下列 MovieLens_1M 替换为 Grocery_and_Gourmet_Food。两套均完成后再做汇总。

```bash
python baselines.py --output rerun
python experiment.py --dataset MovieLens_1M --output rerun
python experiment.py --dataset MovieLens_1M --factor post --output rerun
# 对 Grocery_and_Gourmet_Food 同样运行上面两条 experiment 命令
python analyze.py --audit --results rerun
python plots.py --results rerun
```

## 实现与协议

- SANSA.py 继承 GeneralModel，只用训练集生成二值 X。按共现图非零度升序做对称置换。icf 路径逐列保留绝对值最大的下三角项，非正主元触发正则系数翻倍重试。post 路径用 SciPy LAPACK 完整 Cholesky 转成单位下三角 LDLᵀ 后全局截断。两者均实现 K₀ = 2I − L、按列最小残差更新、全局剪枝、解码器列缩放和输入残差。与[作者代码](https://github.com/glami/sansa/tree/reproduce_our_results)相比，更换了置换与分解后端，只做全列扫描，省略最差列微调。实现针对当前规模，未验证百万物品吞吐量。
- experiment.py 在每个数据集上尝试三个初始正则项、单因子密度 0.1%、0.5%、1% 和 0、1、2 轮扫描。按 dev NDCG@10 决定配置。后验路径沿用 ICF 入选的初始正则，再选密度和轮数。每一路径的 EASE 使用该路径最终生效的正则，无独立调参。两层的 CSR 值、索引与行指针计入模型字节数。fit_s 不含建 Gram、读数据、评测和总网格耗时。
- Pop 校正为候选内标准化的 SANSA 分数加 β 倍标准化的 log(1 + 训练频次)，β 在 0、0.05、0.15、0.3、0.6、1 中按验证集选择。它依赖候选集，不能当作全库指标。segments 按测试正例对应的训练频次中位数分组，tie 和 unique 另按 ICF 原始版的正例是否同分划分。
- baselines.py 调用框架的 POP、BPRMF、LightGCN 前向、损失和评测。LightGCN 采用等价 CSR 邻接构造以支持 CPU，按批向量化采样。随机模型用 42、43、44 三个种子，64 维，Adam，权重衰减 1e-6。BPRMF 批量 2048、学习率 0.003，LightGCN 两层、批量 8192、学习率 0.005。每条训练正例每轮均匀采一个训练未见负例。最多 50 轮，验证 NDCG@10 连续 7 轮无改善即停。
- 数据与预处理详见 [ReChorus 说明](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data)。Grocery 原样使用，6,363 个测试列表内有重复负例。MovieLens 以 4 分及以上为正反馈，按笔记本筛选，固定 UTC+8、同时间戳稳定排序，按时间跨度的 80% 与 90% 分界，去除验证和测试中的冷启动行，负采样种子分别为 1、2。测试集共 226 位用户、2,874 条记录。评分文件在本次运行中通过公开镜像获得，两个独立副本的 ratings.dat SHA-256 一致，见 prepare_movie.py。数据使用须遵守来源方条款，本仓库不分发原始数据。

## 测试结果

下表为 NDCG@10。随机模型取三种子均值。Post 指完整分解后截断，+Pop 表示加入流行度校正。两套数据最优单因子预算均为 1%，均选两轮扫描。

| 模型 | Grocery | MovieLens-1M |
| --- | ---: | ---: |
| POP | 0.1689 | 0.2810 |
| BPRMF | 0.2585 | 0.3044 |
| LightGCN | **0.3032** | **0.3088** |
| SANSA ICF | 0.2323 | 0.1941 |
| SANSA ICF +Pop | 0.2425 | 0.2341 |
| EASE，匹配 ICF | 0.2429 | 0.2996 |
| SANSA Post | 0.2439 | 0.2457 |
| SANSA Post +Pop | 0.2531 | 0.2753 |
| EASE，匹配 Post | 0.2429 | 0.2819 |

results 中不带 post 的 grid、final、calibration 和 diagnostics 对应 ICF。每个训练种子的 CSV 保存逐轮损失与验证成绩，npy 存正例排名或用户簇大小，npz 为匿名诊断量。audit.json 记录划分摘要与负例检查。框架按分数大于等于正例的候选数确定名次，同分取最末名次。

## 引用

1. M. Spišák et al. [Scalable Approximate NonSymmetric Autoencoder for Collaborative Filtering](https://doi.org/10.1145/3604915.3608827). RecSys, 2023, 763–770.
2. 王晨阳等. [ReChorus 综合高效易扩展的轻量级推荐算法框架](https://doi.org/10.13328/j.cnki.jos.006473). 软件学报, 2022, 33(4), 1430–1438.
3. H. Steck. [Embarrassingly Shallow Autoencoders for Sparse Data](https://doi.org/10.1145/3308558.3313710). WWW, 2019.
4. F. M. Harper and J. A. Konstan. [The MovieLens Datasets](https://doi.org/10.1145/2827872). ACM TiiS, 5(4), 2015, Article 19.
5. R. He and J. McAuley. [Ups and Downs](https://doi.org/10.1145/2872427.2883037). WWW, 2016. [Amazon Review Data](https://jmcauley.ucsd.edu/data/amazon/links.html).

