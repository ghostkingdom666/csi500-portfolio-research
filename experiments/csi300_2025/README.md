# 沪深300原论文同期实验交付

维护人 Zason42。实验补充了任务一的数据整理和任务二的模型求解，使用原论文的估计与检验日期检查模型在沪深300上的表现。

## 先看这里：唯一口径与文件关系

最终报告以 `paper_style` 为任务2主模型。默认输入是日简单收益，主结果在 `results/`；对数收益只是一项平行敏感性实验，结果在 `results_log/`，不会覆盖默认结果。

|名称或文件|实际作用|是否主模型|
|---|---|---|
|`task02/models.py`|提供目标向量和非负 ℓ₁ 求解器，是底层公共工具，本身不是一套独立策略|否|
|`analysis/portfolio_diagnostics.py`|在公共求解器外实现论文口径的目标计算、十折选 λ、ridge 与系数截断；生成 `paper_style`|是|
|`task02/cross_validation.py`|实现另一种数值处理口径的十折选 λ；与公共求解器一起生成 `l1_cv`|否，作为实现对照保留|
|`experiments/csi300_2025/run_models.py`|统一入口，调用以上模块，生成权重、净值和指标|不是新模型|
|`task03/evalcore.py`|只负责组合净值和评价指标；不参与任务2选股或定权|否|

因此不能删除 `models.py`，因为论文口径实现也调用其中的 `lasso` 求解器。`l1_cv` 可以从最终报告主表降为对照，但不建议删除：它能显示结果对数值实现细节是否敏感。任何组员引用结果时，应把 `paper_style` 写成“论文口径主模型”，把 `l1_cv` 写成“数值处理对照”，不得再把 `l1_cv` 标为主模型。

## 实验设计

|项目|本次设置|
|---|---|
|股票名单|BaoStock 查询的2025-03-31沪深300成分，共300只|
|估计期|2023-07-03至2025-03-31，423个交易日|
|估值锚点|2025-03-31收盘|
|检验期|2025-04-01至2025-04-30，21个交易日|
|合格股票|299只，按估计期完整性筛选|
|原始数据|日后复权收盘价、未复权OHLC、成交量、成交额、涨跌幅、交易及ST状态、上市日期、交易日历|
|收益单位|日简单收益小数，0.01表示1%|
|费用|零交易成本|

模型用截止日数据估计，并以同日收盘作为回溯估值锚点，对应原论文日期口径。收益表按收盘价估值，不包含收盘后下单的延迟。原论文数据来自聚源，清洗后278股；本次来自BaoStock，299股。股票范围、来源和计算口径随数据一起记录，结果为同期公开数据实验。

## 任务一的数据交付

`build_data.py` 从冻结原始文件重建输入。逐股检查代码、日期唯一性、交易日历、正价格、OHLC关系、成交量额和交易状态。按估计期有限收益筛选，不填补未知收益，不裁剪涨跌。华勤技术603296.SH因估计期历史不足排除。检验期完整性在名单确定后单独验收。

|文件|内容及下游用途|
|---|---|
|raw/adjusted、raw/unadjusted|逐股日行情原始快照，adjustflag分别为1、3|
|raw/members.csv、calendar.csv、stock_basic.csv|名单、交易日历与上市资料|
|data/assets.csv|300只股票、代码名称、选入状态、排除原因、上市日和缺失数|
|data/prices_long.csv|原始/复权价、成交量额、复权比率和交易状态长表|
|data/estimation_returns.csv|423×299估计收益矩阵，按asset_id列对齐|
|data/holding_returns.csv|21×299检验收益矩阵|
|data/entry_status.csv|估值锚点逐股交易状态、成交量和价格限制筛查|
|data/status_exceptions.csv|停牌、一字价格及接近涨跌幅限制的记录|
|data/quality.json、manifest.json|质量统计、日期说明与逐文件SHA256|

另提供平行的自然对数收益数据：`data/log_returns_wide.csv`（完整300只股票池）、`data/estimation_log_returns.csv`（423×299）、`data/holding_log_returns.csv`（21×299）和`data/benchmark_log_returns.csv`。定义为
\[g_{i,t}=\ln(P^{adj}_{i,t}/P^{adj}_{i,t-1})=\ln(1+r_{i,t}),\]
其中价格为后复权收盘价，收益为小数。日期、资产列顺序、缺失规则与简单收益数据一致；不填补缺失，也不对极端收益裁剪。新增数据是并行口径。默认运行仍读取简单收益矩阵；只有显式传入 `--return-basis log` 时才读取对数收益矩阵。

组合层不能直接将各股票的对数收益按权重相加。每日再平衡组合应按
\[g_{p,t}=\ln\left(\sum_i u_i e^{g_{i,t}}\right)\]
计算。一次建仓后持有时，权重会随价格漂移；应从组合净值的相邻日对数差计算，或先更新期初权重再用同一聚合式。`task03/evalcore.py` 的 `portfolio_log_returns` 提供这两种组合持有规则的计算接口。

成交量单位为股，成交额单位为元，价格为元。收益使用后复权收盘价比值。近涨跌幅限制按主板10%、ST5%、科创/创业板20%的阈值预筛，容差0.2个百分点，用于定位检查记录。收盘有成交不代表任意资金规模都能按该价成交。2025年3月底的名单回溯至2023年，估计样本仍有成分选择效应。

## 任务二的模型与实现

设收益矩阵为 R，原始非负系数为 w，目标向量 y 为任务卡所定义的常数目标收益。目标收益由估计期均值、样本协方差及不完全Beta校正计算，日频参数 σ=0.04。

$$\min_{w\ge0}\|y-Rw\|_2^2+\lambda\sum_i w_i,\qquad u_i=w_i/\sum_jw_j.$$

ℓ₁惩罚使部分系数变为0，u是最终资金比例。优化过程使用历史数据估计收益与风险，检验数据仅参与定权后的业绩计算。目标风险参数作用于原始系数的选参准则，归一化后的投资风险需另外计算。

`run_models.py` 直接调用仓库现有模块，并输出四个组合。

|model_id|实现内容|
|---|---|
|paper_style|论文口径主模型；analysis/portfolio_diagnostics.py，原论文十折、协方差加1e-6I、直接积分、原始系数≤1e-4截断后归一化|
|l1_cv|数值处理对照；task02/cross_validation.py与models.py，稳定Beta计算、无协方差ridge、随机十折选参|
|l1_eta_0.01|同一主问题，固定λ=0.01λmax作对照|
|equal|同一299股池等权|

十折seed=42。每折用380或381天估计、42或43天验证，对[0,10]均匀100个λ检查验证期原始系数组合方差与0.04²的差距。取各折最佳λ的平均值，再用423天重新求解。`cv_selection.json`保留完整折索引和所有候选得分，`cv_scores.csv`共1000条。

求解器将非负ℓ₁目标等价改写为NNLS，并检查原目标的KKT条件。固定输入的凸优化规模为423×299，本地即可运行。每组实际耗时记录在diagnostics.json中，包含选参的耗时不可与仅最终求解耗时混为一谈。

净值与指标调用第3人`task03/evalcore.py`。主表使用一次建仓后持有，另输出每日恢复目标权重的论文口径。权重包含model_id、asset_id、raw_coefficient、invested_weight、日期和状态，可直接交给第3人读取。

## 结果及组内交接

|方法|持仓数|买入持有累计收益|最大回撤幅度|每日恢复权重累计收益|
|---|---:|---:|---:|---:|
|论文口径主模型|9|+8.56%|5.80%|+8.83%|
|数值处理对照版|13|+6.97%|5.04%|+7.23%|
|固定η=0.01|13|+4.78%|4.48%|+5.02%|
|同池等权|299|−3.48%|8.17%|−3.31%|
|沪深300价格指数|—|−3.00%|7.67%|—|

论文口径主模型在这21天里跑赢等权约12.03个百分点，最大回撤低于等权和指数。数值处理对照版比固定参数版高约2.19个百分点。一个月结果不能推断长期有效，也不把月收益外推的年化数作为实际年度业绩。

第3人使用results/weights.csv中的invested_weight，并按asset_id对齐data/holding_returns.csv。第4人引用results/metrics.csv和本说明。

## 从冻结快照复跑

在仓库根目录，使用Python 3.12安装固定依赖，然后运行以下命令。

```powershell
python -m pip install -r experiments/csi300_2025/requirements.txt
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python experiments/csi300_2025/build_data.py
python experiments/csi300_2025/build_log_returns.py
python experiments/csi300_2025/run_models.py
python experiments/csi300_2025/verify.py
python experiments/csi300_2025/crosscheck.py
python experiments/csi300_2025/evaluate_task03.py
```

verify.py从导出的系数和收益重新算目标、KKT、归一化、8条净值和收益/回撤，检查十折索引、候选排序、输入哈希及时间边界。验证结果见results/verification.json。需要重新获取未复权核查字段时运行acquire_details.py，复现已发表结果使用冻结快照。

`crosscheck.py`用仓库留存的腾讯独立行情核对与本次名单重合的12股在3月31日、4月30日的24个原始收盘价（全部一致），输出results/source_crosscheck.csv。重新下载后复权与名单快照可运行`python experiments/csi300_2025/acquire_snapshot.py --output <新目录>`，下载结果另存以保留现有输入。

## 对数收益率实验

使用已提交的对数收益矩阵，股票池和时间窗口与简单收益率实验相同。在仓库根目录运行：

```powershell
python experiments/csi300_2025/run_models.py --return-basis log
python experiments/csi300_2025/verify.py --return-basis log
python experiments/csi300_2025/evaluate_task03.py --return-basis log
```

资产日对数收益为 $g_{i,t}=\ln(P_{i,t}/P_{i,t-1})$。估计阶段将 $g_{i,t}$ 放入原非负 ℓ₁ 回归及十折选参，$Gw$ 是线性回归信号，仍以原始系数的投影方差做选参。
回测阶段的准确组合日对数收益是 $\ln(\sum_i u_{i,t-1}e^{g_{i,t}})$，其中 $u_{i,t-1}$ 为当日开始时的资金占比。每日再平衡使用目标权重，一次建仓持有使用随价格漂移的权重，净值等价于 $V_t=\sum_i u_{i,0}\exp(\sum_{s=1}^t g_{i,s})$。累计收益与风险指标仍由净值计算。

任务二输出至 `results_log/`。任务三读取其中的权重，在 `results_task03_log/` 统一复算净值。MV、CVaR、VaR 使用原来的日简单收益估计及风险限额，便于隔离任务二收益表示变化的影响。
两种收益口径的 `verify.py` 都分别独立重放 `paper_style` 主模型与 `l1_cv` 对照版的十折选参，各重算 1,000 个候选，并将复算的最终 λ 绑定到导出系数的 KKT 检查。验算还用资产增长因子独立重建两种持仓政策的净值。

|对数收益估计方法|持仓数|买入持有累计收益|最大回撤幅度|
|---|---:|---:|---:|
|论文口径主模型|11|+7.45%|4.83%|
|数值处理对照版|13|+6.18%|4.50%|
|固定η=0.01|13|+4.68%|4.25%|
|同池等权|299|−3.48%|8.17%|

## 数据可视化

运行`python experiments/csi300_2025/visualize_data.py`，离线生成`visualizations/index.html`及三张SVG图。默认OHLC样例为浦发银行（`sh.600000`），可用`--asset sh.600009`等参数更换样例证券。收益折线为沪深300指数后复权对数收益率；分布图为299只研究子集在估计期和检验期的资产-日对数收益率。蜡烛图的OHLC价格未复权，适合展示日内开高低收结构，不用于计算收益。

## 任务3 公共评价补充（2026-11-29）

`evaluate_task03.py` 复用仓库 `task03` 的 `evalcore`/`benchmarks`，在本实验的 21 天窗口上补齐四类基准（等权由任务2 交付，另补 MV、CVaR95、VaR 启发式），并独立复算任务2 的 4 个模型。结果、参数依据、VaR 退化说明与校验记录见 [results_task03/README.md](results_task03/README.md)。

在仓库根目录运行：

```bash
python experiments/csi300_2025/evaluate_task03.py
```

该脚本只读本实验的 `data/` 与 `results/weights.csv`，输出到 `results_task03/`。
