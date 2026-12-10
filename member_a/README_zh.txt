Member A：只用 Member B 特征的完整 Random Forest 实验
====================================================

本次按用户2026-12-09的新要求：只用B的19个价格／波动特征；明确授权正式使用7月测试集。
训练与上一版45列实验分开保存；原始底表和旧结果不改动。

输入和目标
----------
原底表为data-v1 trade_data.csv.gz。保持原来的5分钟价格补值上限、未知量不填0、
未知未来价格的目标无效。EPS=1e-6；y_H=log(未来H分钟RV+EPS)，不是分类概率。
H=5/15/30分别训练；将所有股票放进同一个pooled模型，没有股票编码或每股单独模型。

FEATURES严格来自原样保存的member_b.features_price_vol.model_features()，共19列：
ret_1, log_rv_1,
ret_5, abs_ret_5, log_rv_5, range_5, dist_high_5,
ret_15, abs_ret_15, log_rv_15, range_15, dist_high_15,
ret_30, abs_ret_30, log_rv_30, range_30, dist_high_30,
vratio_5_30, vratio_15_30。

没有Member C的act_*特征，也没有用成交量、成交金额或tick数作为模型输入。
不使用原来的45列load_feature_table，而由member_a/features_b_only.py读取底表，
调用原版B的add_price_vol_features和drop_zero_volatility；预测明确用df[FEATURES]。
B的特征内部还会生成一些辅助列，但这些辅助列不会自动加入模型。
保留完整分钟网格生成历史窗口，窗口按股票和交易日重置，不跨日、不用未来特征。
所有19列和对应y_H完整时才建模，不对缺失特征做插补。
Member C源码未打入本交付包。Member D的folds.py保留原样；它的独立演示入口
引用C的loader，但本实验只调用其中的折切分函数，不运行该演示入口。

切分与调参
----------
折1：1—2月训练，3月验证。
折2：1—3月训练，4月验证。
折3：1—4月训练，5月验证。
折4：1—5月训练，6月验证。
最终模型：1—6月训练，7月测试；8月完全排除。
每个训练期只用最后20%的交易日（至少5日）作内部留出，按内部RMSE最低选参数，
再在该训练期所有可用行上重拟合。边界在交易日之间，未来目标不跨收盘。
7月不用于选参数、选特征、早停或重新修改模型；frozen_protocol.json记录事先固定的协议。
每个H最终参数在测试预测之前写入frozen_final_parameters_H*.json。

300棵树，bootstrap=True，max_samples=None。每棵树抽样次数等于整个训练集行数，
允许重复，这是随机森林的常规有放回抽样；取消了之前20,000行的上限。
全部27组组合：min_samples_leaf={10,50,100}，max_features={0.33,0.67,1.0}，
max_depth={12,20,None}。每个H、每个训练期均独立搜索27组，seed=42，8线程。
总计405次搜索拟合（3×5×27），15次重拟合（3×5）。
参数CSV中max_depth空白表示None（不限深度）；max_samples空白表示None（完整bootstrap）。
最终1—6月训练的三份森林保存为models/rf_H*_foldtest.joblib，验证折权重不保存。

评分
----
基线是过去H分钟的log_rv_H，与模型在完全相同的行上比较。
共享member_b.metrics提供RMSE、MAE、QLIKE、Spearman和相对基线R²。
相对基线R²=1-SSE_model/SSE_baseline，是MSE改善比例，不是普通均值基线的R²。
self_check中all表示把四折验证预测拼起来重算指标，test才表示独立7月测试。
验证分数和测试分数分开，不混合报告。
共享零波动规则保留：过去或未来H分钟零波动时排除该目标；未来规则实际沿用
np.isclose(y_H,log(EPS))。排除未来零波动用到了结果信息，评价适用于筛选后的样本。
当前指标仍来自队友提供的版本，Ricky确认后若改变定义，可用保存的预测重新评分。

文件
----
results/preds/：3份四折验证预测，H=5/15/30。
results/test_preds/：3份正式7月预测，fold=test。
预测列：asset,timestamp,horizon,fold,model,setup,variant,y_pred。
时间为America/New_York；model=rf，setup=pooled，variant=b19_full。
variant刻意区别于旧main，避免团队把19列和45列实验误混。
results/models/：3份最终模型文件，可加载复用；必须使用相同19列及其顺序。
results/self_check.csv、self_check_side_by_side.csv：每折、四折合并和7月测试对照基线。
results/metrics_by_asset.csv：按股票区分validation/test的评分。
results/search_log.csv、selected_parameters.csv、candidate_configs.json：搜索和选参记录。
results/split_summary.csv、fold_checks_H*.csv、independent_split_check.csv：日期与样本检查。
results/feature_importance_H*.png：四个验证模型的平均分裂重要性。
results/final_feature_importance_H*.png：最终1—6月模型的分裂重要性。
重要性不是因果关系，也不能证明添加或删除某个特征的收益；相关特征会分摊重要性。
results/manifest.json、refit_runtime.csv、run_console.log：实际参数、版本和运行时间。
results/verification_report.json：重新读取模型和结果的独立核验。
RESULTS_SUMMARY_EN.txt：完成后生成的英文结果说明。

复现
----
在本包根目录运行（原始底表另行提供，本包不重复打包底表）：

    uv sync --frozen
    uv run python -m unittest -v member_a.test_b_only
    uv run python -m member_a.run_random_forest \
      --data /absolute/path/to/trade_data.csv.gz \
      --output-dir results_reproduced --save-models

代码将特征缓存放入.rf_cache，可传--cache-dir改变位置。
完成每个候选后保存日志，每折完成后保存checkpoint；同参数同数据可续跑。
参数、数据或源码改变时应使用新结果目录，不混合旧checkpoint。
校验命令：

    uv run python -m member_a.verify_and_summarize \
      --data /absolute/path/to/trade_data.csv.gz \
      --table .rf_cache/feature_table_Jan_Jul_B19.parquet --output-dir results_reproduced

joblib文件只应加载本项目已知来源的文件。依赖版本由uv.lock和requirements.txt固定。
此包未上传GitHub，也未发给组员。

结果解释边界
------------
本次相对于旧版同时改变了特征数、抽样预算和搜索组合。两次分数差不能只归因于
移除C的特征；若研究C特征的增益，需要固定其他设置的对照实验。
本次7月已正式用于最终测试。后续若基于该分数反复改模型，7月就不再是未见测试集。
