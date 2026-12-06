# 进口精品葡萄酒多路召回与恒温仓配禁运联动 — 技术深度与架构登记

- **领域方向**：`AI/ML - 搜索与推荐`
- **交付形态**：纯 Python 3.11 标准库后端（CLI + `ThreadingHTTPServer` HTTP API + SQLite WAL）
- **核心业务流**：侍酒师选酒检索意图 + 酒窖温区高温停发清单 → 校准多路融合选酒候选池 + 超温禁发批次拦截单

## 功能模块

| 编号 | 模块子包 | 核心职责与状态联动 | 核心文件 | 独立测试 |
| --- | --- | --- | --- | --- |
| M1 | `vintage_lex_recall` | 产区/年份/酒庄双语 BM25Okapi 文本召回、重音折叠、同义扩展与 Log-Sum-Exp 极端分值稳定归一 | `src/wine_cellar_recall/vintage_lex_recall/contracts.py`, `src/wine_cellar_recall/vintage_lex_recall/bm25_scorer.py`, `src/wine_cellar_recall/vintage_lex_recall/service.py` | `tests/test_vintage_lex_recall.py` |
| M2 | `terroir_vec_recall` | 12 维风味香气向量余弦检索、单趟 Welford 在线均值方差标准化、零方差维防除零与零范数安全余弦 | `src/wine_cellar_recall/terroir_vec_recall/contracts.py`, `src/wine_cellar_recall/terroir_vec_recall/aroma_index.py`, `src/wine_cellar_recall/terroir_vec_recall/service.py` | `tests/test_terroir_vec_recall.py` |
| M3 | `cellar_score_fuser` | 多路异构分数 RRF + 经验分位数秩融合、正仿射尺度不变性、空命中/单路失效降级与冻结版本绑定缓存 | `src/wine_cellar_recall/cellar_score_fuser/contracts.py`, `src/wine_cellar_recall/cellar_score_fuser/rank_calibrator.py`, `src/wine_cellar_recall/cellar_score_fuser/service.py` | `tests/test_cellar_score_fuser.py` |
| M4 | `thermal_ship_guard` | 恒温酒窖温区限值、沿途高温季停发路线、华氏/摄氏换算、多规则优先级冲突裁决与故障安全拦截单生成 | `src/wine_cellar_recall/thermal_ship_guard/contracts.py`, `src/wine_cellar_recall/thermal_ship_guard/embargo_arbiter.py`, `src/wine_cellar_recall/thermal_ship_guard/service.py` | `tests/test_thermal_ship_guard.py` |
| M5 | `ips_vintage_debias` | 历史曝光位置偏置 IPS / SNIPS 逆倾向加权纠偏、截断权重防方差爆炸、Kish 有效样本量监控、低样本量纠偏权重收缩、零曝光冷启动中性先验与差评保底、酒窖多样性交织与溢出批次追踪 | `src/wine_cellar_recall/ips_vintage_debias/contracts.py`, `src/wine_cellar_recall/ips_vintage_debias/propensity_adjuster.py`, `src/wine_cellar_recall/ips_vintage_debias/service.py` | `tests/test_ips_vintage_debias.py` |
| M6 | `stock_freeze_sync` | SQLite WAL 禁发温区清单持久化、`BEGIN IMMEDIATE` 乐观锁 CAS 版本推进与规范化 SHA-256 策略哈希计算 | `src/wine_cellar_recall/stock_freeze_sync/contracts.py`, `src/wine_cellar_recall/stock_freeze_sync/wal_registry.py`, `src/wine_cellar_recall/stock_freeze_sync/service.py` | `tests/test_stock_freeze_sync.py` |
| M7 | `sommelier_eval_log` | 多路召回与履约拦截全量审计台账、批次数量与集合守恒核验（禁止禁发泄漏）、每批名次与酒窖绑定台账、酒窖多样性汇总与原子 JSON 报告落盘 | `src/wine_cellar_recall/sommelier_eval_log/contracts.py`, `src/wine_cellar_recall/sommelier_eval_log/ledger_auditor.py`, `src/wine_cellar_recall/sommelier_eval_log/service.py` | `tests/test_sommelier_eval_log.py` |

## 状态与版本跨模块联动

1. `stock_freeze_sync`（M6）在 SQLite WAL 中以 `BEGIN IMMEDIATE` 乐观锁提交温区/干线停发清单版本 `version` 与规范化 `policy_hash`。
2. `FreezeStateToken(manifest_key, version, policy_hash)` 传递至 `cellar_score_fuser`（M3），任何版本或策略哈希变化立即触发 `VersionedFusionCache` 失效并重算融合候选池。
3. `thermal_ship_guard`（M4）实时读取 M6 最新提交的 `FreezeManifestSnapshot`，对融合候选池执行多规则冲突裁决，拆分出可发运候选与正式拦截单。
4. `ips_vintage_debias`（M5）仅在 M4 放行候选内做截断 IPS/SNIPS 位置纠偏，绝不复活已被禁发的酒款批次，并记录被 Top-K 截断的 `overflow_lot_ids`。
5. `sommelier_eval_log`（M7）校验 `recalled == recommended ∪ overflow ∪ embargoed` 守恒不变式，并在 SQLite WAL 中落账。

## 陷阱登记

| 陷阱编号 | 工程风险与防线设计 | 处理位置 | 验证测试 |
| --- | --- | --- | --- |
| TRAP-19 | 多规则优先级冲突裁决：当 VIP 放行（`ALLOW`）、仓检暂扣（`TEMP_LOCK`）与高温硬停发（`HARD_EMBARGO`）同时命中时，按安全严格度格序与优先级确定性裁决，消除列表顺序依赖 | `src/wine_cellar_recall/thermal_ship_guard/embargo_arbiter.py:198` | `tests/test_thermal_ship_guard.py::TestThermalShipGuard::test_trap_19_priority_conflict_arbitration` |
| TRAP-25 | 温度边界闭区间与缺失遥测故障安全拦截：沿途气温与酒窖温区采用 `>=` 闭区间触发阈值，校验 °F/°C 转换，缺失/NaN/超物理范围遥测一律故障安全拦截 | `src/wine_cellar_recall/thermal_ship_guard/embargo_arbiter.py:40` | `tests/test_thermal_ship_guard.py::TestThermalShipGuard::test_trap_25_exact_closed_interval_ambient_boundary`, `tests/test_thermal_ship_guard.py::TestThermalShipGuard::test_trap_25_missing_and_impossible_telemetry_fail_closed` |
| TRAP-26 | SQLite WAL 乐观锁并发写保护：使用 `BEGIN IMMEDIATE` 与 `WHERE manifest_key = ? AND version = ?` CAS 更新，过期版本写请求显式抛出 `StaleVersionConflictError`（HTTP 409 / CLI exit 2） | `src/wine_cellar_recall/stock_freeze_sync/wal_registry.py:107` | `tests/test_stock_freeze_sync.py::TestStockFreezeSync::test_trap_26_optimistic_lock_conflict` |
| TRAP-31 | 极端 BM25 分值数值稳定归一：采用最大值平移 Log-Sum-Exp Softmax 与 `log1p` 有界校准，防止 `+1e4` / `-1e4` 分值导致 `math.exp` 上溢或 `0/0` NaN | `src/wine_cellar_recall/vintage_lex_recall/bm25_scorer.py:83` | `tests/test_vintage_lex_recall.py::TestVintageLexRecall::test_trap_31_extreme_score_lse_stability` |
| TRAP-32 | Welford 单趟在线统计与零方差防除零：单趟递推均值方差避免大偏移量相消误差，对常量/零方差风味维直接置 0.0 标准化值，杜绝 `ZeroDivisionError` 与 NaN 传播 | `src/wine_cellar_recall/terroir_vec_recall/aroma_index.py:15`, `src/wine_cellar_recall/terroir_vec_recall/aroma_index.py:136` | `tests/test_terroir_vec_recall.py::TestTerroirVecRecall::test_trap_32_welford_zero_variance_guard`, `tests/test_terroir_vec_recall.py::TestTerroirVecRecall::test_trap_32_welford_large_offset_precision` |
| TRAP-43 | 异构多路分数融合尺度不变性：摒弃裸分数线性加权，改用并列感知的经验分位数与 RRF 秩融合，单路分值正仿射缩放 1000 倍仍保持排序与融合分完全不变 | `src/wine_cellar_recall/cellar_score_fuser/rank_calibrator.py:20` | `tests/test_cellar_score_fuser.py::TestCellarScoreFuser::test_trap_43_heterogeneous_scale_invariance`, `tests/test_cellar_score_fuser.py::TestCellarScoreFuser::test_trap_43_anti_naive_counterexample_linear_breaks_on_scale_shift` |
| TRAP-50 | 空命中与单路失效降级保护：当文本或风味某一路无命中、全为 NaN 或全部为空时，动态对存活通道重归一权重或返回结构化 `EMPTY_ALL_CHANNELS` 结果 | `src/wine_cellar_recall/cellar_score_fuser/rank_calibrator.py:63` | `tests/test_cellar_score_fuser.py::TestCellarScoreFuser::test_trap_50_empty_channel_fallback_protection` |
| TRAP-54 | 策略配置规范哈希与缓存失效联动：对排序后的禁发规则集生成确定性 SHA-256 哈希并与版本号组成 `FreezeStateToken`，配置变更立即清空 M3 旧缓存 | `src/wine_cellar_recall/stock_freeze_sync/wal_registry.py:22`, `src/wine_cellar_recall/cellar_score_fuser/rank_calibrator.py:215` | `tests/test_stock_freeze_sync.py::TestStockFreezeSync::test_trap_54_policy_hash_cache_invalidation`, `tests/test_cellar_score_fuser.py::TestCellarScoreFuser::test_trap_54_cache_hit_and_invalidation_on_freeze_token_drift` |
| TRAP-58 | 低样本量纠偏权重收缩：选酒入口给零曝光新品极低初值、样本量萎缩时仍套用固定纠偏权重，个别点击即可拉偏终排。按酒款自身曝光数对每款酒的纠偏混合权重做线性收缩 `effective_alpha = blend_alpha * impressions / shrinkage_floor_impressions`，零曝光收缩为 0、回归融合分排序；原始 IPS 权重与 Kish ESS 监控不被修改，纠偏分漂移随收缩系数等比缩小 | `src/wine_cellar_recall/ips_vintage_debias/propensity_adjuster.py:71` | `tests/test_ips_vintage_debias.py::TestTrap58SampleSizeShrinkage` |
| TRAP-59 | 冷启动新酒保底：零曝光酒改赋中性反馈先验（`cold_start_prior_rate`，默认 0.5）而非极低初值，并在终排后施加硬保底——无历史曝光的新酒不得排在观测反馈低于 `poor_feedback_rate` 的老酒之后；保底仅在排序真的会违规时提升新酒，不会把新酒抬到反馈良好的老酒之前 | `src/wine_cellar_recall/ips_vintage_debias/propensity_adjuster.py:99` | `tests/test_ips_vintage_debias.py::TestTrap59ColdStartFloor` |
| TRAP-60 | 多酒窖可发时终排不得只出一个酒窖：按融合分稳定贪心交织 `cellar_zone`，同一酒窖连续上榜不超过 `max_consecutive_same_cellar`（默认 2），无其它酒窖候选时不强行打散；每条终排带 1 基名次与酒窖，M7 台账 `batch_rank_ledger` 记录全量名次（含溢出）与酒窖，`cellar_diversity` 汇总多样性，防止单窖垄断批次 | `src/wine_cellar_recall/ips_vintage_debias/propensity_adjuster.py:145`, `src/wine_cellar_recall/sommelier_eval_log/ledger_auditor.py:66` | `tests/test_ips_vintage_debias.py::TestTrap60CellarDiversification`, `tests/test_sommelier_eval_log.py::TestSommelierEvalLog::test_batch_rank_ledger_records_every_rank_with_cellar_zone`, `tests/test_end_to_end.py::TestEndToEndCellarSystem::test_selection_entry_writes_rank_cellar_ledger_and_diversifies` |
