# 接口契约与数据规范（SPEC）

## 1. 模块依赖拓扑（严格 DAG）

```text
M1 vintage_lex_recall ──┐
M2 terroir_vec_recall ──┼──> M3 cellar_score_fuser ──> M4 thermal_ship_guard ──> M5 ips_vintage_debias ──┐
M6 stock_freeze_sync  ──┴───────────────────────────┘                                                    ├──> M7 sommelier_eval_log
                                                                                                         └── (core/cellar_wal_db)
```

跨模块调用仅允许经由各子包公开的 `__init__.py`、`contracts.py` 或 `service.py` 门面，禁止直接导入其他子包的私有引擎实现文件。

## 2. 核心业务对象契约

### 2.1 酒窖酒款批次（Catalog Item）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `lot_id` | `str` | 唯一入窖批次编号（如 `LOT-BDX-2016-01`） |
| `wine_name` | `str` | 酒款全称 |
| `estate` | `str` | 酒庄/生产商名称 |
| `appellation` | `str` | 产区/分级描述（支持中英法混排） |
| `vintage` | `int` | 年份（四位数字） |
| `varietals` | `list[str]` | 葡萄品种列表 |
| `cellar_zone` | `str` | 所属恒温酒窖分区（如 `BURGUNDY_VAULT_A`、`CHAMPAGNE_CHILL_C`） |
| `sensitivity_category` | `str` | 温敏等级（如 `grand_cru_burgundy`、`vintage_champagne`） |
| `aroma_vector` | `dict[str, float]` | 12 维风味结构向量（酸度、单宁、橡木、矿物、红果、黑果、柑橘、花香、香料、咸鲜、陈年、酒体） |
| `exposure_history` | `dict` | 历史展示位次 `avg_display_rank`、曝光 `impressions`、点击 `clicks`、成单 `orders` |

### 2.2 禁发规则与版本令牌（M6 `stock_freeze_sync`）

- `ThermalEmbargoRule`: `rule_id`, `scope_route`（干线编码或 `*`）, `scope_zone`（温区编码或 `*`）, `action`（`HARD_EMBARGO` / `TEMP_LOCK` / `CONDITIONAL_REEFER` / `ALLOW`）, `priority`（整数优先级）, `max_ambient_c`（闭区间触发温度 °C）, `reason`。
- `FreezeStateToken`: `(manifest_key, version, policy_hash)`，其中 `policy_hash` 是按 `(rule_id, scope_route, scope_zone, action, priority)` 规范排序后的 SHA-256 摘要。
- 乐观锁语义：提交必须携带 `expected_version`，SQLite WAL 在 `BEGIN IMMEDIATE` 事务中检查 `WHERE manifest_key = ? AND version = ?`，不匹配时抛出 `StaleVersionConflictError`（HTTP `409 Conflict`，CLI 退出码 `2`）。

### 2.3 规则冲突裁决格序（M4 `thermal_ship_guard`）

动作严重度格序固定为：

`HARD_EMBARGO (4) > TEMP_LOCK (3) > CONDITIONAL_REEFER (2) > ALLOW (1)`

裁决排序键为 `(-severity, -priority, -specificity, rule_id)`，其中：
- `specificity`：精确线路 `+2`，精确温区 `+1`，通配符 `+0`。
- 边界规则：沿途气温与酒窖实测温度均采用 `>=` 闭区间触发；温度遥测缺失、`NaN`/`Inf` 或超出 `[-30°C, 65°C]` 物理范围时，触发故障安全拦截 `SYS-FAIL-CLOSED-TELEMETRY`。

### 2.4 守恒不变式（M7 `sommelier_eval_log`）

对单次选酒推荐与禁发联动运行，必须严格满足：

1. 集合互不相交：`embargoed_ids ∩ (recommended_ids ∪ overflow_ids) = ∅` 且 `recommended_ids ∩ overflow_ids = ∅`。
2. 集合守恒：`recalled_ids = recommended_ids ∪ overflow_ids ∪ embargoed_ids`。
3. 计数守恒：`unique_recalled_count = eligible_recommended_count + embargo_intercepted_count + overflow_truncated_count`。

## 3. HTTP API 路由清单

| 方法 | 路径 | 所属模块 | 说明 |
| --- | --- | --- | --- |
| `GET` | `/healthz` | `core` | 健康检查，返回 WAL 模式、当前 `freeze_version` 与 `policy_hash` |
| `GET` | `/routes` | `core` | 返回全部已注册 HTTP 路由说明 |
| `GET` | `/api/freeze/state` | M6 | 查询当前 SQLite WAL 冻结清单、缓存失效统计与变更历史 |
| `POST` | `/api/freeze/commit` | M6 | 提交单条规则 upsert 或完整规则集替换（带乐观锁 `expected_version`） |
| `POST` | `/api/recall/lexical` | M1 | 执行产区/年份/酒庄 BM25 检索与 LSE 稳定校准 |
| `POST` | `/api/recall/terroir` | M2 | 执行风味香气 Welford 标准化余弦召回 |
| `POST` | `/api/recall/fuse` | M3 | 执行 RRF + 分位数多路融合并走冻结版本绑定缓存 |
| `POST` | `/api/guard/evaluate` | M4 | 执行恒温仓配多规则冲突裁决与禁发拦截 |
| `POST` | `/api/debias/rerank` | M5 | 执行截断 IPS / SNIPS 历史曝光位置纠偏 |
| `POST` | `/api/pipeline/recommend` | M1-M7 | 执行完整多路召回、禁发拦截、位置纠偏与守恒落账 |
| `GET` | `/api/audit/summary` | M7 | 查询 SQLite WAL 审计台账聚合指标与最近记录 |

## 4. SQLite WAL 表结构

- `freeze_manifests`: 当前活跃温区/干线禁发清单主表（`manifest_key` 主键、`version`、`policy_hash`、`rules_json`）。
- `freeze_change_history`: 版本推进历史表（`prev_version`、`new_version`、`policy_hash`、`change_reason`）。
- `sommelier_audit_runs`: 侍酒师选酒与禁发审计台账表（`run_id`、`freeze_version`、各阶段计数、`conservation_ok`、`payload_json`）。
