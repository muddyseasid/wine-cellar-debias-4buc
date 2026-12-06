> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 进口精品葡萄酒多路召回与恒温仓配禁运联动 (`wine_cellar_recall`)

纯 Python 3.11 标准库实现的精品葡萄酒侍酒师选酒多路召回与冷链高温禁发联动后端服务。系统将文本检索、风味向量检索、尺度不变多路融合、恒温仓配多规则拦截、历史位置偏置 IPS 纠偏、SQLite WAL 乐观锁清单同步与守恒审计台账拆分为 7 个物理隔离的领域子包。

## 核心能力与架构

- **M1 `vintage_lex_recall`**：支持中/英/法文重音折叠与葡萄酒产区同义词扩展的 BM25Okapi 文本召回，结合最大值平移 Log-Sum-Exp Softmax 抵御极端分值溢出。
- **M2 `terroir_vec_recall`**：12 维风味与结构向量余弦检索，采用单趟 Welford 在线统计避免大偏移相消误差，并对零方差维度与零范数查询做防除零保护。
- **M3 `cellar_score_fuser`**：RRF + 并列感知经验分位数多路融合，保障异构通道正仿射尺度不变性；支持空命中/单路失效平滑降级，并将结果缓存与 M6 冻结版本和策略哈希强绑定。
- **M4 `thermal_ship_guard`**：恒温酒窖分区温度与夏季高温干线联动拦截，依据安全严格度格序裁决 `HARD_EMBARGO / TEMP_LOCK / CONDITIONAL_REEFER / ALLOW` 多规则冲突，缺失或越界遥测执行故障安全拦截。
- **M5 `ips_vintage_debias`**：基于截断逆倾向权重（IPS / SNIPS）对放行酒款执行历史展示位置纠偏，严格隔离禁发批次并追踪 Top-K 溢出批次。内置三道排序防线：低样本量纠偏权重线性收缩（TRAP-58，个别点击无法主导排位）、零曝光冷启动中性先验与"不得排在差评老酒之后"硬保底（TRAP-59）、多酒窖可发时的酒窖交织多样性（TRAP-60，同窖连出不超过 2）。
- **M6 `stock_freeze_sync`**：基于 SQLite WAL 与 `BEGIN IMMEDIATE` 乐观锁 CAS 推进温区禁发清单版本，生成顺序无关的规范 SHA-256 策略哈希。
- **M7 `sommelier_eval_log`**：核验召回、推荐、溢出与拦截批次的严格集合及数量守恒，持久化审计台账并支持原子 JSON 报告落盘。台账额外写入每批 `batch_rank_ledger`（每条名次绑定酒款与酒窖，含溢出）与 `cellar_diversity`（多酒窖覆盖汇总），保证多酒窖可发时终排不会只出一个酒窖且全程可追溯。

## 快速开始（纯 Python 3.11 标准库）

无需安装任何第三方依赖，直接使用 Python 3.11+ 运行：

```bash
# 1. 运行全量单元测试与集成测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. 运行标准端到端演示（含 M6 WAL 版本推进 -> M3 缓存失效 -> M4 禁发联动）
PYTHONPATH=src python3 -m wine_cellar_recall.cli demo

# 3. 运行降级与边界脏数据压测（极端分值、零方差维度、空通道、缺失遥测、并发冲突）
PYTHONPATH=src python3 -m wine_cellar_recall.cli degraded

# 4. 自定义侍酒师选酒查询
PYTHONPATH=src python3 -m wine_cellar_recall.cli recall \
  --query "波尔多左岸 2016 黑醋栗 单宁" \
  --destination SH-BJ-NORTH \
  --top-k 5

# 5. 提交一条新的温区禁发规则（乐观锁版本检查）
PYTHONPATH=src python3 -m wine_cellar_recall.cli freeze-route \
  --db /tmp/cellar.db \
  --rule-id R-HEAT-DEMO \
  --route SH-BJ-NORTH \
  --zone BORDEAUX_VAULT_B \
  --max-temp-c 23.0 \
  --expected-version 1 \
  --reason "华北干线高温预警"
```

## HTTP API 服务

```bash
PYTHONPATH=src python3 -m wine_cellar_recall.server --host 127.0.0.1 --port 8000
```

或通过容器编排启动（映射宿主端口 `18307 -> 8000`，原生支持 `linux/arm64` 与 `linux/amd64`）：

```bash
docker compose up --build
curl http://127.0.0.1:18307/healthz
curl http://127.0.0.1:18307/routes
```

## 文档索引

- 架构、模块清单与 8 类工程陷阱映射：[docs/DEPTH.md](docs/DEPTH.md)
- 契约规范、DAG 边界与 HTTP/SQLite 说明：[docs/SPEC.md](docs/SPEC.md)
- 运行策略配置：[configs/cellar_recall_policy.json](configs/cellar_recall_policy.json)
