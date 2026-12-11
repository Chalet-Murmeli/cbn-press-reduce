> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# cbn_press_reduce

立方氮化硼（cBN）六面顶压机合成腔温压微批分片聚合与重排等价引擎。面向六缸合成腔（`X+`/`X-`/`Y+`/`Y-`/`Z+`/`Z-`）的油压、加热功率、腔温、叶蜡石密封边厚与保压时间传感分片，提供确定性数值归约、空槽掩码隔离、大偏置平移不变归一化、过压偏置轴防护及基于 SQLite WAL 的合成工艺版本账本。

## 本地纯 Python 快速验证与 CLI 探测

项目仅依赖 Python 3.11 标准库，无需安装任何第三方依赖，可在本机直接运行全量单元测试与命令行探测：

```bash
# 1. 运行全量单元测试（纯标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. 若本机已安装 pytest，也可直接执行
PYTHONPATH=src pytest -q

# 3. CLI 端到端演示：六缸分片接入、校准、归约、校验与提交
PYTHONPATH=src python3 -m cbn_press_reduce.cli demo

# 4. CLI 吞吐与受控内存压测（tracemalloc 峰值统计）
PYTHONPATH=src python3 -m cbn_press_reduce.cli bench --items 600 --batches 30

# 4b. 大偏移（1e9 K 温偏置）/断偶工况压测，资源包络沿用既有基线
PYTHONPATH=src python3 -m cbn_press_reduce.cli bench --items 600 --batches 30 --scenario all

# 5. CLI 故障回放：版本切换冲突、迟到分片撤回、异常传感器、缺轴闸门、偏载对账与乱序拆片等价
PYTHONPATH=src python3 -m cbn_press_reduce.cli fault-replay

# 5b. 当前标定采纳口径的偏载证据对账（文件库示例）
PYTHONPATH=src python3 -m cbn_press_reduce.cli reconcile --db /tmp/cbn_press_ledger.db

# 6. 启动本地标准库 HTTP 服务（默认端口 18482）
PYTHONPATH=src python3 -m cbn_press_reduce.cli serve --host 127.0.0.1 --port 18482
```

## 核心子系统结构

源码位于 `src/cbn_press_reduce/`，按单向依赖图拆分为 8 个独立领域子包，跨子包调用仅经公开契约与服务入口：

- `anvil_ingest`：六缸顶锤传感分片接入、规范化样本键构建、微批切帧、空槽占位掩码标记及未来合成窗口截断过滤；提供批级/截面级六轴覆盖评估，缺轴批次可被闸门拦截而权重不前进。
- `cell_calibrate`：读取活动合成工艺版本，对腔温与油压执行锚点平移不变缩放、断偶哨兵值隔离以及零方差通道保护。
- `chamber_shield`：检测六面顶压机非对称缸压偏置与超压尖峰，执行确定性轴向降权或隔离裁决；`measure_eccentric_loads` 基于同周期实测油压精确中位数产出与实测一致的偏载证据，顺序/拆片无关且容忍断偶。
- `hex_merge`：基于定点数整数累加与规范键排序的六缸分片归约器，保证单条/微批/全批/乱序/空槽掩码五种路径的数值等价。
- `press_accum`：执行带 L2 正则、梯度范数裁剪与自适应学习率衰减的权重步进更新，确保状态不可变转移。
- `cycle_ledger`：基于 SQLite WAL 的工艺版本与检查点持久化账本，提供乐观锁切版、批提交幂等、迟到分片撤回与回滚隔离；偏载证据经提交/检查点连接做采纳口径对账，并发回滚下只认当前标定仍采纳的证据。
- `press_verify`：串联全流程执行提交前数值一致校验与提交后摘要审计，拦截异常偏差、缺轴与证据不足批次；提供乱序拆片拼装、检修偏载查询与对账入口。
- `anvil_fuzz`：提供五路数值等价性验证器、乱序拆片-整批偏载/标定等价验证器、并发切版脏态与回滚故障回放器以及含大偏移/断偶工况的流式内存压测工具。

## HTTP 诊断与控制接口

服务监听端口 `18482`（可通过 `CBN_PRESS_PORT` 覆盖），数据文件默认位于 `CBN_PRESS_DB` 指向的 SQLite 路径：

| 方法与路径 | 说明 |
|---|---|
| `GET /healthz` | 服务存活与 SQLite WAL 账本健康检查 |
| `GET /routes` | 列出当前服务支持的全部 HTTP 路由契约 |
| `POST /api/press/cycles` | 提交六面顶压机微批传感记录（`readings`，或乱序拆片 `slices`），返回校准、归约、校验与提交结果；缺轴证据不足返回 409/`HELD` 且不更新权重 |
| `GET /api/press/recipes` | 查询当前生效及历史合成工艺配方版本列表 |
| `POST /api/press/rollback` | 按检查点编号或批次键执行回滚与迟到分片撤回，响应含偏载对账摘要 |
| `GET /api/press/verify` | 获取累计最大偏差、拦截批次、有效检查点与账本摘要 |
| `GET /api/press/eccentric-loads` | 检修查询有实测支撑的偏载证据（`adopted` 判定；可按 `batch_key`/`press_id`/`anvil_axis` 过滤） |
| `GET /api/press/reconciliation` | 回滚/并发回滚后对账：只认当前标定检查点仍采纳的偏载证据，作废批次证据单列 |

## 工程文档

- 架构设计与演进预留：[docs/DESIGN.md](docs/DESIGN.md)
- 数据契约与数值规范：[docs/SPEC.md](docs/SPEC.md)

## 可选容器化运行

如需在独立容器中验证服务，可使用项目根目录的单服务 Compose 配置（仅包含 `app` 服务，监听 `18482`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18482/healthz
docker compose down
```
