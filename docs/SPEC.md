# cbn_press_reduce 数据契约与数值规范

## 1. 核心业务对象：六面顶压机合成腔传感记录（`AnvilReading`）

每条六缸传感记录包含以下字段：

| 字段名 | 类型 | 物理含义与有效约束 |
|---|---|---|
| `press_id` | `str` | 六面顶压机设备编号，如 `CBN-P01` |
| `anvil_axis` | `str` | 顶锤轴向，严格限定于 `{"X+", "X-", "Y+", "Y-", "Z+", "Z-"}` |
| `oil_pressure_mpa` | `float` | 液压缸油压（MPa），常规范围 `40.0–120.0` |
| `heating_power_kw` | `float` | 石墨加热管输入功率（kW），常规范围 `1.0–25.0` |
| `cavity_temp_k` | `float` | 合成腔热电偶测量温度（K），必须有限且 `> 0`（异常断偶哨兵值隔离） |
| `pyrophyllite_seal_mm` | `float` | 叶蜡石传压块密封边挤出厚度（mm），`>= 0.0` |
| `hold_minutes` | `float` | 高温高压保压时长（分钟），`>= 0.0` |
| `target_cell_gpa` | `float` | 腔内目标/实测标定静压（GPa），常规范围 `3.5–7.5` |
| `sample_conf` | `float` | 传感器置信权重，约束于 `[0.0, 1.0]` |
| `is_blank_slot` | `bool` | PLC 空槽占位标志；为 `True` 时强制零贡献掩码 |
| `cycle_ts` | `int` | 合成周期时间戳（秒级整数），须满足 `cycle_ts <= cutoff_ts` |
| `seq_id` | `int` | 帧内序列号，用于与 `(press_id, cycle_ts, anvil_axis)` 共同构成唯一规范键 |

规范化样本键格式：
`sample_key = f"{press_id}|{cycle_ts:012d}|{anvil_axis}|{seq_id:06d}"`

## 2. 合成工艺配方与校准规则（`SynthesisRecipe`）

5 维标准化特征固定顺序为：
`("oil_pressure_mpa", "heating_power_kw", "cavity_temp_k", "pyrophyllite_seal_mm", "hold_minutes")`

给定生效配方 `recipe`：
- 对每个通道 $j$，采用 `Decimal` 精确平移缩放：
  `x_j = (Decimal(str(raw_j)) - Decimal(str(baseline_j))) / Decimal(str(scale_j))`
- 当配方缩放因子绝对值 `< 1e-12` 或批次动态统计方差 `< 1e-12` 时，触发零方差保护并输出 `0.0`。
- 若样本 `is_blank_slot=True`，则不进入统计量计算，特征置零且 `effective_weight = 0.0`。
- 若样本任意核心数值通道出现 `NaN`、`Inf`、腔温 `<= 0` 或断偶哨兵码（如 `-999.0`、`99999.0`），则标记为热电偶/传感故障记录并隔离，不进入归约。

## 3. 六缸过压偏置仲裁规则（`chamber_shield`）

- 单样本配方基准仲裁（批大小无关，用于流式微批等价路径）：
  `delta = abs(oil_pressure_mpa - recipe.baseline_oil_mpa)`
  - 若 `oil_pressure_mpa > max_safe_oil_mpa` 或 `delta > 2 * recipe.overpressure_delta_mpa`：`QUARANTINE`，`scale_factor = 0.0`。
  - 否则若 `delta > recipe.overpressure_delta_mpa`：`DOWNWEIGHT`，`scale_factor = recipe.overpressure_delta_mpa / delta`。
  - 否则：`ACCEPT`，`scale_factor = 1.0`。
- 六缸同周期截面仲裁（按 `(press_id, cycle_ts)` 分组，先对非空槽样本按 `anvil_axis` 排序并计算精确油压中位数）：
  检查各轴相对同压机中位油压的偏置差 `|oil_pressure_mpa - median_mpa|`，识别单缸偏载过压并输出 `ShieldedAnvilRecord`。
- **实测偏载证据（`ChamberShieldService.measure_eccentric_loads`）**：持久化到 `shielded_anvils.delta_from_median_mpa` 的值必须来自上述同周期实测油压中位数（`Decimal` 精确中位数），而不是相对配方基线的差值；断偶行只要油压有限且为正仍参与偏载统计。分析对输入顺序与拆片粒度不变：同一逻辑批的乱序分片并集与整批产出逐字节一致的证据指纹。截面不足 6 轴时仍输出 `PARTIAL_AXIS_SUPPORT` 证据（带 `missing_axes`、`active_axes`），供检修查询。
- **缺轴证据闸门（`AnvilIngestService.assess_axis_coverage` + `VerifyPolicy`）**：批级必须观测到全部 6 个正交轴标签（默认 `min_distinct_axes=6`）；`min_axes_per_cross_section>0` 时还要求每个 `(press_id, cycle_ts)` 截面的实测轴数达标。证据不足时批次裁决为 `HELD`，原因码以 `missing_anvil_axes` / `insufficient_cross_section_axes` 开头，不插入新检查点、权重保持不变；该批已生成的实测偏载行仍随 HELD 提交落库，检修侧可经 `GET /api/press/eccentric-loads`（`adopted=false`）查询。

## 4. 确定性定点归约与步进更新规范

- 定点刻度常量：`TICK_SCALE = 10**15`（十进制精确量化 `ROUND_HALF_EVEN`）。
- 单样本残差与梯度：
  - `pred = sum(w_j * x_j) + b`
  - `residual = pred - target_cell_gpa`
  - `eff_w = sample_conf * shield_scale`（空槽或隔离样本为 `0.0`）
  - 累加器保存整数 `grad_ticks[5]`、`bias_tick`、`loss_tick`、`weight_tick` 及 `active_count`。
- 幺半群合并：`merge_shards(shards)` 逐项整数字段相加，保证任意切批粒度、任意排列顺序与任意空槽填充数量下的归约结果误差 `<= 1e-12`。
- 权重步进更新（`press_accum`）：
  - 归一化均值梯度 `g_mean = grad_sum / weight_sum`
  - 加 L2 正则项：`g_reg = g_mean + l2_reg * w`
  - L2 范数裁剪：若 `||g_reg||_2 > clip_norm`，按 `clip_norm / ||g_reg||_2` 同比缩放
  - 自适应学习率：`lr_t = base_lr / (1.0 + lr_decay * step_index)`
  - 产生全新不可变 `PressModelState`，原状态保持只读。

## 5. SQLite WAL 持久化表结构（`cycle_ledger`）

SQLite 数据库启用 `PRAGMA journal_mode=WAL` 与 `PRAGMA foreign_keys=ON`，包含四张核心表：
1. `synthesis_recipes`：工艺配方版本表（复合唯一键 `(recipe_id, version)`，全局至多一条 `active=1`）。
2. `anvil_checkpoints`：模型权重检查点表（记录 `recipe_id`、`recipe_version`、`step_index`、`weights_json`、`bias`、`weight_norm`、`checksum`、`rolled_back`）。
3. `press_batch_commits`：微批提交审计表（唯一键 `batch_key` 保证提交幂等，状态为 `COMMITTED` / `HELD` / `RETRACTED` / `ROLLED_BACK`）。
4. `shielded_anvils`：被降权或隔离的顶锤异常/偏载证据记录表（关联 `batch_key`、`press_id`、`anvil_axis`、`oil_pressure_mpa`、`delta_from_median_mpa`（实测同截面中位数偏差）、`action`、`scale_factor`，以及二期证据列 `cycle_ts`、`median_oil_mpa`、`active_axes`、`missing_axes_json`、`measured_support`；旧库启动时经 `PRAGMA table_info` 检测并幂等 `ALTER TABLE` 补列）。

### 5.1 偏载证据对账与并发回滚采纳规则

`CycleLedgerService.reconcile_eccentric_loads()` 以单条 `shielded_anvils s LEFT JOIN press_batch_commits c ON c.batch_key=s.batch_key LEFT JOIN anvil_checkpoints k ON k.ckpt_id=c.ckpt_id` 在账本 `RLock` 内生成对账快照。一条偏载证据被“当前标定仍采纳”当且仅当：

- 所属批次提交状态为 `COMMITTED`（`HELD` 无检查点、`RETRACTED`/`ROLLED_BACK` 一律不采纳）；
- 其关联检查点存在且 `rolled_back = 0`（回滚到 `ckpt_id=C` 后，`C` 之后的检查点全部标记作废，`C` 自身及其批次证据继续采纳）。

作废批次的审计行不删除，仅在对账中计入 `voided_records` / `voided_batch_keys`；并发回滚/撤回与对账经同一把可重入锁串行化，对账返回的每条 adopted 行都必须满足上述谓词且 `consistent=true`。检修查询 `list_eccentric_evidence(adopted_only=False)` 可看到全部有实测支撑的证据并附带 `adopted`/`commit_status` 判定。

## 6. HTTP API 与 CLI 契约

- CLI 入口：`python3 -m cbn_press_reduce.cli {demo,bench,fault-replay,reconcile,serve}`
  - `demo`：输出 JSON 摘要，包含接入统计、五路等价最大偏差、提交状态、账本快照，以及六轴实测偏载演示批结果。
  - `bench --items N --batches B [--scenario {baseline,large-offset,broken-tc,combined,all}]`：输出吞吐量（samples/sec）与 `tracemalloc` 峰值内存（KiB）；极端工况流式压测同时运行缺轴覆盖评估与实测偏载分析，资源包络沿用既有基线（峰值 `< 16384 KiB`、耗时 `< 10000 ms`）。
  - `fault-replay`：依次回放并发切版冲突拦截、迟到分片撤回、检查点回滚隔离、异常传感屏蔽、缺轴暂缓更新、实测偏载数值核对、回滚对账隔离、并发回滚对账一致性、乱序拆片等价与极端工况压测基线。
  - `reconcile [--db PATH]`：输出当前标定采纳的偏载证据对账报告。
  - `serve --host H --port P`：启动标准库 `ThreadingHTTPServer`。
- HTTP 响应统一返回 `application/json; charset=utf-8`，错误状态码明确区分 `400`（参数/校验失败）、`404`（未找到路由或记录）、`409`（版本乐观锁冲突或拦截，含缺轴/偏载/校验 HELD）。
- 扩展路由：
  - `GET /api/press/eccentric-loads?adopted=<0|1>&batch_key=&press_id=&anvil_axis=`：检修用偏载证据查询，默认返回全部有实测支撑的行并带 `adopted` 判定。
  - `GET /api/press/reconciliation`（别名 `/api/press/eccentric-reconciliation`）：当前标定采纳口径的对账报告。
  - `POST /api/press/cycles` 除 `readings` 外接受 `slices`（非空读数列表的数组），服务端按顺序拼装同一逻辑批后走统一管线，乱序拆片与整批等价。
  - `POST /api/press/rollback` 响应额外携带 `eccentric_reconciliation` 计数摘要。
