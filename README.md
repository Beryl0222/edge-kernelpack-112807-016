# 多支路卷积制品的边界等价与局部回退

kernel 顺序 OC、IC_per_group、Y、X，未反转。padding 依次为上、下、左、右。edge_mode 支持 zero、reflect、bias-zero，最后一种表示输入仿射后框外值固定为零。输出坐标绑定输入原点和 stride。branches 中的 ROI 按 y 起止、x 起止记录支路有效输出的半开范围。ROI 外该支路输出为零，ROI 内仍可使用范围外的输入像素。switch-roi 使用 roi_profiles 中的新范围替换各指定支路的 ROI，自下次 infer 起适用。许可形状是 height/width 的闭整数区间。

空间支路按 geometry 中的约定做输入仿射、扩边及互相关。cross 与 identity 无输入仿射。bn_lab 行按通道，列为均值、方差、斜率、偏移，eps=1e-5。unfreeze 后的输入仿射使用每次 infer 请求带来的统计。infer 的第三项存在时为采用与 bn_lab 相同布局的统计张量。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。

---

## 多支路卷积制备与执行能力（`convfusion` 包）

在 `materials.py` 的协议读取之上，仓库新增了只依赖 NumPy 的 `convfusion` 包，覆盖“模型转换 → 融合承诺与全域校验 → 设备分级/降级分块 → CPU 推理与审计”的完整链路。

```sh
python3 -m convfusion inspect                 # 打印 capture 解析出的支路/设备/统计/ROI
python3 -m convfusion compile --device lite   # 转换侧分级报告（lite 必然给出 device 类拒绝+降级方案）
python3 -m convfusion compile --device full --stats bn_current --json /tmp/full.json
python3 -m convfusion replay                  # 按 capture.json 的事件顺序回放并逐项校验
python3 -m convfusion validate                # 完整验收：多次新图读取、36 形状全域承诺、分块工作区
python3 scripts/run_validation.py             # 同上，报告默认写到 validation_report.json
python3 -m unittest discover -s tests -v      # 原有协议测试 + tests/test_convfusion.py（28 项）
```

### 语义契约（与上述资料约定一致）

- 张量 NCHW；核顺序 `(OC, IC_per_group, Y, X)`，按**互相关**直接对位、不翻转（`numeric.cross_correlate` 与逐点暴力 `cross_correlate_direct` 互为 oracle，测试锁定）。
- 输出坐标绑定输入原点与 stride：`iy = oy*sy - pad_top + ky*dilation_y`。
- 边界：`zero` 零填充；`reflect` 按 NumPy 反射约定；`bias-zero` 表示**先在有效帧上做输入仿射、框外固定为零**，仿射偏移不会漏进填充槽（有专门测试）。
- BN 统计列 `(均值, 方差, 斜率, 偏移)`，`eps=1e-5`，仿射为 `scale=γ/√(var+eps)`、`shift=β-γμ/√(var+eps)`。冻结时可把仿射折进权重/偏置；**未冻结且未绑定当次统计时，编译直接报 `stats.not_frozen`，不会冒充常量仿射**。
- ROI 是输出坐标上的半开区间 `[y0,y1)×[x0,x1)`；ROI 外该支路严格为 0，ROI 内仍可读取范围外的输入像素。`switch-roi` 的新剖面在下一次 `infer` 生效，审计记录 ROI 指纹。

### 位置级融合承诺与唯一输出

`fuse.build_fusion` 把 spatial（depthwise g=4, 3×3, 带 bn_lab 仿射与 bias-zero）、cross（g=1, 1×1）、identity（通道恒等）折叠成一个 `groups=1` 的标准稠密卷积 `K[4,4,3,3]+B[4]`：仿射尺度乘进对应权重，仿射偏移按“全部 tap 均在框内”时的核和折成常量偏置，cross 与 identity 落在融合核中心 tap。

每个输出位置只有在**所有支路 ROI 覆盖该位置且所有核 tap 都读取真实像素**时才进入承诺掩码 `commitment_mask`。对本样本初始 ROI 与 5×5 图，承诺区恰为中央 3×3（9 个位置）；最小许可形状 2×3 上承诺区为空——小件全部走原网络。运行时按

```python
output = where(commitment_mask, fused_conv, 原三支路精确求和)
```

路由：每个位置只认一份有效值，不会重复计残差、也不会漏算。`certify_commitments` 对许可域 `H∈[2,7], W∈[3,8]` 的全部 36 个形状、两种确定性新图（高斯/带边缘冲激的结构化图）逐位置比对融合值与独立支路参考，并统计边界环；当前结果 72 组图像最大误差 `1.4e-14`（float64）。

### 转换失败分类与降级分块

`prepare.compile_layer(...)` 返回 `CompileReport`，失败按族分类，转换方可直接读取 `family/code`：

- `geometry.*`：stride 不一致、tap 网格无法嵌入同一标准卷积、权重形状/groups/通道不符、ROI 非法等；
- `stats.*`：统计未冻结又未绑定当次请求统计（`stats.not_frozen`）、统计指纹不符等；
- `device.*`：目标设备不接受该 groups（如 lite 仅 `[4]`，而融合稠密卷积与 cross 都是 g=1）、核超 `max_kernel`、权重页或分块 scratch 超预算。

`capture.json` 的回放结论：`compile lite` 得到 `device.group_unsupported`（融合 g=1 与 cross g=1 均不在 lite 支持域），同时给出 `retain_branches_tiled` 降级方案——三条原支路按 `preserved.scratch_bytes=380` 做输出分块，spatial/identity 标记 `board`、cross 标记 `cpu_host`，由本库 CPU 执行器分块精确执行；`compile full`（支持 `[1,4]`）接受融合制品。分块规划器按显式公式核算每 tile 的 float32 halo+输出工作区，分块结果与整图卷积逐元素一致，审计记录每个 tile 的切片、`scratch_bytes` 与真实 CPU halo 字节数。

### 制品有效性与审计

`runtime.RuntimeSession` 模拟“整次推理请求加载制品”：加载的融合制品带形状域与统计指纹；每次 `infer` 先校验输入 `NCHW` 通道、`(H,W)` 是否在许可闭区间、请求统计指纹是否与烘焙常量一致，违例抛 `ArtifactInvalidError`（含 `runtime.shape_outside_domain` / `stats.mismatch` 等 Issue），**不会带着旧形状/旧统计继续算**。回放中实测：lab 烘焙制品收到 `bn_current` 被拒；`8×9`、`1×3` 裁切被形状域拒绝；用当前统计重新绑定的 full 制品与动态分块支路均与独立暴力参考一致（误差 ≤ `7e-15`）。

每次调用产出 `audit.CallAudit`（可序列化为 JSON），记录：调用序号/图像名/形状、ROI 剖面与指纹、统计名与指纹、制品 id、路由掩码与 fast/fallback 位置数、实际经过的 `WeightUse`（步骤名、权重名、形状、groups、tile id/切片）、全部 `TileRecord` 工作区、以及与独立参考的最大误差。`replay --json` 与 `validate --json` 输出完整证据；仓库内 `validation_report.json` 是最近一次验收结果（32 项检查全部 PASS）。

### 代码布局

| 模块 | 职责 |
| --- | --- |
| `convfusion/spec.py` | `LayerSpec/BranchSpec/ConvGeometry/Roi/StatsBlock/ShapeDomain/DeviceProfile` |
| `convfusion/numeric.py` | 互相关向量化引擎 + 暴力 oracle、填充、BN 仿射、坐标/形状 |
| `convfusion/reference.py` | 原多支路精确执行（仿射/边界/ROI/残差）与轨迹 |
| `convfusion/fuse.py` | tap 网格嵌入、权重折叠、位置承诺掩码、全域认证 |
| `convfusion/device.py` / `planner.py` | 设备支持/容量检查、分块方案与分块执行 |
| `convfusion/prepare.py` | 转换器入口 `compile_layer`、分类报告与降级方案 |
| `convfusion/runtime.py` | 会话/制品加载、请求有效性守卫、位置路由与审计 |
| `convfusion/capture.py` / `scenario.py` / `cli.py` | 采集协议加载、事件回放与验收驱动、命令行 |
| `tests/test_convfusion.py` | 28 项单元/场景测试 |
