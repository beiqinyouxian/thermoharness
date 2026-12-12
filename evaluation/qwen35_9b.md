# Qwen3.5-9B 上的红外与可见光测试

**结论**　Qwen3.5-9B 上，V9 在配对问答与定位子集均优于 V8。保持 V9 不变，把 Qwen3-VL-8B-Instruct 换成 Qwen3.5-9B 后，三项任务没有一致提升。

## 同一模型，不同方法

| 测试范围 | 题数 | Static 双图 | Vanilla VISTA | V8 | V9 | V9 相对 V8 的百分点差及 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|
| DV-500 | 500 | 85.40% | 87.20% | 93.00% | 92.80% | -0.20 [-1.00, +0.40] |
| RGB-Th 全部 | 1856 | 62.98% | 66.76% | 75.97% | 78.99% | +3.02 [+1.19, +4.85] |
| 其中 RGB 与红外配对 | 812 | 58.13% | 62.44% | 66.38% | 71.67% | +5.30 [+1.72, +9.23] |
| 其中仅可见光 | 1044 | 66.76% | 70.11% | 83.43% | 84.67% | +1.25 [+0.19, +2.49] |
| Ground 固定子集 | 384 | 0.78% | 1.04% | 65.10% | 71.35% | +6.25 [+3.12, +9.38] |
| 三项等权平均 | — | 49.72% | 51.67% | 78.02% | 81.05% | +3.02 [+1.79, +4.26] |

9B 四种方法各自实跑 2,740 题，共 10,960 条主实验记录。DV-500 与 RGB-Th 使用全量题目。Ground 从此前固定的 384 张测试图中每张取一道题，与 8B 逐题匹配，不能与此前 10,124 道题的全量正确率直接相减。配对与纯可见光两行合计为 RGB-Th 全部。

## 同一方法，不同模型

| 测试范围 | V9 · 8B | V9 · 9B | 9B 相对 8B 的百分点差及 95% 区间 |
|---|---:|---:|---:|
| DV-500 | 92.80% | 92.80% | +0.00 [-2.60, +2.60] |
| RGB-Th 全部 | 77.53% | 78.99% | +1.45 [-0.65, +3.61] |
| 其中 RGB 与红外配对 | 71.55% | 71.67% | +0.12 [-3.57, +3.69] |
| 其中仅可见光 | 82.18% | 84.67% | +2.49 [-0.10, +5.17] |
| Ground 固定子集 | 73.96% | 71.35% | -2.60 [-5.99, +0.52] |
| 本轮三项等权平均 | 81.43% | 81.05% | -0.38 [-1.95, +1.17] |

8B 沿用此前的逐题记录。8B 的 V9 对未改动的推理路径复用经核验的 V8 预测。两表的差值都先按未舍入的正确率计算。

- V9 换用 9B 后，RGB-Th 多答对 27 题，其中 26 题来自纯可见光。配对题有 113 道由错变对、112 道由对变错。
- Ground 中，V9 换用 9B 后在 FLIR 上多命中 4 题，在 M3FD 上少命中 2 题，在 MFAD 上少命中 12 题。平均 IoU 从 0.6441 降至 0.6017，差值为 −0.0424，95% 区间为 [−0.0612, −0.0225]。

### 配对题优势是否可重复

| 9B 运行 | V8 | V9 | V9 领先百分点及 95% 区间 |
|---|---:|---:|---:|
| 主实验 | 539/812 | 582/812 | +5.30 [+1.72, +9.23] |
| 打乱顺序复测 | 542/812 | 592/812 | +6.16 [+2.34, +9.76] |

仅对 9B 的 V8、V9 复测了 812 道配对题。第二轮按固定种子 2026121209 与样本标识的 SHA-256 排序，并把每个推理端点的请求并发从 12 降至 3。V8 有 771/812 题预测相同，V9 有 772/812 题相同。复测没有增加独立场景数，也没有用第二轮结果替换主实验。

按同一场景、条目和技能下的问题全部答对才计分的 SAcc 口径，主实验中 V9 为 48/203，V8 为 39/203，差值为 +4.43 个百分点，95% 区间为 [−2.96, +12.81]。这一指标仍有较大不确定性。

在 V9 开发时留出的 20 个场景里，9B 的 V9 答对 395/560，V8 答对 368/560，领先 4.82 个百分点，95% 区间为 +0.36 至 +9.45。这些场景已在历史报告中出现。29 个场景整体有 19 个进步、7 个退步、3 个持平。第三个数据来源上 V9 比 V8 少答对 3 题，优势无法覆盖每个场景。

### 配对题分项正确数

| 能力 | 题数 | V9 · 8B | V8 · 9B | V9 · 9B |
|---|---:|---:|---:|---:|
| 最冷区域 | 116 | 86 | 83 | 87 |
| 最热区域 | 116 | 82 | 77 | 86 |
| 单物体温度分布 | 116 | 77 | 82 | 85 |
| 跨模态对齐 | 116 | 93 | 72 | 76 |
| 相对温度 | 117 | 76 | 75 | 82 |
| 风险与异常 | 115 | 78 | 81 | 77 |
| 温度与色阶 | 116 | 89 | 69 | 89 |

## 评测口径与限制

- 使用提交 `5022a08` 的原有四套方法，权重无更新，未针对新模型改写提示词。9B 采用 BF16、温度 0 和非思考模式。少数旧基线回复很长，续跑时将请求超时延长到 600 秒，保留已完成的记录。评分和模型的输出预算没有改变。
- 问答按正确题数计分，定位按 RGB 整图 IoU ≥ 0.5 计分。未回答及无效框计错。5,000 次配对重采样按 DV 图像、RGB-Th 场景、Ground 各来源内图像进行。区间描述固定预测的抽样不确定性。分项结果用于诊断，没有校正多重比较。
- 两个旧基线保留低分辨率拼图与示例框提示。服务忽略旧式 `guided_json` 字段，V8 与 V9 使用 JSON Schema 约束。9B 的 Static 与 Vanilla 分别有 140、44 道定位题原样返回提示示例框。RGB-Th 上两者分别有 173、58 题未能给出有效答案。与旧基线的分差包含输入和输出协议的影响，无法单独归因于红外融合。
- 纯 RGB 问答和 DV-500 在 V8、V9 中走相同逻辑，独立推理仍会因批次和数值波动而产生不同结果。9B 与 8B 的模型切换还包含各自的图像处理器与聊天模板差异。

[逐项数值、区间与模型指纹](qwen35_9b.json) · [定位样本清单](qwen35_ground384.json)

## 复测主实验

数据根目录为 `/mnt/data/dataset`。下面展示单卡跑法。原实验使用四张独立的 RTX 4090 轮流处理分片，按方法分开存档。相同温度下，改变并发和顺序仍可导致结果略有变化。

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve /mnt/data/VLM/Qwen3.5-9B \
  --served-model-name Qwen3.5-9B --host 127.0.0.1 --port 8840 \
  --max-model-len 8192 --gpu-memory-utilization 0.95 --enforce-eager \
  --max-num-seqs 12 --max-num-batched-tokens 4096 \
  --limit-mm-per-prompt '{"image":3,"video":0}' \
  --default-chat-template-kwargs '{"enable_thinking":false}'
```

服务就绪后在仓库根目录另开终端。

```bash
set -e
compare=thermoharness/scripts/compare_versions.py
qa=runs/q35-qa
ground=runs/q35-ground
python "$compare" --out "$qa" --split test prepare --ground-full
mkdir -p "$ground/test"
cp evaluation/qwen35_ground384.json "$ground/test/cohort.json"
for mode in static_dual vanilla_vista thermoharness_v8 thermoharness_v9; do
  python "$compare" --out "$qa" --split test run --label "$mode" --condition "$mode" \
    --datasets dv500 rgbth --model Qwen3.5-9B --endpoints http://127.0.0.1:8840/v1 --concurrency 12 --request-timeout 600
  python "$compare" --out "$ground" --split test run --label "$mode" --condition "$mode" \
    --datasets rgbt_ground --model Qwen3.5-9B --endpoints http://127.0.0.1:8840/v1 --concurrency 12 --request-timeout 600
done
arms=(--candidate thermoharness_v9 --baselines static_dual vanilla_vista thermoharness_v8)
python "$compare" --out "$qa" --split test summarize --datasets dv500 rgbth --bootstrap-seed 2026121203 "${arms[@]}"
python "$compare" --out "$ground" --split test summarize --datasets rgbt_ground --bootstrap-seed 2026121202 "${arms[@]}"
```

两个汇总文件分别给出问答和定位指标。复算本报告的三项等权平均时，取 DV-500、RGB-Th 全部、Ground 固定子集的正确率各占三分之一。
