# YOLOv8 + Qwen3-VL 安全帽视频复核

第一次实际操作请先看 [README](README.md)。里面用 `demo1.mp4` 解释了截取前几帧、跑整段视频、选择输出目录和一次运行三组对照的区别。

YOLO 先给出头部候选。低置信度或同一轨迹突然换类时，把带白框的原帧和候选区域裁剪交给 Qwen3-VL。模型先判断框内是否有人头，再判断佩戴状态，输出「戴帽」「未戴帽」「非头部」或「看不清」。程序按时间和轨迹把疑似未戴帽或需要人工看的采样点汇成事件。

## 1. 权重、数据和运行环境

| 用途 | 当前项目文件 |
|---|---|
| YOLO 权重 | `runs/shwd_yolov8n/weights/best.pt` |
| 视频演示 | 自备本地视频，命令中用 `demo.mp4` 举例 |
| 图像对照评测 | 已转换的 `dataset/images/val` 与 `dataset/labels/val`，也支持 `test` |
| 视觉模型 | Ollama 的 `qwen3-vl:4b-instruct-q4_K_M` |

已有数据和权重可以直接复用。换电脑时按项目 README 下载 SHWD 并转换，VLM 复核可以使用已有的两类 YOLO 权重。

进入项目目录并激活已安装依赖的 Python 环境后运行。

```powershell
python check_env.py --device 0
ollama list
```

如果 Ollama 服务没启动，打开 Ollama 应用或另开终端运行 `ollama serve`。若列表里缺少视觉模型，再下载。

```powershell
ollama pull qwen3-vl:4b-instruct-q4_K_M
```

4B 量化版约 3.3 GB。普通 `qwen3:14b` 文本模型不接受图像输入。这套复核会检查 Ollama 声明的视觉能力。项目沿用原来的 Python 依赖，Ollama 使用本机 HTTP 接口。下载和视觉接口见 [4B 模型](https://ollama.com/library/qwen3-vl:4b-instruct-q4_K_M) 与 [Ollama 图像输入说明](https://docs.ollama.com/capabilities/vision)。

如果用 CPU 版 PyTorch，命令显式加 `--device cpu`，或者切换回能访问 CUDA 的环境。复核模型推理设备由 Ollama 管理。

## 2. 跑视频演示

先演示检测、跟踪及人工复核页面，跑几秒即可。

```powershell
python vlm_review.py video --source demo.mp4 --no-vlm --max-frames 180 --out outputs/my-video-check
Start-Process .\outputs\my-video-check\report.html
```

打开视觉模型，前 240 帧先允许最多 8 次复核。去掉 `--max-frames` 可处理整段视频，`--max-calls 0` 可关闭调用次数上限。

```powershell
python vlm_review.py video --source demo.mp4 --max-frames 240 --max-calls 8 --out outputs/my-video-vlm
Start-Process .\outputs\my-video-vlm\report.html
```

默认每 6 帧抽一帧。置信度至少 0.25 的结果通常由 YOLO 直接给出。0.15 到 0.25 之间的框或短时间内换类的轨迹进入复核。同一轨迹在短冷却间隔内可以沿用最近一次同类候选的复核结果。预算用完、模型超时或判断为不确定时，该采样点进入待人工复核。轨迹连续至少 2 个异常或待核采样点才形成事件，孤立的采样点仍可在日志查看。

如果框里清楚是工具、把手或其他物体，VLM 可以判为「非头部」。这类候选从事件中排除，原框、类别和排除理由保存在 `observations.jsonl`，报告顶部会显示排除数量。仍在事件列表里的误检，可以手动选择「非头部（误检）」后导出。报告生成后就是静态文件，需要换一个输出目录重跑才能看到新版结果。

报告上的「视频事件」显示需要关注的片段，「VLM 复核记录」按调用时间展示确实发送给模型的候选。戴帽、非头部、看不清和请求失败都可查看对应图片和理由。没有事件但有模型调用时，页面会默认打开复核记录。同一轨迹沿用上一次结果时，可以在逐帧日志看到这些采样点。

演示建议准备两种视频。项目曾用一段施工视频检查把手被误识别为安全帽候选的情况。另找一段十几秒的短视频，画面里有清楚可见的未戴帽头部，且在画面中持续至少一秒，方便检查系统能否生成事件和跳转时间戳。可以加入部分遮挡，顺便检查系统何时会留下待人工复核记录。

| 文件 | 内容 |
|---|---|
| `report.html` | 切换事件与逐次复核，查看证据、跳转原视频、人工判定及导出 |
| `events.json` / `events.csv` | 轨迹 ID、起止时间、采样点和事件状态 |
| `review_decisions.json` | 每次实际调用的时间、初判、复核结论与证据图路径 |
| `evidence/` | 原帧白框标记与未加标记的候选区域局部图 |
| `observations.jsonl` | 每个候选框的原分类、置信度、最终状态、复核原因和耗时 |
| `summary.json` | 视频采样数、调用数、错误数、调用比例和 VLM 耗时 |

报告直接引用输入视频的位置。发给别人看时，证据图和报告要放在一起。原视频路径移动或浏览器不支持其视频编码时，可以用报告里的时间戳在本地播放器回看。人工判定留在浏览器或导出的 `manual-reviews.json`，模型输出日志可以用来做前后对照。

## 3. 在标注图上公平对照

先评 YOLO 两组。

```powershell
python vlm_review.py eval --split val --no-vlm --out outputs/my-val-baselines
```

用几张已知有错例的验证图试通模型。

```powershell
python vlm_review.py eval --split val --image 000031.jpg --image 000165.jpg --out outputs/my-vlm-sample
```

正式对照可以先固定验证抽样和种子，确认阈值后在测试集按固定规则评估。

```powershell
python vlm_review.py eval --split val --limit 50 --seed 42 --out outputs/my-vlm-val
python vlm_review.py eval --split test --limit 100 --seed 42 --out outputs/my-vlm-test
```

每张图只做一次低阈值 YOLO 推理，三组共享候选和 NMS。定位匹配用类别相同、IoU 至少 0.5 的一对一匹配，测试集抽样数量可以逐步扩大，去掉 `--limit` 就跑整个划分。

- **strict** 保留置信度至少 0.25 的候选。
- **relaxed** 保留置信度至少 0.15 的候选。
- **hybrid** 高分框原样保留，低分框由 VLM 复核后接受、改类、判为非头部或弃权。静态图片没有跨帧信息，因此不使用视频中的类别跳变条件。

汇总见 `metrics.json`，逐图对照见 `per_image.csv`，复核过的框见 `reviewed_boxes.jsonl`。关注未戴帽的 Precision、Recall、漏检和误报，也看 VLM 调用比例和弃权。`no_proposal_no_helmet` 统计没有任何候选框达到匹配 IoU 的未戴帽标注。只有分类改变时，漏掉的框依然无法被恢复。若模型请求出错，报告会记录错误数，重跑前先检查错误原因。图片评测的指标对应 SHWD，视频页面用于时序和人工复核演示。挑出的两张图只用于验收和解释错例。

以下基线来自 607 张验证图。可用本节的两组 YOLO 基线命令生成自己的 `metrics.json`。阈值从 0.25 降至 0.15 后，未戴帽漏检从 779 降到 643，误报从 1,020 增到 1,580。在低阈值下，仍有 632 个未戴帽标注没有满足 IoU 条件的候选框。这一轮 VLM 复核主要有机会区分低分候选里的真目标与误报，难以再靠改类大幅降低漏检。

4B 视觉模型已用真实图像试跑。三张指定验证图共调用模型 2 次，其中一次把 YOLO 低分候选从未戴帽改为戴帽，未戴帽漏检比低阈值方案多 1 个。短视频试跑采样 30 帧，完成 5 次模型调用，报告保留了一段待人工复核的证据。这两份输出适合核对流程和分析原因，正式效果请看固定抽样或完整测试集的三组结果。

## 4. 换 8B 或排查失败

```powershell
ollama pull qwen3-vl:8b-instruct-q4_K_M
python vlm_review.py eval --split val --image 000031.jpg --model qwen3-vl:8b-instruct-q4_K_M --out outputs/my-vlm-8b-check
ollama ps
```

8B 量化版约 6.2 GB。先用 4B 和 8B 跑同一批图，看预测、耗时和 `ollama ps` 的 GPU/CPU 分配，再选演示配置。输出目录每次要换名。如果已有多个模型占显存，可关闭暂时不用的模型，例如 `ollama stop qwen3:14b`。如果视频没产出事件，可以先看 `observations.jsonl`，用 `--min-samples 1` 调试单帧证据，再把正式设置改回适当值。

## 面试可能追问

1. **VLM 解决了什么问题？** 它可以结合框内细节和附近环境复核可疑头部。报告里要看它是否真的让误报或漏检下降，收益以三组对照为准。
2. **为什么同时输入原图和裁剪？** 整帧给位置和场景，裁剪保留头部细节。白框只画在上下文图，另一张保留原始局部像素，避免把 YOLO 类别提示给 VLM。
3. **同一个人怎么关联？** 采样点按框 IoU 贪心做一对一配对，类别跳变不直接换 ID。遮挡较长、镜头切换或多人交错还是可能断轨，连续事件由采样点近似。
4. **为什么不把每一帧都交给 VLM？** 实测时同时看检测错误和每次复核的耗时。仅可疑候选进入模型，轨迹冷却减少重复调用，预算上限控制最坏处理时间。
5. **怎么判断 VLM 值得加？** 与同候选池的高阈值和低阈值 YOLO 比，报告漏检、误报、弃权和成本。这样能分清是降低阈值带来了变化，还是复核提供了额外信息。
6. **框到别的物体或图像看不清怎么办？** 看清是物体时记录为「非头部」，候选的框和理由留在日志。证据不足或请求出错时标记为待人工复核。人工判定可另行导出。
