# YOLOv8 安全帽佩戴检测

使用 SHWD 数据集训练 YOLOv8n，检测图像中的戴帽与未戴帽头部。项目包含标注转换、模型训练、错例复核和 OpenCV 视频推理。

一次 50 轮训练的 SHWD 验证集结果为 **mAP50 0.9402、mAP50–95 0.6092**。

## 安装

在项目目录打开终端。推荐 Python 3.10，按设备选择匹配的 [PyTorch 和 torchvision](https://pytorch.org/get-started/previous-versions/#v280)。以下为 CUDA 12.8 环境的示例，已装好配套版本时可直接安装项目依赖。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python check_env.py --device 0
```

`--device 0` 表示第一张显卡。使用 CPU 时改为 `--device cpu`。

## 准备数据

下载并解压 [SHWD](https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset)。把下面的路径换成包含 `Annotations/`、`JPEGImages/` 和 `ImageSets/Main/` 的目录。

```bash
python prepare_data.py --voc "/path/to/VOC2028"
```

转换结果保存在 `dataset/`，沿用原有训练、验证和测试划分。`0` 表示戴帽（`helmet`），`1` 表示未戴帽（`no_helmet`）。可在 `dataset/previews/` 抽查标注框。

## 训练

```bash
python train.py --device 0 --epochs 50 --imgsz 640 --batch 8
```

首次运行会下载 `yolov8n.pt`。默认输出在 `runs/shwd_yolov8n/`，包括 `weights/best.pt`、`results.csv` 和训练曲线。下面两节使用默认权重路径，重跑时以训练结束后打印的路径为准。

## 评估与错例

```bash
python review_errors.py --weights runs/shwd_yolov8n/weights/best.pt --split val --conf 0.25
```

`outputs/review_val/errors.csv` 记录每张验证图的检测结果。筛选 `fn_no_helmet > 0` 可以找到未戴帽漏检，已保存的错例图位于 `outputs/review_val/images/`。橙框为漏检，红框为误报。

如需在独立测试集上评估整体指标，运行下面的命令。 [Ultralytics 验证说明](https://docs.ultralytics.com/modes/val)

```bash
yolo detect val model=runs/shwd_yolov8n/weights/best.pt data=dataset/shwd.yaml split=test device=0
```

## 视频检测

把 `demo.mp4` 换成待检测视频的路径。

```bash
python detect_video.py --weights runs/shwd_yolov8n/weights/best.pt --source "demo.mp4" --output "outputs/demo_detected.mp4"
```

输出视频逐帧标出头部位置、佩戴状态和置信度。
