# YOLOv8+Qwen3-VL安全帽检测与视频复核

YOLOv8n在视频里找出疑似头部。遇到低置信度的框，或同一目标前后判定不一致时，Qwen3-VL看原帧和候选区域，判断是戴帽、未戴帽、其他物体，还是看不清。程序把需要关注的采样点合成视频事件，生成可以人工核对的网页。

## 使用流程

|你现在要做的事|输入|命令入口|跑完能看到什么|
|---|---|---|---|
|看新视频里有哪些情况需要复核|`demo1.mp4`或你自己的视频|`python vlm_review.py video --source demo1.mp4`|网页、事件时间、候选裁剪和模型判断|
|比较加上VLM后是否有帮助|SHWD里附有人工标注的图片|`python vlm_review.py eval`|三种方案的漏检、误报和逐图结果|

从GitHub下载后，先按[环境与权重准备](#环境与权重准备)安装依赖并准备检测权重。已有`runs/shwd_yolov8n/weights/best.pt`和Qwen3-VL视觉模型，可以直接跑视频。做图片评测还需转换SHWD数据。示例用的本地视频、数据集、训练权重和输出目录均需自行准备或生成。

## 第一步  打开环境

在Windows下用PowerShell进入项目目录，激活已安装依赖的Python环境，再检查环境和模型。

```powershell
Set-Location "你的项目目录"
python check_env.py --device 0
ollama list
```

CUDA检查显示True时，YOLO可以使用显卡。`ollama list`里应有`qwen3-vl:4b-instruct-q4_K_M`。如果Ollama连接失败，打开Ollama应用，或另开一个终端运行`ollama serve`。Ollama启动后，回到原来的项目终端继续。

## 第二步  跑`demo1.mp4`

把你的视频放到项目目录，命名为`demo1.mp4`，或把命令里的视频名换成自己的路径。等第一行结束并打印输出目录，再运行第二行打开报告。

```powershell
python vlm_review.py video --source demo1.mp4 --max-calls 0 --out outputs/demo1-full
Start-Process .\outputs\demo1-full\report.html
```

|命令参数|该怎么理解|
|---|---|
|`--source demo1.mp4`|指定输入视频。视频在别的文件夹时，传带引号的完整路径。|
|`--max-frames 240`|只读原视频前240帧。以每秒25帧的视频为例，240帧约9.6秒。默认每6帧做一次检测，所以这240帧中会实际检测40帧。|
|省略`--max-frames 240`|从命令里删掉这个选项及其数值，脚本会从第一帧读到视频结尾。例如视频共272帧时，默认会检测46个采样帧。|
|`--max-calls 0`|取消VLM调用上限。填`8`时，最多实际请求模型8次。省略这个参数时默认上限是40次。这个参数管模型调用次数，`--max-frames`管视频读多长。|
|`--out outputs/demo1-full`|指定结果文件夹，脚本会生成`report.html`等文件。目录已存在时，换成`outputs/demo1-full-v2`等新目录，打开网页的路径也跟着改。|

以后换成更长的视频，可以先用下面的命令跑前240帧、最多复核8次，检查视频、权重和模型是否都能用。

```powershell
python vlm_review.py video --source demo1.mp4 --max-frames 240 --max-calls 8 --out outputs/demo1-preview
Start-Process .\outputs\demo1-preview\report.html
```

### 这条视频命令内部做了什么

1. **抽帧和检测**。OpenCV按顺序读视频，YOLO默认每隔6帧找一次戴帽和未戴帽的头部候选。
2. **把前后帧的目标连起来**。相邻采样帧里位置相近、框重叠的目标会尽量沿用同一轨迹编号。
3. **决定哪些候选要再看一眼**。YOLO分数在0.15到0.25之间，或同一轨迹的分类突然变化时，才把原图和候选裁剪交给VLM。看清是其他物体就排除，看不清就留下待人工核对。同一轨迹的近期复核结果有时会沿用。
4. **输出事件和证据**。同一轨迹连续留下疑似未戴帽或待核采样点后，程序合并成一段事件。原图、裁剪、时间戳和理由一起写进报告。

### 网页打开后先看哪里

- **视频事件**看需要关注的片段。点一条事件就能查看证据，点「跳到视频位置」可以看原片段。事件数为0时，可以继续看模型实际检查了哪些候选。
- **VLM复核记录**逐条列出实际请求模型的候选。可以切换「戴帽」「非头部」或「待人工复核」，对照YOLO初判和VLM理由。
- **人工判定**通常先回放整段视频再判事件。想检查模型对某一帧的判断时，再单独判该条VLM复核记录。选好类别，点「记录判定」，再点「导出人工判定」可拿到JSON文件。

## 第三步  在有标注的图片上比较三组结果

这一步的图片来自`dataset/images/val/`，人工标注来自`dataset/labels/val/`。评测脚本会对同一批图片产生三种输出，然后逐一对照标注，数出漏检和误报。这三组由**一次`eval`命令**一起生成。

|组名|算法怎么处理YOLO给出的候选框|回答什么问题|
|---|---|---|
|`strict`|只保留置信度达到0.25的框|较高阈值下漏检和误报各有多少？|
|`relaxed`|保留置信度达到0.15的框|降阈值后找回多少，同时多报多少？|
|`hybrid`|高分框直接保留，0.15到0.25之间的低分框交给VLM复核|在低阈值候选的基础上，VLM能去掉多少误报，又会漏掉多少真目标？|

举个例子，YOLO给某个框打了**0.20分**。`strict`会过滤，`relaxed`会保留，`hybrid`会让VLM看一眼。VLM确认戴帽或未戴帽就按复核类别保留，判断为非头部或看不清就不计入这一组的检测框。三组使用同一批YOLO候选，表中分数都是默认配置。

第一次可以只抽10张。输出目录已存在时，换一个目录名即可重跑。

```powershell
python vlm_review.py eval --split val --limit 10 --seed 42 --out outputs/val-three-methods-demo
```

打开`outputs/val-three-methods-demo/metrics.json`，展开`methods`就能看到`strict`、`relaxed`、`hybrid`。先看`fn_no_helmet`（漏掉的未戴帽头部）和`fp_no_helmet`（多报的未戴帽框）。**要看VLM本身有没有作用，重点对比`relaxed`和`hybrid`。**也看`calls`和`errors`，确认模型实际复核过，并核对有没有请求失败。加`--no-vlm`会只生成前两组。

以下是用固定种子抽取10张验证图得到的记录。

|方案|正确检出的未戴帽框|多报的未戴帽框|漏掉的未戴帽框|
|---|---:|---:|---:|
|`strict`|16|2|0|
|`relaxed`|16|4|0|
|`hybrid`|16|2|0|

这次低阈值多出的2个未戴帽框都没匹配到人工标注。VLM给这两个候选的结论都是「看不清」，所以`hybrid`把它们排除，回到与`strict`相同的计数。要判断这个趋势是否稳定，还要用后面的固定测试集验证。

想知道哪张图变了，打开同目录的`per_image.csv`。找到漏检或误报数变化的图片后，再在`reviewed_boxes.jsonl`搜图片名，看VLM为什么接受、改类或排除那个框。

小样本主要用来练熟流程。要做项目展示的对照，可以先在验证集上用50张图检查并确定阈值，再在测试集跑固定的100张。

```powershell
python vlm_review.py eval --split val --limit 50 --seed 42 --out outputs/val-three-methods-50
python vlm_review.py eval --split test --limit 100 --seed 42 --out outputs/test-three-methods-100
```

**做完后要留下的材料**是`demo1`的视频报告、测试集的三组指标和能解释结果的错例。视频让人看到流程能用，带标注的图片结果用来比较效果。更细的输出字段和面试问题见[VLM复核说明](VLM_REVIEW.md)。

## 环境与权重准备

### 安装

在项目目录打开终端。推荐Python3.10，按设备选择匹配的[PyTorch和torchvision](https://pytorch.org/get-started/previous-versions/#v280)。以下为CUDA12.8环境的示例，已装好配套版本时可直接安装项目依赖。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python check_env.py --device 0
```

`--device 0`表示第一张显卡。使用CPU时改为`--device cpu`。

如果还要跑VLM，安装[Ollama](https://ollama.com/download/windows)并下载视觉模型。

```powershell
ollama pull qwen3-vl:4b-instruct-q4_K_M
```

### 准备SHWD数据

下载并解压[SHWD](https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset)。把下面的路径换成包含`Annotations/`、`JPEGImages/`和`ImageSets/Main/`的目录。

```bash
python prepare_data.py --voc "/path/to/VOC2028"
```

转换结果保存在`dataset/`，沿用原有训练、验证和测试划分。`0`表示戴帽（`helmet`），`1`表示未戴帽（`no_helmet`）。可在`dataset/previews/`抽查标注框。

### 训练和验证

```bash
python train.py --device 0 --epochs 50 --imgsz 640 --batch 8
```

首次运行会下载`yolov8n.pt`。默认输出在`runs/shwd_yolov8n/`，包括`weights/best.pt`、`results.csv`和训练曲线。下面两节使用默认权重路径，重跑时以训练结束后打印的路径为准。

原YOLOv8n检测模型训练50轮，验证集上**mAP@0.5为0.9402，mAP@0.5:0.95为0.6092**。

### 原YOLO评估与错例

```bash
python review_errors.py --weights runs/shwd_yolov8n/weights/best.pt --split val --conf 0.25
```

`outputs/review_val/errors.csv`记录每张验证图的检测结果。筛选`fn_no_helmet>0`可以找到未戴帽漏检，已保存的错例图位于`outputs/review_val/images/`。橙框为漏检，红框为误报。

如需在独立测试集上评估整体指标，运行下面的命令。[Ultralytics验证说明](https://docs.ultralytics.com/modes/val)

```bash
yolo detect val model=runs/shwd_yolov8n/weights/best.pt data=dataset/shwd.yaml split=test device=0
```

### 原YOLO视频检测

把`demo.mp4`换成待检测视频的路径。

```bash
python detect_video.py --weights runs/shwd_yolov8n/weights/best.pt --source "demo.mp4" --output "outputs/demo_detected.mp4"
```

输出视频逐帧标出头部位置、佩戴状态和置信度。
