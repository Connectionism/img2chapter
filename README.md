# img2chapter

本地、离线运行的「图片 → 文字 → 自动分章 → 每章一个 txt」工具：带图形界面和命令行，支持单张/批量图片，输出可直接阅读的章节文件，并附一个可查询输出路径的本地接口。

## 功能概览

- **离线识别**：识别过程不联网；模型都在本机。体积小的 [RapidOCR](https://pypi.org/project/rapidocr-onnxruntime/)（PP-OCRv4 中文，默认，推荐）随 pip 包自带；也可用 TrOCR（transformers）或 Tesseract。
- **图形界面 + 命令行**：`python run_gui.py` 拖入图片开始；`python run_cli.py run <图片或文件夹>` 适合批处理。
- **图片预处理**：自动转正横置/倒置图片（0/90/180/270°）、纠正 ±12° 倾斜、清除大面积黑团墨渍、去噪与对比度拉伸。
- **密排页 / 稀疏页都稳**：按墨迹投影切行，自动拆开密排行、裁掉桌面背景；字太小时自动提高分辨率重识别。
- **排除区域**：在界面上框掉公章、印章、黑块、手写批注，框内不识别；支持按文件单独设置，也可用 `--exclude`。
- **上下文纠错**：整页分词后按语境给候选打分，修正形近错字（如 `瓣证法 → 辩证法`、`己经 → 已经`），只换字不增删字。
- **识别后审查**：把「整段不像词」的片段处理成三档——有证据才改（`[改]`）、只记录建议（`[建议]`）、标人工复核（`[需复核]`），并写出 `审查报告.txt`。
- **自动分章**：按段落/标题线索把全文切成章节，每章一个 `NN_标题.txt`；另有 `00_目录.txt`、`全文.txt`、`manifest.json`。
- **导出格式**：`txt`（默认）、`markdown`、`json` 可选。
- **可扩展**：OCR 引擎、分段器、标题抽取器、导出器全部走注册表插件式扩展，不修改主流程。

## 快速开始

环境：Windows 10/11（其它系统需自行适配启动脚本），Python 3.10+。

```bat
git clone https://github.com/Connectionism/img2chapter.git
cd img2chapter

:: 安装依赖（国内可用阿里云镜像）
python -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple

:: 可选：检查环境和可用引擎
python run_cli.py probe

:: 图形界面
python run_gui.py

:: 命令行：单张图片（省略 --engine 时读 config.yaml，默认 rapidocr）
python run_cli.py run "D:\扫描件\page1.jpg"

:: 命令行：整批图片 + 导出 json + 排除顶部 15% 的页眉
python run_cli.py run "D:\扫描件" --formats txt,markdown,json --exclude 0,0,1,0.15

:: 查询最近一次任务的输出路径
python run_cli.py query
```

输出目录（默认 `./output/<时间戳>/`）：

```text
00_目录.txt          # 章节目录
全文.txt             # 全部章节拼接
01_标题.txt ...      # 每章一个文件
审查报告.txt          # 审查改动 / 建议 / 需人工复核（有审查项时生成）
manifest.json        # 任务元数据、来源图片、耗时、引擎、章节等
```

Windows 下也可以直接双击 `启动.bat` 启动界面；`安装依赖.bat` 用镜像安装依赖，`下载模型.bat` 下载 TrOCR 模型。

## 识别模型下载

### 1. 默认引擎：RapidOCR（随 pip 包自带，无需单独下载）

```bat
python -m pip install rapidocr-onnxruntime -i https://mirrors.aliyun.com/pypi/simple
```

模型（PP-OCRv4 检测 + 中文识别 + 方向分类）打包在 `rapidocr-onnxruntime` 里，装完即离线可用。
项目页：<https://pypi.org/project/rapidocr-onnxruntime/> ｜ 源码：<https://github.com/RapidAI/RapidOCR>

### 2. 可选：TrOCR（`microsoft/trocr-base-printed`，约 1.3 GB）

> 注意：TrOCR base-printed 是**英文印刷体**模型，识别中文效果明显不如 RapidOCR（中文扫描件请用默认引擎）。需要英文或对比测试时再装。

- Hugging Face 模型页：<https://huggingface.co/microsoft/trocr-base-printed>
- 国内镜像模型页：<https://hf-mirror.com/microsoft/trocr-base-printed/tree/main>

自动下载到 `models/trocr/`（走国内镜像，支持断点续传）：

```bat
python probes\fetch_model.py --model microsoft/trocr-base-printed --dest models\trocr --mirror https://hf-mirror.com
```

或者直接用 `huggingface_hub`：

```bat
python -m pip install huggingface_hub -i https://mirrors.aliyun.com/pypi/simple
set HF_ENDPOINT=https://hf-mirror.com
python -c "from huggingface_hub import snapshot_download; snapshot_download('microsoft/trocr-base-printed', local_dir='models/trocr')"
```

下载完成后把 `config.yaml` 的 `ocr.engine` 改成 `trocr`（或命令行 `--engine trocr`）。
`probes/env_check.py` / `run_cli.py probe` 会检查模型文件是否齐全。

### 3. 可选：Tesseract（系统程序 + 中文模型）

- Windows 安装包：<https://github.com/UB-Mannheim/tesseract/wiki>
- 中文识别模型 `chi_sim.traineddata`：<https://github.com/tesseract-ocr/tessdata_fast/blob/main/chi_sim.traineddata>
  （直链：<https://github.com/tesseract-ocr/tessdata_fast/raw/main/chi_sim.traineddata>）
- 把 `chi_sim.traineddata` 放进 Tesseract 的 `tessdata` 目录，再装 `pytesseract`，然后用 `--engine tesseract`。

### 4. 可选：显卡加速（onnxruntime-gpu）

默认的 RapidOCR 走 onnxruntime；**只有装了 onnxruntime-gpu 并且 CUDA/cuDNN 版本匹配时才会用显卡**，CPU 版 onnxruntime 会静默使用 CPU（任务管理器里 GPU 占用很低是正常的）。

| 本机 CUDA | cuDNN | 可用的 onnxruntime-gpu |
| --- | --- | --- |
| 11.8 | 8.x | `<= 1.17.x`（如 1.17.1） |
| 12.x | 9.x | `>= 1.18`（如 1.23.x） |

```bat
pip uninstall -y onnxruntime
python -m pip install onnxruntime-gpu==1.17.1 -i https://mirrors.aliyun.com/pypi/simple
python -c "import onnxruntime as o; print(o.get_available_providers())"
```

看到 `CUDAExecutionProvider` 即生效。Torch 引擎（TrOCR）使用 torch 自带的 CUDA。

## 配置说明（`config.yaml` 常用项）

```yaml
runtime:
  offline: true          # 离网模式：不会联网下载任何模型
  device: auto           # auto / cpu / cuda
input:
  max_side: 2400         # 载入最长边；小字多可到 3000
  auto_upscale: true     # 行高太小时自动提高分辨率
ocr:
  engine: rapidocr       # rapidocr / trocr / tesseract / auto / mock
  min_score: 0.35        # 丢弃低于该置信度的识别行
  options:
    det_limit_side_len: 1600   # RapidOCR 检测边长（默认 736，小字建议 1600~2000）
    det_db_box_thresh: 0.4     # 漏行时调低
    det_db_unclip_ratio: 1.8   # 行首尾被切时调大
    drop_score: 0.3            # 提高召回
preprocess:
  auto_orient: true      # 自动转正
  deskew: true           # 自动纠偏 ±12°
  suppress_blobs: true   # 清除黑团
postprocess:
  enabled: true
  engine: context        # context（上下文纠错）/ lexicon / off
  lexicon: []            # 专业术语白名单，纠错器不会改动它们
review:
  enabled: true          # 识别后审查
  report: true           # 写 审查报告.txt
segment:
  threshold: 0.55        # 越小切得越碎
exclusions:
  enabled: false
  regions: []            # "x,y,w,h" 归一化；或者界面里框选
export:
  dir: output
  formats: [txt]
```

命令行临时覆盖：`python run_cli.py run 图片.jpg --set ocr.options.det_limit_side_len=2000`。

## 命令行速查

```bat
python run_cli.py run <路径> [--engine rapidocr|trocr|tesseract|auto] [--out 目录]
                           [--formats txt,markdown,json] [--exclude X,Y,W,H]...
python run_cli.py compare "D:\样品.jpg" --engines rapidocr,trocr   :: 多引擎对比
python run_cli.py probe                                            :: 环境/模型/显卡检查
python run_cli.py query [任务号] [--json]                          :: 查询输出路径
python run_cli.py list [--limit 20]                                :: 历史任务
python run_cli.py engines                                          :: 可用引擎
```

辅助工具：

```bat
python probes\diagnose_image.py "图片.jpg" --save-dir D:\crops      :: 看切行/转正/纠偏结果
python probes\bench.py "图片.jpg" --repeat 2                        :: 分阶段耗时
python probes\review_file.py "全文.txt" [--apply 全文.审查后.txt]   :: 只审查已有文本
python probes\env_check.py                                          :: 依赖体检
```

## 作为库调用

```python
from img2chapter import run, jobs, api

result = run(None, ["D:/扫描件"])        # config 传 None 使用默认配置
print(result.job_dir, len(result.chapters))

api.query_outputs(result.job_id)          # 输出路径、章节、文件清单
jobs.list_jobs(limit=10)                  # 历史任务
```

## 项目结构

```text
run_gui.py / run_cli.py      图形界面 / 命令行入口
config.yaml                  默认配置
requirements.txt             依赖
启动.bat / 安装依赖.bat / 下载模型.bat
probes/                      诊断与辅助脚本（体检、切行诊断、耗时、审查）
img2chapter/
  ocr/                       识别引擎插件（rapidocr / trocr / tesseract / paddleocr / easyocr / mock）
  layout/                    行 → 段落版面还原
  segment/                   章节分段（heuristic / topic_shift / fixed_window）
  title/                     章节标题抽取
  export/                    txt / markdown / json 导出
  ui/                        tkinter 界面与排除区域编辑器
  preprocess.py              转正、纠偏、黑团、去噪、对比度
  exclusions.py              排除区域（归一化坐标、逐图）
  postprocess.py             上下文纠错（形近字 + 语境）
  review.py                  识别后审查与审查报告
  pipeline.py                主流程
  api.py / jobs.py           输出路径查询接口与历史任务
  cli.py                     命令行
```

## 常见问题

- **GPU 占用只有 1%**：`config.yaml` 的 `device: cuda` 只对 torch 引擎（TrOCR）生效；RapidOCR 需要装对应版本的 `onnxruntime-gpu`（见上），否则一直用 CPU，这是正常的。
- **识别慢**：用 `probes\bench.py` 看各阶段耗时；`识别` 占大头且跑在 CPU 时换 onnxruntime-gpu；`预处理` 占大头可以关掉 `deskew`（页面本身平整时）。
- **中文精度不够**：确认 `ocr.engine: rapidocr`，并把 `det_limit_side_len` 调到 1600~2000、`input.max_side` 调到 3000；行高尽量 ≥32px。TrOCR 的 base-printed 是英文模型，不适合中文。
- **改错了字**：`postprocess.enabled: false` / `review.enabled: false` 可分别关闭纠错与审查；专业名词写进 `postprocess.lexicon` 即可受保护。
- **漏掉的字在公章里**：用界面「排除区域…」把公章框掉，或命令行 `--exclude x,y,w,h`（0~1 归一化）。
- **审查报告里的三档**：`[改]` 已改正文、`[建议]` 只是候选（高频但无旁证，不改正文）、`[需复核]` 是整段不认识的字词。

## 许可

本仓库用于个人学习与自用。未附带第三方模型权重；RapidOCR、TrOCR、Tesseract 分别遵循各自的开源许可。
