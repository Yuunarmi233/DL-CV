# 第二周学习任务 —— 跑通一次ResNet建模
|项目|初步方案
|---|---|
|数据来源|TCIA Bone Marrow Cytomorphology|
|首批数据类型|BLA, PMO, MYB, MNZ|
|核心模型|ResNet18|
|对照实验|随机初始化 vs ImageNet预训练|
|主要指标|PMO F1, Recall, Precision|
|其他指标|Macro F1, ACC, AUC, 混淆矩阵|
|运行平台|MacBook Air M4, 24GB 统一内存,VSCode|
|计算后端|Pytroch MPS/ CPU|
## 00项目结构
```text
week02/bone_marrow_tl/
├── docs/ 存放研究方案、实验记录和环境报告
├── scripts/ 环境检查、性能测试和数据审计的脚本
├── src/ 存放数据集读取、ResNet架构和评估的具体实现
├── configs/ 模型和实验参数配置
├── data/ 数据清单、划分CSV和原始数据及其路径
├── outputs/ 保存CheckPoint、性能指标、图像和日志
├── train.py
└── evaluate.py
```
检查当前目录分布
```Bash
find week02/bone_marrow_tl -maxdepth 3 -print
week02/bone_marrow_tl
week02/bone_marrow_tl/docs
week02/bone_marrow_tl/configs
week02/bone_marrow_tl/scripts
week02/bone_marrow_tl/scripts/check_m4_pytorch.py
week02/bone_marrow_tl/data
week02/bone_marrow_tl/outputs
week02/bone_marrow_tl/src
```
## 01检查环境 
在构建模型项目之前进行像第一周的运行环境检查
```Bash
# macOS 版本
sw_vers -productVersion
# CPU 架构，Apple Silicon 应为 arm64
uname -m
# Python 版本
python3 --version
# 当前 python3 的实际位置
which python3
# 如果当前环境有 python 命令，也检查它
command -v python
python -V
# 检查当前工作目录
pwd
# 当前文件系统剩余磁盘空间
df -h .
# 是否有 Xcode Command Line Tools
xcode-select -p
```
环境脚本文件`./week02/scripts/check_m4_pytorch.py`
```Bash
(.venv) yuunarmi@YuunarmideMacBook-Air 000-DeepLearning-CV % python3 ./week02/check_m4_pytorch.py

=== System and interpreter ===
OS: macOS-26.2-arm64-arm-64bit
CPU architecture: arm64
Python: 3.12.13
Interpreter: /Users/yuunarmi/Desktop/Project/C-Learning/000-DeepLearning-CV/.venv/bin/python3
Virtual environment: True
Free disk on current filesystem: 146 GiB

=== Packages ===
torch: 2.15.0
torchvision: 0.29.2
numpy: 2.5.5
pandas: NOT INSTALLED
scikit-learn: NOT INSTALLED
Pillow: 13.0.0
matplotlib: 3.11.2
tqdm: NOT INSTALLED
opencv-python: 5.1.0.95

=== Backend and actual training step ===
torch: 2.15.0
CUDA available (False is normal on Apple Silicon): False
MPS built: True
MPS available: True
Selected device: mps
ResNet18 input: (2, 3, 64, 64)
ResNet18 output: (2, 4)
Loss finite: True
Backward gradients finite: True
Forward/backward/optimizer step: PASS
Smoke-test time (not an epoch benchmark): 5.85s
Checkpoint save/load: PASS
Current MPS allocated tensor memory: 129.1 MiB
```

### 补充缺失的依赖
```Bash
python -m pip install pandas scikit-learn tqdm
python -c "import pandas, sklearn, tqdm; print('pandas:', pandas.__version__); print('sklearn:', sklearn.__version__); print('tqdm:', tqdm.__version__)"
python -m pip check
### 检查通过
pandas: 3.1.2
sklearn: 1.10.0
tqdm: 4.70.2
No broken requirements found.
```
### 保存环境快照
```Bash
python -m pip freeze > week02/bone_marrow_tl/docs/environment_freeze.text
```

## 02.ResNet18实际训练性能测试
使用随机生成的224x224 RGB张量 执行ResNet18的前向传播反向传播和优化器更新
并报告每一步的耗时、吞吐量和MPS内存分配情况
测试脚本存放于
`week02/bone_marrow_tl/scripts/benchmark_mps_resnet18.py`
执行测试 先尝试用`Batch Size = 8`
```Bash
cd week02/bone_marrow_tl

python scripts/benchmark_mps_resnet18.py \
  --batch-size 8 \
  --steps 5 \
  --output outputs/benchmarks/resnet18_bs8.json

```
Batch Size 8能正常完成 调整参数为16
```Bash
python scripts/benchmark_mps_resnet18.py \
  --batch-size 16 \
  --steps 5 \
  --output outputs/benchmarks/resnet18_bs16.json
```
查看结果
```Bash
cat week02/bone_marrow_tl/outputs/benchmarks/resnet18_bs8.json
{
  "torch": "2.15.0",
  "device": "mps",
  "model": "resnet18_random_init",
  "image_size": 224,
  "batch_size": 8,
  "warmup_steps": 2,
  "measured_steps": 5,
  "step_times_s": [
    0.0697,
    0.067,
    0.0713,
    0.081,
    0.1414
  ],
  "mean_step_s": 0.0861,
  "median_step_s": 0.0713,
  "images_per_second_mean": 92.92,
  "mps_current_allocated_MiB": 136.97,
  "mps_driver_allocated_MiB": 1142.19
}
cat week02/bone_marrow_tl/outputs/benchmarks/resnet18_bs16.json

{
  "torch": "2.15.0",
  "device": "mps",
  "model": "resnet18_random_init",
  "image_size": 224,
  "batch_size": 16,
  "warmup_steps": 2,
  "measured_steps": 5,
  "step_times_s": [
    0.3651,
    0.4269,
    0.4887,
    0.4657,
    0.8226
  ],
  "mean_step_s": 0.5138,
  "median_step_s": 0.4657,
  "images_per_second_mean": 31.14,
  "mps_current_allocated_MiB": 142.1,
  "mps_driver_allocated_MiB": 1158.19
}
```
上述结果中 Batch size = 8 的每秒吞吐量明显低于 Batch size = 16
再次运行尝试
```Bash
python scripts/benchmark_mps_resnet18.py \
  --batch-size 16 \
  --warmup 10 \
  --steps 30 \
  --output outputs/benchmarks/bs16_repeat.json

python scripts/benchmark_mps_resnet18.py \
  --batch-size 8 \
  --warmup 10 \
  --steps 30 \
  --output outputs/benchmarks/bs8_repeat.json
cat outputs/benchmarks/bs8_repeat.json
cat outputs/benchmarks/bs16_repeat.json
```

```json
// batch-size = 8
  "mean_step_s": 0.0612,
  "median_step_s": 0.0612,
  "images_per_second_mean": 130.8,
  "mps_current_allocated_MiB": 136.97,
  "mps_driver_allocated_MiB": 1142.19,
// batch-size = 16
  "mean_step_s": 0.1107,
  "median_step_s": 0.1104,
  "images_per_second_mean": 144.54,
  "mps_current_allocated_MiB": 143.0,
  "mps_driver_allocated_MiB": 1158.19
```


## 03.准备数据
本次训练数据使用`Bone-Marrow-Cytomorphology_MLL_Helmholtz_Fraunhofer_v1`
来自Kaggle的第三方数据库;其中包含来自945名被诊断患有各种血液疾病的患者的171374个专家注释的**单个骨髓细胞**图像
包含了21类细胞
存放在`week02/bone_marrow_tl/data/bone_marrow_cell_dataset/`下

### 图片检查
对于数据集下载的图片,我们要分别检查数量、完整性以及重复性
#### 图片类别、数量的核对
统计21个类别的JPG数量、检查四个目标分类、抽查部分图片、输出csv和Json
`week02/bone_marrow_tl/scripts/inspect_bone_marrow.py`

```Bash
cd week02/bone_marrow_tl
python scripts/inspect_bone_marrow.py \
  --root "./data/bone_marrow_cell_dataset/" --output "./outputs/reports"
```

```text
Found class directories: 21
Missing expected classes: (none)
Unexpected class directories: (none)

ABE           8
ART      19,630
BAS         441
BLA      11,973  [FOCUS]
EBO      27,395
EOS       5,883
FGC          47
HAC         409
KSC          42
LYI          65
LYT      26,242
MMZ       3,055  [FOCUS]
MON       4,040
MYB       6,557  [FOCUS]
NGB       9,968
NGS      29,424
NIF       3,538
OTH         294
PEB       2,740
PLM       7,629
PMO      11,994  [FOCUS]
JPEG total (current): 171,374
Focus 4 classes (current): 33,579
Sample image verification failures: 0
```
注意核对官方信息
#### 检查图片是否读取完整
构建脚本`week02/bone_marrow_tl/scripts/check_image_integrity.py`
核心的检查代码
```python
# 遍历目录下的图片
for image_path in image_paths:
  total += 1
  try:
    with Image.open(image_path) as img:
      img.load() 
    succes += 1
  except Exception as error:
    failed_files.append((str(image_path), str(error)))
    print(f"FAILED: {image_path.name} | {error}")
```
```Bash
python scripts/check_image_integrity.py
```
```text

========== RESULT ==========
Total:   33579
Success: 33578
Failed:  1
CHECK REQUIRED: Unexpected count or unreadable images.
/Users/yuunarmi/Desktop/Project/C-Learning/000-DeepLearning-CV/week02/bone_marrow_tl/data/bone_marrow_cell_dataset/MYB/5001-6000/MYB_05527.jpg | broken data stream when reading image file
```
再手动检查一下损坏的图片，VSCode中可以预览打开
```Bash

python - <<'PY'
from pathlib import Path
from PIL import Image
# 目标图片
path = Path(
    "data/bone_marrow_cell_dataset/"
    "MYB/5001-6000/MYB_05527.jpg"
)
# 检查文件是否存在及大小
print("Exists:", path.exists())
print("File size:", path.stat().st_size, "bytes")
# 检查 Pillow 是否能够识别图片
with Image.open(path) as img:
    print("Format:", img.format)
    print("Size:", img.size)
    print("Mode:", img.mode)
# 尝试完整解码
try:
    with Image.open(path) as img:
        img.load()
    print("Full decode: PASS")
except Exception as e:
    print("Full decode: FAILED")
    print("Error type:", type(e).__name__)
    print("Error:", e)
PY
```
`img.load` 解码失败
尝试容错解码
```Bash
python - <<'PY'
from PIL import Image, ImageFile
path = "data/bone_marrow_cell_dataset/MYB/5001-6000/MYB_05527.jpg"
ImageFile.LOAD_TRUNCATED_IMAGES = True # 尝试读取不完整或截断的图片
try:
    with Image.open(path) as img:
        img.load()
        print("Tolerant decode: PASS")
        print("Size:", img.size)
        print("Mode:", img.mode)
except Exception as error:
    print("Tolerant decode: FAILED")
    print("Error:", error)
PY
```text
Tolerant decode: PASS
Size: (250, 250)
Mode: RGB
```
容错解码通过,进一步检查源码格式
```Bash
python - <<'PY'
from pathlib import Path
path = Path(
    "data/bone_marrow_cell_dataset/"
    "MYB/5001-6000/MYB_05527.jpg"
)
# 以二进制形式读取文件
data = path.read_bytes()
# 读取文件开头和末尾
start = data[:2]
end = data[-2:]
print("File size:", len(data), "bytes")
print("First 2 bytes:", start.hex(" "))
print("Last 2 bytes:", end.hex(" "))
print("Last 16 bytes:", data[-16:].hex(" "))
print("SOI marker:", start == b"\xff\xd8")
print("EOI marker:", end == b"\xff\xd9")
PY
```
标准的JPGE有两个重要标记
- `FF D8`: SOI(Start of image) 标识图像的起点
- `FF D9`: EOI(End of image) 标识图像的结束
两个标识都正常
```text
File size: 38001 bytes
First 2 bytes: ff d8
Last 2 bytes: ff d9
Last 16 bytes: da fa ff 00 c0 3d 3a df 0d 1f fa f6 bf 43 ff d9
SOI marker: True
EOI marker: True
```
再做一个额外的验证实验: 用macOS自带解码器`sips`独立验证
将图片转为png经过解码和重新编码的过程,若成功生成了对应的png则表示解码成功
```Bash
sips -s format png \
  "data/bone_marrow_cell_dataset/MYB/5001-6000/MYB_05527.jpg" \
  --out "/tmp/MYB_05527_sips.png"
```
png文件成功生成。
再看看生成的png能否解码成功
```Bash
python - <<'PY'
from pathlib import Path
from PIL import Image
path = Path("/tmp/MYB_05527_sips.png")
print("File exists:", path.is_file())
with Image.open(path) as img:
    print("Format:", img.format)
    print("Size:", img.size)
    print("Mode:", img.mode)
    img.load()
    print("PNG decode: PASS")
PY
```
很显然,转成png也能成功解码
```text
File exists: True
Format: PNG
Size: (250, 250)
Mode: RGB
PNG decode: PASS
```
回到数据集官网的图片重新核查，确实发现图片存在一小部分的异常区域
既然我们已经弄清楚了问题的来源：数据集本身的图片就有异常
那么我们接下来就不将这个图片纳入训练库 防止dataloader读取错误
#### 记录图片删除信息
文件：MYB/5001-6000/MYB_05527.jpg
问题：JPEG 严格解码失败
现象：右下角可见异常矩形色带
其他验证：容错解码与 macOS sips 转换成功
处理方式：排除正式实验

*理论上可以直接删除jpg数据，但在严格的科研工作中，保留原始数据并且在后续的操作记录中排除能使得工作流程更具有溯源性*

在实际的科研工作中，要注意做好两种数据类型的区分
- 原始数据:从数据集下载下来的最初状态,尽量不要改动
- 分析数据集: 根据标准纳入了实验分析的样本,是进行实验处理的对象。

*在后续的操作中我们还需要引入一个`manifest.csv`表格,记录每张图片的路径、标签以及是否纳入训练*

#### 检查图片重复
这一步需要排查完全相同的图片，确保训练的可靠性
采用 **SHA-256** 算法

脚本文件:`scripts/check_duplicates.py`
检测哈希值的核心代码：
```python
import hashlib
def file_sha256(path):
  hasher = hashlib.hash256 #读取函数
  with path.open("rb") as file: 
    while True: 
      chunck = file.read(1024*1024) # 每次读取最大1Mbit
      if not chunk:
        break
        hasher.update(chunk) # 更新到hasher存放的信息
  return hasher.hexdigest()

```
检测重复性的核心实现: 相同哈希值的文件分组
```python
from collections import defaultdict
hash_to_paths = defaultdict(list) # 创建一个字典记录hash重复与非重复组
# 当使用一个未创建的列表名称作为索引时，会自动创建对应的列表
```
根据hash号创建分组
```python
    for image_path in image_paths:
        digest = file_sha256(image_path)
        hash_to_paths[digest].append(image_path)  # 为每一个hash号创建一个列表，当hash号不存在时自动创建，存在时则直接加入到对应的hash号分组中
        file_count += 1
```
提取出组内元素>1的索引
```python 
duplicates_group = [
  (digest,paths) = for digest,paths in hash_to_paths.items()
  if len(paths) > 1
]
```

执行图片重复性检测
```Bash
python scripts/check_duplicates.py
```
查看检查结果
```text
========== EXACT DUPLICATE CHECK ==========
JPEG files checked: 33579
Duplicate groups: 0
Extra duplicate copies: 0
Groups spanning multiple classes: 0
Report: /Users/yuunarmi/Desktop/Project/C-Learning/000-DeepLearning-CV/week02/bone_marrow_tl/outputs/reports/focus4_exact_duplicates.csv
This only detects byte-for-byte duplicates, not visually similar images.
```
检查通过,进入下一步: 建立四分类索引Manifest


### 建立分类索引Manifest
这一步是要制定一个索引表格，记录每张图片对应的文件路径`relative_path`,类别名`class_name`,标签对应的下标`label`,是否收录`status`,排除原因`exclude_reason`
#### 明确标签与类别的对应关系
首先明确标签下标与类别的对应关系:
我们从成熟度递增的顺序来设定下标
|label|class_name|full_name|
|---|---|---|
|0|BLA|blast|
|1|PMO|Promyelocytes|
|2|MYB|myelocyte|
|3|MMZ|metamylocyte|
#### 记录被排除的样本
前面我们排除了一张异常的图片`MYB/5001-6000/MYB_05527.jpg`
将其简单地记录下来,并在后续的工作中做好标记
```Bash
cat > data/exclusions.csv <<'CSV'
relative_path,reason
MYB/5001-6000/MYB_05527.jpg,strict_decode_failed
CSV
```
#### 构建manifest
相关脚本`scripts/build_manifest.py/`
映射标签和类别
```python
class_to_label ={
  "BLA" :0,
  "PMO" :1,
  "MYB" :2,
  "MMZ" :3,
}
```
读取排除清单
```python
exclusions_path = project_root / "data" / "exclusions.csv"
exclusions = {}
with exclusion_path.open(
  "r", encoding = "utf-8-sig", newline = ""
) as f:
  reader = csv.DictReader(f) # 这一步是将csv文件中的每一行转换成dict 的索引格式
  for entry in reader:
    relative_path = entry["relative_path"].strip()
    reason = entry["reason"].strip()
    exclusion[relative_path] = reason # 记录原因
```
扫描所有图片并建立索引
```python
for class_name,label in class_to_label.items(): #类别名和标签和目录名一致,可以将这两项用于索引,并在后续直接导入表格中
  class_dir = image_root/class_name
  for image_path int image_paths:
    # 将绝对路径转换成相对路径 relative_to ; as_posix() 统一成Unix风格路径
    relative_path = image_path.relative_to(image_root).as_posix()
    reason = exclusions.get(relative_path, "") # 检查是否排除原因y,无则返回空
    record.append({
      "relative_path" = relativate_path,
      "class_name" = class_name,
      "label" = label,
      "status" = "exclude" if reason else "include", # 根据是否记录排除原因来标记状态
      "exclude_reason": reason,
    })
```
写入到.csv中
```python
with manifest_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(records)
```


---

运行脚本
```Bash
python scripts/build_manifest.py
```
```text
BLA: 11973 JPG files
PMO: 11994 JPG files
MYB: 6557 JPG files
MMZ: 3055 JPG files

========== MANIFEST RESULT ==========
Total records: 33579
Included: 33578
Excluded: 1
```
再检查一下有没有被正常排除
- 输出文件的总行数应该等于总细胞数量 + 1(表头) 总共  33580 行
```Bash
wc -l data/manifests/focus4_manifest.csv
```
- 异常图片的行检查
```Bash
grep "MYB_05527.jpg" data/manifests/focus4_manifest.csv
```
```text
MYB/5001-6000/MYB_05527.jpg,MYB,2,exclude,strict_decode_failed
```
至此 manifest的构建完成
---
在进入下一阶段之前，我们先回顾一下前面的步骤都做了什么
这一部分是数据的准备工作，我们实现了从数据获取到最终获得一个manifest的登记表格
|步骤|使用脚本/操作|输出文件/得到的信息|
|---|---|---|
|图片数量审计|`inspect_bone_marrow.py`|各个分类细胞的数量信息,标记了关注的分类;输出`outputs/reports/dataset_class_counts.csv`|
|图片完整性检查|`check_image_integrity.py`|遍历所有图片,记录无法读取的图片信息|
|图片重复检查|`check_duplicates.py`|确认所有图片不重复,输出`focus4_exact_duplicates.csv`|
|生成manifest文件|`build_manifest.py`|生成最终的纳入训练的图片路径及其对应分类,输出了`/data/manifests/focus4_manifest.csv`|


