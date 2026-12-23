# 第二周学习任务 —— 跑通一次ResNet建模
本次训练的任务是对比ResNet18无预先训练的预测效果，与ImageNet预先训练的模型预测效果进行对比
需要明确的局限性是:本数据集中并没有明确每个样本的来源患者,因此可能存在同一患者的多个细胞图片纳入训练,从而降低了泛化能力。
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

## 04.数据集的构建
这一部分的任务是将`33578`条有效样本划分为Train、Validation和Test三个数据子集
使用了`sklearn.model_selection` 的 `train_test_split`函数进行数据集的划分
构建数据集划分脚本`scripts/split_dataset.py`
先从manifest中提取出有效的样本
```python
from pathlib import Path
import panda as pd
import sklearn.model_selection import train_test_split

manifest = pd.read_csv(manifest_path)
valid_samples = manifest.loc[
  manifest["status"] = "include",
  ["relative_path", "class_name","label"]
].copy()
```
核心操作是进行数据集的两次划分
第一次是划分训练集和测试集 ,以4:1的比例划分
```python
trainvel,test = train_test_split(
  valid_samples,
  test_size = 0.20, #指定测试集的比例
  random_state  = random_seed,
  stratify = valid_samples["label"],#保持各个类别在测试集和训练集的分类比例一致
)
```
得到的输出是两个和valid_samples同表头的dataframe,进行了样本随机的分割
第二次划分是对已经划分了的训练集再次划分出验证集
```python
train, val = train_test_split(
  trainval,
  test_size = 0.2,
  random_state = random_seed,
  stratify = trainval["label"],
)
```

这里是基于已经划分一次的占0.8的训练集进行验证集的划分,占总样本的0.16

标记各个数据集的所属然后合并
这里使用了pd的.assign函数来实现新增列,初始化为同一个值
```python
train.assign(split = "train")
test.assign(split = "test")
val.assign(split = "val")
result = pd.concat([train,val,test],ignore_index = True)
# 重新根据图片编号排序方便查阅
result = result.sort_values("relative_path").reset_index(drop=True)
```
输出为表格
```python
result.to_csv("splits/focus4_split_seed42.csv", index=False)
```
```Bash
python scripts/split_dataset.py
```
输出信息
```text
=== STRATIFIED DATA SPLIT ===
Included samples: 33578
Train: 21489
Val:   5373
Test:  6716

Counts by class and split:
split       test  train   val
class_name                   
BLA         2395   7662  1916
MMZ          611   1955   489
MYB         1311   4196  1049
PMO         2399   7676  1919
```
再进行简单的检查
```Bash
# 检查 CSV 总行
wc -l data/splits/focus4_split_seed42.csv

# 查看前几条记录
head -n 6 data/splits/focus4_split_seed42.csv

# 确认异常样本没有进入划分
grep -c "MYB_05527.jpg" data/splits/focus4_split_seed42.csv
```
```text
33579 data/splits/focus4_split_seed42.csv
relative_path,class_name,label,split
BLA/0001-1000/BLA_00001.jpg,BLA,0,train
BLA/0001-1000/BLA_00002.jpg,BLA,0,test
BLA/0001-1000/BLA_00003.jpg,BLA,0,train
BLA/0001-1000/BLA_00004.jpg,BLA,0,train
BLA/0001-1000/BLA_00005.jpg,BLA,0,test
0
```

这一步做完,我们就得到了划分好的数据集,信息存放在`data/splits/focus4_split_seed42.csv`中,可以推进到下一步:数据预处理和数据增强
本轮新增的文件和功能
|步骤|文件|作用|
|---|---|---|
|划分数据集|scripts
/`split_dataset.py`|对数据集进行分割|
|划分好的数据集|`data/splits/focus4_split_seed42.csv`|带有子集归属信息的csv表格|


## 05.图像预处理和数据增强
图像预处理是为了让图像数据符合输入模型的要求,例如统一尺寸,转化为张量以及标准化处理。
而数据增强是针对训练集,通过将图片数据进行随机变化(符合人类视觉直觉的变化,例如翻转和旋转),以增强训练模型的泛化能力只对训练集执行。

### 数据预处理和数据增强
回到课题的本身,我们要做的事情是比对ImageNet预训练模型和随机初始化模型的效能,所以在大部分预处理手段上也要参考模型的最佳参数或者是ImageNet预训练所采用的默认参数；例如归一化的步骤要选用ImageNet的归一化参数:
```python
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
```

torchvision 官方 ResNet18 权重的默认推理预处理还包含 Resize(256) 和 CenterCrop(224)
**本次实验采用直接缩放至224x224,尽可能保留完整的细胞图像**

**在本轮操作中,我们需要保留在后续代码中能够复用的代码,也就是模块model,这部分代码存放于`/src/` 下，可以供后续的流程复用** 这样的源码也就是所说的 **面向对象思想**

本轮操作产生的代码有两个:
`src/image_transforms.py`定义了分别对训练集,测试集和验证集的不同操作策略,输入的参数为对应集合的字符串,比如"train"
`scripts/check_image_transforms.py`则是检验预处理结果的执行脚本,输出可视化对比图

---

#### 预处理模块定义 - `src/image_transforms.py`

先记录特定参数作为全局变量
```python
from torchvision import transforms
from torchvision.transforms import InterpolationMode
IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
```
首先必须要理解的一个函数 `transforms.Compose()`
能实现将参数传入一个列表对象中的操作中**依次执行**
采用了`__call__()`的传入方法


所以该模块所定义的图像变换函数的返回结果就是执行这一系列操作,
也就是 `transforms.Compose(<操作步骤组合的列表>)`
```python
return transforms.Compose(steps)
```

```python
steps = [ # 记录操作步骤
  transforms.Resize(IMAGE_SIZE,
  # interpolation对应缩放图片所用的插值算法 
  # InterpolationMode.BILINEAR 则是常用的双线性插值
  interpolation=InterpolationMode.BILINEAR),
]
# 对训练集还需要作数据增强 即随机翻转操作
if split == "train":
  steps.extend([
    treansforms.RandomHorizontalFlip(p = 0.5),
    treansforms.RandomVerticalFlip(p = 0.5),
  ])

# 再加入后续的转化张量和标准化操作
steps.extend([
  transforms.ToTensor(),
  transforms.Normalize(mean = IMAGENET_MEAN,
  std = IMAGENET_STD,)
])
```
#### 检查预处理结果
接下来定义的是执行脚本`/scripts/check_image_transforms.py`
该脚本主要是执行上一步定义的`build_transform()`操作
```python
train_transform = build_transform("train")
val_transform = build_transform("val")
train_tensor = train_transform(original)
val_tensor = val_transform(original)
# 对验证集进行重复操作观察结果是否一致,训练集由于引入了随机翻转,不一定保持严格一致。
val_tensor_repeat = val_transform(original)
```
在预处理操作之后,预期的张量形状应该是(3,224,224)
```python
expected_shape = (3, *IMAGE_SIZE)
assert tuple(train_tensor.shape) == expected_shape
assert tuple(val_tensor.shape) == expected_shape
```
选择第一个出现的训练集中的PMO样本
```python
def select_example(split_csv: Path):
    with split_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "train" and row["class_name"] == "PMO":
                return row
```
画出对比图
```python
fig, axes = plt.subplots(1, 3, figsize=(11, 4))
panels = [
  (original, "Original RGB"),
  
  (to_display_array(val_tensor), "Val/Test (de-normalized)"),
  (to_display_array(train_tensor), "Train (de-normalized)"),
]
for ax, (img, title) in zip(axes, panels):
ax.imshow(img)
ax.set_title(title)
ax.axis("off")
```

```Bash
python scripts/check_image_transforms.py
```
```text
Selected image: PMO/0001-1000/PMO_00001.jpg
Label: PMO 1
Original size: (250, 250)
Train tensor shape: (3, 224, 224)
Validation tensor shape: (3, 224, 224)
Tensor dtype: torch.float32
Validation tensor min/max: -2.0007 2.6400
Validation deterministic: PASS
Preprocessing checks: PASS
Preview saved: /Users/yuunarmi/Desktop/Project/C-Learning/000-DeepLearning-CV/week02/bone_marrow_tl/outputs/figures/preprocessing_preview.png
```
查看输出的图片文件![check_image_transforms_png](bone_marrow_tl/outputs/figures/preprocessing_preview.png)
由于数据集的图片本身是250x250,经过Resize之后变化不明显,Train的预处理也实现了翻转操作

---
至此,数据预处理操作定义完毕,在推进到下一阶段之前,我们回顾一下这一阶段产生的文件

|步骤|对应的文件|作用|
|---|---|---|
|图片预处理|`src/image_transforms.py`|定义了每个子集对应的处理操作|
|预处理的检验|`scripts/check_image_transforms.py`|检验预处理结果|
|预处理的检验|`outputs/figures.preprocessing_preview.png`|抽查的第一张训练集的PMO图片,检查预处理效果|

## 06.输入数据的准备 - 构建Dataset和DataLoader
这一阶段是做输入模型之前的最后准备,构建出两个文件:分别是`Dataset` 和 `Dataloader`
Dataset是一个类,它的职责是根据**所属子集**将每个图片执行预处理并能用索引的形式来获得**预处理的图片张量和标签**;基于我们的项目,我们将其命名为`BoneMarrowDataset`
而DataLoader的职责是按照Batch Size 组织多个样本,可以打乱或并行加载,返回到数据是Batch Tensor:(batch_size, channel_num, height, weight) 是模型的接收形式
#### Dataset 的构建
dataset的定义存放在`src/datasets.py`中
定义了`BoneMarrowDataset`,继承自`torch.utils.data`的`Dataset`模块
```python
from torch.utils.data import Dataset
class BoneMarrowDataset(Dataset):
  # 接收如下参数
   def __init__(
        self,
        split_csv: Path, # 固定的数据划分的csv路径
        image_root: Path, # 原始jpg数据的根目录
        split: str, # 选择划分归属
        transform=None, # 预处理操作
    )
```
观察Dataset源码,其本质实际上是按照整数索引的类
```python
def __getitem__(self, index) -> _T_co:
def __add__(self, other: "Dataset[_T_co]") -> "ConcatDataset[_T_co]":
        return ConcatDataset([self, other])
```
```python
  self.samples = [] # 创建一个空列表,保存相对路径和标签信息
  # 读取csv文件
  with Path(split_csv).open(
            "r", encoding="utf-8-sig", newline=""
        ) as f:
            reader = csv.DictReader(f)
            for row in reader:
              #  添加对应归属的列
                if row["split"] == split:
                    self.samples.append((
                        row["relative_path"],
                        int(row["label"]),
                    ))
```

用`__getitem__`获取图片所在的路径和标签信息
```Python
def __getitem__(self, index):
  relative_path, label = self.samples[index]
  image_path = self.image_root / relative_path
  with Image.open(image_path) as img:
    image = img.convert("RGB")
  return image, label
```
调用方式:
```python
image_path, label = train_dataset[0]
# 返回第一张图片的路径和标签信息
```
---

验证dataset的构建 `/scripts/check_dataset.py`
导入dataset模块以及所需要执行的操作模块
这一步要检验的是各个数据集的样本数量
以及能否正常读取
```Python
from src.datasets import BoneMarrowDataset
from src.image_transforms import build_transform
# 预期的各个子集的图片数量
expected_counts = {
    "train": 21489,
    "val": 5373,
    "test": 6716,
}
assert len(dataset) == expected_counts[split]
```
每个子集抽取第一张
```python
image, label = dataset[0]
# 检查形状, 数据格式和标签
print("Image shape:", tuple(image.shape))
print("Image dtype:", image.dtype)
print("Label:", label)
```
注意这里涉及到本地模块的导入,不能直接*按照文件路径执行*执行
```python
from src.datasets import BoneMarrowDataset
from src.image_transforms import build_transform
```
要按照 **模块名称**来执行
```Bash
python -m scripts.check_dataset
```
```text
Split: train
Dataset length: 21489
Image shape: (3, 224, 224)
Image dtype: torch.float32
Label: 0

Split: val
Dataset length: 5373
Image shape: (3, 224, 224)
Image dtype: torch.float32
Label: 0

Split: test
Dataset length: 6716
Image shape: (3, 224, 224)
Image dtype: torch.float32
Label: 0

Dataset checks: PASS
```
#### Dataloader的检验
通过上一步,我们获得的最核心的东西就是单个图片的张量信息以及其对应的labels
这一步我们要将这两类信息按照设定的Batch_size打包,以便后续传入模型中快速计算
原先的images形状为(3,224,224) 对应其通道数、高和宽
原先的labels就是一个数值
经过dataloader处理之后,引入了新的维度,也就是Batch_size
images.sahpe = (16,3,224,224); labels.shape = (16,)

---
在pytorch中已经提供了可以直接传入模型的类Dataloader
**这一步不需要新增源码,因为Dataloader是torch本身就存在的类**
因此我们只需了解参数原理,在后续步骤中直接使用就可以了
```python
from torch.utils.data import DataLoader 
# 只需要传入初始化参数就能完成构建
train_loader = DataLoader(
    train_dataset, # 传入dataset
    batch_size=16, # 设定尺寸
    shuffle=True, # 打乱样本索引的访问顺序,一般在训练集中设置,而验证集或测试集无需打乱访问顺序
    num_workers=0,  # 启用的额外DataLoader工作子进程数
    # 首次验证时建议不引入新的子进程
)
```
同样的构建验证集和测试集的Dataloader

---
检测dataloader是否能正常使用
`scripts/check_dataloader.py`
```python
from torch.utils.data import DataLoader
# 同样的也要导入刚刚构建dataset的模块和类
from src.datasets import BoneMarrowDataset
from src.image_transforms import build_transform
# 设定全局变量 Batch_size
BATCH_SIZE = 16
```
主要是检查批次数量
```python
# python的//默认是向下取整,这里用了个小巧思实现了向上取整
expected_batches = (len(dataset) + BATCH_SIZE - 1) // BATCH_SIZE
```
```Bash
python -m scripts.check_dataloader
```

```text
Split: train
Samples: 21489
Batches: 1344
Images shape: (16, 3, 224, 224)
Labels shape: (16,)
Images dtype: torch.float32
Labels dtype: torch.int64
First batch labels: [0, 1, 1, 1, 2, 2, 2, 2, 2, 0, 2, 1, 1, 1, 0, 0]

Split: val
Samples: 5373
Batches: 336
Images shape: (16, 3, 224, 224)
Labels shape: (16,)
Images dtype: torch.float32
Labels dtype: torch.int64
First batch labels: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

Split: test
Samples: 6716
Batches: 420
Images shape: (16, 3, 224, 224)
Labels shape: (16,)
Images dtype: torch.float32
Labels dtype: torch.int64
First batch labels: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

DataLoader checks: PASS
```
训练集、验证集和测试集分别对应的批次为[1344,336,420]

---
至此,输入数据准备完毕,我们回顾一下这一阶段的产物
|步骤|文件|作用|
|---|---|---|
|构建Dataset|`src/datasets.py`|定义了`MarrowBoneDataset`这一类|
|验证dataset的构建|`scripts/check_dataset.py`|验证每个dataset是否对应正确的样本数量|
|验证Dataloader|`scripts/check_dataloader.py`|验证所构建的Dataloader文件的批数|

## 07.ResNet18正式训练
在这一步我们将展开正式训练
主要分为以下几个步骤
1. 构建ResNet模型 
2. 单Batch训练 检查损失计算、反向传播和参数更新
3. 完整的Epoch训练 遍历Dataloader计算平均训练损失
4. 模型的验证和分类性能评价
5. 保存CheckPoint和日志,记录最佳模型参数
6. 完整训练的闭环验收

### 构建ResNet模型和前向传播验证
本轮产生两个文件
- `src/models.py` 定义了ResNet18的构建函数,要求同时支持随机初始化和ImageNet预训练两种模式
- `scripts/check_resnet18_mode.py` 从验证集读取一个真实的batch输入模型, 检查输出形状

定义ResNet18,导入ResNet18的权重和架构 
```python
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
# 修改定义默认的分类数为4
def build_resnet18(pretrained: bool = False, num_classes: int = 4) -> nn.Module: 
  # 仅在没有指定预训练参数的时候读取默认的ResNet18参数
  weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
  model = resnet18(weights = weights)
  # 定义分类层（全连接层）的分类数量为4,输出4个数值
  # 输入维度则用`model.fc.in_features`自动读取
  model.fc = nn.Linear(model.fc.in_features,num_classes)

  return model
```

---
使用验证集的一批数据进行前向传播,先使用随机初始化参数
预期形状变化会由输入数据的(16,3,224,224)到输出的(16,4)
`scripts/check_resnet18_mode.py`
```python
# 省略了模块或功能函数的导入
def main() -> None:
    # 随机种子
    torch.manual_seed(42)
    # 训练设备
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # dataset
    dataset = BoneMarrowDataset(
        split_csv=SPLIT_CSV,
        image_root=IMAGE_ROOT,
        split="val",
        transform=build_transform("val"),
    )
    # dataloader
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    # 提取第一批图片数据和标签
    images, labels = next(iter(loader))
    ### 这一步正式建立模型
    model = build_resnet18(pretrained=False, num_classes=NUM_CLASSES).to(device)
    # 切换到评估模式: 只执行前向传播
    model.eval() 
    # 输入图片
    with torch.inference_mode(): # 在此模式下关闭用于训练的梯度跟踪等开销
        # 计算各个分类的原始得分
        logits = model(images.to(device))
```
```Bash
python -m scripts.check_resnet18_mode
```
```text
Device: mps
Images: (16, 3, 224, 224)
Labels: (16,)
Model output (logits): (16, 4)
Logits dtype: torch.float32
ResNet18 model check: PASS
```
输出形状符合预期,为16个图片数据及其对应的四个分类的原始分数

### 执行单批次训练
本轮需要验证模型是否能完成其反向传播、损失计算以及参数更新的过程
- 反向传播: 检查是否产生有效梯度
- 损失计算: 输出损失值为非空
- 参数更新: 检查传播前后权重是否变化
本轮只检查首层`conv1`和全连接层`fc`的参数

使用训练模式
```python
model.train()
```
只增加检查脚本`scripts/check_train_step.py`,复用已经有的`src/models.py`,`scr/dataset.py`和`scr/image_transforms.py`

---
```python
from src.datasets import BoneMarrowDataset
from src.image_transfroms import build_transfrom
from src.models import build_resnet18
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_CSV = PROJECT_ROOT / "data/splits/focus4_split_seed42.csv"
IMAGE_ROOT = PROJECT_ROOT / "data/bone_marrow_cell_dataset"
BATCH_SIZE = 16
NUM_CLASSES = 4
LEARNING_RATE = 1e-4  # 设置学习率
```
对应训练模式
```python
split="train",
transform=build_transform("train"),
model.train()
```
指定损失函数和优化器
```python
# 交叉熵损失函数 直接接收logits,不需要softmax()
loss_fn = nn.CrossEntropyLoss()
# 设定学习率
optimizer = torch.optim.AdamW(
  model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
  )
```
保存全连接层和第一卷积层的权重副本
```python
    fc_before = model.fc.weight.detach().clone()
    conv_before = model.conv1.weight.detach().clone()

```
执行前向传播
```python
# backward()默认会将计算的梯度叠加到原有的梯度中
# 因此如果要多次执行,则需要每次先用zero_grad重制
# 再backward()叠加,来实现梯度更新
optimizer.zero_grad(set_to_none=True)
logits = model(images)
```
损失计算与反向传播
```python
loss = loss_fn(logit,labels)
# 反向传播计算模型参数的梯度
loss.backward()
```
更新模型参数
```python
optimizer.step()
```
到这里,已经完成了一次前向传播、损失计算、反向传播和参数更新

呼应到我们本轮目标
- 前向传播: 同前一步,检查输出形状
```python
assert logits.shape == (BATCH_SIZE, NUM_CLASSES)
```
- 损失计算: 检查是否正常计算损失
```python
assert torch.isfinite(loss).item(), "Loss is not finite"
```
- 反向传播: 检查层的梯度是否被计算出来
```python
assert model.fc.weight.grad is not None
assert model.conv1.weight.grad is not None
```
- 参数更新: 检查层的参数前后是否有变化
```python
# fc层的权重对应 512x4(分类) 的矩阵
fc_change = (model.fc.weight.detach() - fc_before).abs().max().item()
# conv1的权重对应(64,3,7,7) 的矩阵 - 64个卷积核,3个通道,7x7卷积核大小
conv_change = (model.conv1.weight.detach() - conv_before).abs().max().item()
assert fc_change > 0 and conv_change > 0, "Weights did not update"
```
---
执行检查
```Bash
python -m scripts.check_train_step
```
```text
Device: mps
Images: (16, 3, 224, 224)
Labels: (16,)
Logits: (16, 4)
Loss: 1.648437
FC gradient norm: 7.842435
Conv1 gradient norm: 8.024440
FC max weight change: 0.00010000
Conv1 max weight change: 0.00010000
Single-batch training check: PASS
```
---
这一步初步证明了梯度和权重更新的存在
在后续观察的多个batch和epoch的损失变化后
我们才能进一步评判模型的学习效率,从而调整学习率

### 执行完整的一个Epoch训练
一次Epoch表示模型完整地遍历一次训练集
本轮正式执行完整的训练
`src/engine.py`定义`train_one_epoch()`也就是遍历训练集进行正向传播、反向传播、损失计算以及参数更新
`scripts/check_train_epoch.py`完成调用和结果检查

---
定义`train_one_epoch()`
```python
def train_one_epoch(
    model, 
    loader,
    loss_fn,
    optimizer,
    device: torch.device,
    log_interval: int = 100,
) -> dict: # 定义返回字典形式的训练统计信息
```
定义需要统计的值
```python
total_loss = 0.0
total_samples = 0
total_batches = len(loader)
processed_batches = 0
```
核心的遍历函数
```python
# enumerate 为loader中的每个批次从1开始建立索引
for batch_index,(images, labels) in enumerate(loader, start = 1):
  images = images.to(device)
  labels = labels.to(device)

  optimizer.zero_grad(set_to_none = True)
  logits = model(images)
  loss = loss_fn(logits, labels)
  loss.backward()
  optimizer.step()
```
统计当前遍历批次的信息:包括样本数量,损失计算
```Python
# 当前批次的batch_size
batch_size = labels.size(0)
# 累加计算到已训练批次的总损失中,`.item()`转化成标量进行计算
total_loss += loss.item() * batch_size
# 累加计算到已训练批次的样本数中
total_samples += batch_size
# 总遍历的批次数
processed_batches += 1
```
计算平均损失函数
```python
mean_so_far = total_loss/total_samples
```
返回训练信息
```python
return {
  "mean_loss": total_loss/ total_samples,
  "samples" : total_samples,
  "batches" : processed_batches,
}
```
---
定义好了遍历训练函数之后,我们创建一个执行脚本`scripts/check_train_epoch.py`

导入在`engine`中定义的遍历函数`train_one_epoch`以及其他必要函数
```python
from src.datasets import BoneMarrowDataset
from src.engine import train_one_epoch
from src.image_transforms import build_transform
from src.models import build_resnet18
BATCH_SIZE = 16
NUM_CLASSES = 4
LEARNING_RATE = 1e-4 
EXPECTED_TRAIN_SAMPLES = 21489
```
构建训练集的dataset->dataloader
```python
    dataset = BoneMarrowDataset(
        split_csv=SPLIT_CSV,
        image_root=IMAGE_ROOT,
        split="train",
        transform=build_transform("train"),
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=False, # 是否保留最后一个不完整的Batch
    )
```
模型,损失函数和优化器的定义
```python
 model = build_resnet18(pretrained=False, num_classes=NUM_CLASSES).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
```
执行完整Epoch训练，以词典形式返回
```python
    result = train_one_epoch(
        model=model,
        loader=loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        log_interval=100,
    )
```
最后检查最终的样本数量和批次数量是否正确
```python
assert result["samples"] == len(dataset), "Not all train samples were processed"
assert result["batches"] == len(loader), "Unexpected batch count"
```
执行训练,较大且长的输出可以保存在指定路径的日志中,包含错误输出
```Bash
python -m scripts.check_train_epoch > outputs/reports/check_train_one_epoch_result.log 2>&1
```
可以用`tail -f`追踪输出
```bash
tail -f outputs/reports/check_train_one_epoch_result.log
```
```text
Device: mps
Train samples: 21489
Train batches: 1344
Epochs: 1
Model initialization: random (no pretrained weights)
Batch    1/1344 | batch_loss=1.418370 | running_mean_loss=1.418370
Batch  100/1344 | batch_loss=1.139224 | running_mean_loss=1.165951
Batch  200/1344 | batch_loss=0.899768 | running_mean_loss=1.059013
Batch  300/1344 | batch_loss=0.653197 | running_mean_loss=1.004749
Batch  400/1344 | batch_loss=0.753432 | running_mean_loss=0.972011
Batch  500/1344 | batch_loss=0.492476 | running_mean_loss=0.941022
Batch  600/1344 | batch_loss=0.705722 | running_mean_loss=0.914972
Batch  700/1344 | batch_loss=0.860235 | running_mean_loss=0.892916
Batch  800/1344 | batch_loss=0.606553 | running_mean_loss=0.874550
Batch  900/1344 | batch_loss=1.003098 | running_mean_loss=0.859959
Batch 1000/1344 | batch_loss=0.758607 | running_mean_loss=0.848275
Batch 1100/1344 | batch_loss=0.561570 | running_mean_loss=0.834296
Batch 1200/1344 | batch_loss=0.456474 | running_mean_loss=0.824305
Batch 1300/1344 | batch_loss=0.583173 | running_mean_loss=0.817031
Batch 1344/1344 | batch_loss=1.587804 | running_mean_loss=0.811995

========== ONE-EPOCH TRAINING RESULT ==========
Samples processed: 21489
Batches processed: 1344
Mean training loss: 0.811995
One-epoch training check: PASS
```
---
至此我们完成了一次完整的Epoch训练
本轮产生的文件：
```text
 create mode 100644 week02/bone_marrow_tl/outputs/reports/check_train_one_epoch_result.log
 create mode 100644 week02/bone_marrow_tl/scripts/check_resnet18_mode.py
 create mode 100644 week02/bone_marrow_tl/scripts/check_train_epoch.py
 create mode 100644 week02/bone_marrow_tl/scripts/check_train_step.py
 create mode 100644 week02/bone_marrow_tl/src/engine.py
 create mode 100644 week02/bone_marrow_tl/src/models.p
```
|操作|文件|作用|
|---|---|---|
|构建ResNet模型和前向传播验证|`models.py`|定义了ResNet18的构建函数|
|构建ResNet模型和前向传播验证|`/scripts/check_resnet18_mode.py`|检查前向传播是否正常|
|执行单批次训练|`/scripts/check_train_step.py`|检查训练模式是否正常运行|
|执行一次完整的Epoch训练|`/src/engine.py`|定义了函数`train_one_epoch()`|
|执行一次完整的Epoch训练|`/scripts/check_train_epoch.py`|执行一次完整的Epoch训练,检查平均损失,训练样本数和批次数|
|执行一次完整的Epoch训练|`/outputs/reports/check_train_one_epoch_result.log`|`check_train_epoch.py`的日志文件,输出平均损失,训练样本数和批次数|



## 08.模型验证和分类性能评价
上一阶段的`check_train_epoch.py`实际上没有保存训练后的模型
本轮继续使用随机初始化ResNet18检查评估模式能否正常运行
本轮将输出验证集的准确率等性能指标

在本轮操作中,我们向`src/engine.py`中更新`validate_one_epoch()`该函数负责遍历验证集、收集预测结果和计算评价验证集损失

新增了`src/evaluator.py`:定义`classification_metrics()`:计算Acc、MacroF1和各类别的Precision,Recall,F1. 

新增了`scripts/check_validation.py`:使用固定验证集对评估流程进行验收

----
### 定义性能评估函数
在`evaluator.py`中定义计算操作`clasfication_metrics()`
接收两个列表,分别是真实标签和预测结果的标签列表
```python
def classification_metrics(y_true: list[int], y_pred: list[int]) -> dict:
```
核心的计算操作是用到`sklearn.metrics`模块的`precision_recall_fscore_support`函数
```python
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        # 指定评价类别和返回顺序,返回的support表示每个类别的真实样本数
        labels=list(range(len(CLASS_NAMES))),
        # 分别计算每个类别的指标
        average=None,
        # 当分母为0无法定义时对应指标设为0
        zero_division=0,
    )
```
返回 `precision, recall, f_score, true_sum` 四个指标
函数返回总准确率,平均macro_f,和嵌套的每个分类的信息
```python
 per_class = {}
    for index, class_name in enumerate(CLASS_NAMES):
        per_class[class_name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1.mean()),
        "per_class": per_class,
    }
```
### 新增验证批次的操作
这里会用到刚刚定义的`classification_metrics()`
在`src/engine.py`中新增 `validate_one_epoch()`操作
```python
def validate_one_epoch(
    model,
    loader,
    loss_fn,
    device: torch.device,
    log_interval: int = 100,
) -> dict:
```
输出为字典,除了训练时输出的三个参数,验证的步骤还新增一个分类指标"metrics"
```python
return {
        "mean_loss": total_loss / total_samples,
        "samples": total_samples,
        "batches": processed_batches,
        "metrics": classification_metrics(true_labels, predicted_labels),
    }
```
相比于训练过程,验证的过程只包括前向传播和损失计算,没有后续的反向传播和梯度更新
```python
images = images.to(device)
labels = labels.to(device)
logits = model(images)
loss = loss_fn(logits, labels)
```
关于"metric"的计算
新增统计信息
```python
true_labels = []
predicted_labels = []

```
收集预测分类结果,对比真实分类
```python
# 获取每行最大值的列索引,同时对应了预测类别的下标
predictions = logits.argmax(dim=1)
true_labels.extend(labels.cpu().tolist())
predicted_labels.extend(predictions.cpu().tolist())
```
多返回一个性能指标`metrics`
```python
metrics = classification_metrics(true_labels,predicted_labels)
```
---
验收验证操作
`scripts/check_validation.py`
导入相关模块
```python
from src.datasets import BoneMarrowDataset
from src.engine import validate_one_epoch
from src.evaluator import CLASS_NAMES
from src.image_transforms import build_transform
from src.models import build_resnet18
```
执行前向传播（代码略）
计算验证指标
```python
    result = validate_one_epoch(model, loader, loss_fn, device, log_interval=100)
```
```bash
python -m scripts.check_validation
```
```text
========== VALIDATION CHECK RESULT ==========
Samples processed: 5373
Batches processed: 336
Mean validation loss: 1.405915
Accuracy: 0.357156
Macro F1: 0.131583

Class  Precision  Recall     F1     Support
BLA    0.0000    0.0000    0.0000    1916
PMO    0.3572    1.0000    0.5263    1919
MYB    0.0000    0.0000    0.0000    1049
MMZ    0.0000    0.0000    0.0000    489

Model weights unchanged: PASS
BatchNorm running mean unchanged: PASS
Validation checks: PASS
Note: these metrics come from an UNTRAINED model; not a research result.
```
本次使用的参数是完全随机的,将所有的图片都识别成了PMO
---
|操作|文件|作用|
|定义性能评估函数|`engine.py`|更新了`validate_one_epoch()`操作,负责执行验证循环|
|定义性能评估函数|`evaluator.py`|定义了`classification_metrics()`即指标的计算方式,负责计算分类指标|
|验收验证操作|`check_validation.py`|检查验证流程是否正确|

## 09. Check_point和训练日志的保存
这一阶段我们需要重点解决的问题
- 如何保存模型权重`model.state_dict()`
- 如何保存优化器状态`optimizer.state_dict()`
- 如何记录Epoch,验证Loss 和 Macro F1 等信息
- 如何从 Checkpoint **恢复模型** 
- 如何按照验证集的Macro F1选择和保留最佳模型

本轮新增的文件:
- `src/checkpointing.py`:定义了`save_training_checkpoint()`和`load_training_checkpoint()`,实现保存与恢复模型、优化器和训练元信息
- `src/training_log.py`: 将训练记录追加到日志文件
- `scripts/check_checkpoint_logging.py`: 执行一次完整的训练、测试保存、重新加载、状态比较和日志读取

### 定义checkpoint的保存函数
在`src/checkpointing.py`中
定义了本轮checkpoint结构如下
```python
def save_training_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    *,
    epoch_completed: int,
    global_step: int,
    best_val_macro_f1: float | None,
    run_config: dict,
) -> None:
  checkpoint = {
      # 版本号
      "format_version": 1,
      # 已经完成的epoch
      "epoch_completed": epoch_completed,
      # 累计的更新次数
      "global_step": global_step,
      # 当前记录的最佳验证 Macro F1
      "best_val_macro_f1": best_val_macro_f1,
      # 模型架构、学习率、Batch Size、随机种子等参数配置
      "run_config": run_config,
      # 记录模型的参数
      "model_state_dict": model.state_dict(),
      # 优化器 AdamW的历史优化状态
      "optimizer_state_dict": optimizer.state_dict(),
  }
```
核心的保存操作
```python
# torch.save将tensor结构数据序列化保存
torch.save(checkpoint, temporary_path)
# 采用先保存临时文件后再覆盖的方法
os.replace(temporary_path, path)
```
### 定义checkpoint的读取函数
相应的也要定义读取函数,输出dict记录
```python
def load_training_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
) -> dict:
```
核心的参数读取操作
```python
checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)

model.load_state_dict(checkpoint["model_state_dict"], strict=True)
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

```
返回记录了读取结果的字典
```python
  return {
          "epoch_completed": int(checkpoint["epoch_completed"]),
          "global_step": int(checkpoint["global_step"]),
          "best_val_macro_f1": checkpoint["best_val_macro_f1"],
          "run_config": checkpoint["run_config"],
      }
```
### 定义训练日志保存函数
在`src/training_log.py`中定义`append_json`
```python
import json
from pathlib import Path
def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    # 注意设置是"a"-追加模式
    with path.open("a", encoding="utf-8") as file:
        json.dump(
            record,
            file,
            ensure_ascii=False,
            allow_nan=False,
        )
        file.write("\n")
```

### checkpoint保存检查
`scripts/check_checkpoint_logging.py`
这份脚本执行的任务
- 读取一个批次进行训练,保存配置信息
- 新建另一个ResNet和AdamW并加载Checkpoint
- 比较保存前和恢复后的模型和优化器状态
- 本轮结果写入JSONL并重新读取确认

#### 读取一个批次进行训练并保存配置信息

```python
logits = model(images)
loss = loss_fn(logits, labels)
loss.backward()
optimizer.step()
```
保存checkpoint
```python
    save_training_checkpoint(
        CHECKPOINT_PATH,
        model,
        optimizer,
        epoch_completed=0,
        global_step=1,
        best_val_macro_f1=None,
        run_config={
            "purpose": "stage03_smoke_test_only",
            "model": "resnet18",
            "pretrained": False,
            "num_classes": NUM_CLASSES,
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "split_csv": "data/splits/focus4_split_seed42.csv",
            "random_seed": 42,
        },
    )
```
#### 新建ResNet和AdamW并加载Checkpoint
```python
restored_model = build_resnet18(pretrained=False, num_classes=NUM_CLASSES).to(device)
restored_optimizer = torch.optim.AdamW(
restored_model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
metadata = load_training_checkpoint(CHECKPOINT_PATH, restored_model, restored_optimizer)
```
提取保存和重加载的模型参数
```python
saved_model_state = model.state_dict()
loaded_model_state = restored_model.state_dict()
```
#### 记录训练日志
```python
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event": "checkpoint_smoke_test",
        "epoch_completed": 0,
        "global_step": 1,
        "batch_loss": batch_loss,
        "learning_rate": LEARNING_RATE,
        "checkpoint": "outputs/checkpoints/stage03_smoke_last.pt",
        "model_restored_equal": True,
        "optimizer_restored_equal": True,
    }
    append_jsonl(LOG_PATH, record)
```
读取确认
```python
    with LOG_PATH.open("r", encoding="utf-8") as file:
        last_record = json.loads(list(file)[-1])
    assert last_record == record # 读取最后一次append的记录,应与当前轮次一致
    assert math.isfinite(last_record["batch_loss"])
```
----
```bash
python -m scripts.check_checkpoint_logging
```
```text
Device: mps
Training batches executed: 1 (smoke test only)
Single-batch loss: 1.418370
Checkpoint: outputs/checkpoints/stage03_smoke_last.pt
Log: outputs/reports/stage03_checkpoint_smoke.jsonl
Epochs completed: 0
```
|过程|文件|描述|
|---|---|---|
|定义checkpoint的保存函数|`checkpointing.py`|定义checkpoint的保存函数|
|定义checkpoint的保存函数|`training_log.py`|定义训练日志的保存方式|
|定义checkpoint的读取函数|`check_checkpoint_logging.py`|验证checkpoint和日志是否正确保存和加载|
|checkpoint保存检查|`stage03_checkpoint_smoke.pt`|保存了checkpoint信息供`torch.load()`读取|
|checkpoint保存检查|`stage03_checkpoint_smoke.jsonl`|保存的训练日志|
## 10. 模型的运行和验证串联
目前我们所做的一切,都只是单独地执行了每个阶段流程
在实际工作中,模型的训练和验证是放到一起执行的,使训练得到的参数可以复用验证
并且在训练完成后,我们能够找到最佳的权重参数并复用,以便后续验证的展开
在这一节内容中,我们正式将 **已有的模块串联起来** 进行完整的建模
在实际工作中,我们会创建一个独立于src的正式的训练入口`train.py`
工作目录如下:
```text
bone_marrow_tl/
├── src/
│   ├── models.py
│   ├── engine.py
│   ├── evaluator.py
│   ├── checkpointing.py
│   └── training_log.py
│
├── scripts/
│   └── check_training_loop.py
│
├── train.py                 # 最终训练入口
│
└── outputs/
    ├── checkpoints/
    │   ├── last.pt # 记录训练结束时的训练状态
    │   └── best.pt # 记录最佳模型参数
    └── metrics/
        └── train_history.jsonl # 记录训练日志
```
本轮新增文件:`scripts/check_train_validate.py`
该脚本实现的任务是:
- 创建并初始化ResNet18
- 完整训练一个Epoch
- 输出训练结果
- 检查训练前后的权重变化


```python
# 计算和路径处理模块
import math
from pathlib import Path
# torch相关模块
import torch
from torch import nn
from torch.utils.data import DataLoader
# 先前定义的dataset,数据预处理,训练/验证操作,性能评估以及网络构建方法
from src.datasets import BoneMarrowDataset
from src.engine import train_one_epoch, validate_one_epoch
from src.evaluator import CLASS_NAMES
from src.image_transforms import build_transform
from src.models import build_resnet18
```

### 构建ResNet18
```python
model = build_resnet18(pretrained=False, num_classes=NUM_CLASSES).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
```
记录训练前参数存档
```python
fc_before_train = model.fc.weight.detach().clone()
```

### 完整训练一个Epoch

```python
    train_result = train_one_epoch(
        model=model,
        loader=train_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        log_interval=100,
    )
```
记录训练后参数
```python
fc_before_val = model.fc.weight.detach().clone()
bn_mean_before_val = model.bn1.running_mean.detach().clone()
```
执行一个Epoch的验证
```python
val_result = validate_one_epoch(
  model=model,
  loader=val_loader,
  loss_fn=loss_fn,
  device=device,
  log_interval=100,
    )
```
输出模型性能指标
```python
metrics = val_result["metrics"]
or class_name in CLASS_NAMES:
  values = metrics["per_class"][class_name]
  print(
    f"{class_name:4}   {values['precision']:.4f}    "
    f"{values['recall']:.4f}    {values['f1']:.4f}    "
    f"{values['support']}"
        )
```

```bash
python -u -m scripts.check_train_validate
```
```text

========== VALIDATE: SAME MODEL ==========
Val batch   1/336 | running_mean_loss=0.560822
Val batch 100/336 | running_mean_loss=0.296864
Val batch 200/336 | running_mean_loss=0.564464
Val batch 300/336 | running_mean_loss=0.633837
Val batch 336/336 | running_mean_loss=0.645464

========== ONE-EPOCH TRAIN + VALIDATION RESULT ==========
Training samples: 21489
Training batches: 1344
Validation samples: 5373
Validation batches: 336
Train mean loss: 0.811995
Validation mean loss: 0.645464
Validation accuracy: 0.738693
Validation macro F1: 0.687963

Class  Precision  Recall     F1     Support
BLA    0.8079    0.9134    0.8574    1916
PMO    0.8060    0.6712    0.7324    1919
MYB    0.5690    0.6482    0.6061    1049
MMZ    0.6063    0.5133    0.5559    489

FC weights updated during train: PASS
FC weights unchanged during val: PASS
BatchNorm running mean unchanged during val: PASS
One-epoch train + validation check: PASS
Note: engineering run only; no test set or checkpoint used.
```
### 尝试连续多个Epoch训练和验证
本轮开始引用多个Epoch(3个)训练

|参数|	设置|
|---|---|
|模型|	ResNet18，随机初始化|
|Epoch 数|	3|
|Batch Size|	16|
|Optimizer|	AdamW|
|Learning Rate|	0.0001|
|Weight Decay|	0|
本轮依然暂未保存checkpoint
`scripts/check_multi_epoch.py`

记录更新历史和次数
```python
history: list[dict] = []
global_step = 0
```
核心循环训练
```python
for epoch in range(1, NUM_EPOCHS + 1):
  print(f"\n========== EPOCH {epoch}/{NUM_EPOCHS}: TRAIN ==========", flush=True)
  # 训练前/上一轮的全连接层参数
  fc_before_train = model.fc.weight.detach().clone()
  train_result = train_one_epoch(
    model=model,
    loader=train_loader,
    loss_fn=loss_fn,
    optimizer=optimizer,
    device=device,
    log_interval=LOG_INTERVAL,
    )
  # 模型总更新次数
  global_step += train_result["batches"]
  # 优化器更新次数
  fc_optimizer_step = int(optimizer.state[model.fc.weight]["step"].item())
```
模型效能提取和计算
```python
  val_result = validate_one_epoch(
    model=model,
    loader=val_loader,
    loss_fn=loss_fn,
    device=device,
    log_interval=LOG_INTERVAL,
  )
metrics = val_result["metrics"]
```
本轮将pmo的预测能力作为模型评估指标
```python
    pmo = metrics["per_class"]["PMO"]
    row = {
      "epoch": epoch,
      "global_step": global_step,
      "train_loss": train_result["mean_loss"],
      "val_loss": val_result["mean_loss"],
      "val_accuracy": metrics["accuracy"],
      "val_macro_f1": metrics["macro_f1"],
      "pmo_precision": pmo["precision"],
      "pmo_recall": pmo["recall"],
      "pmo_f1": pmo["f1"],
      }
    history.append(row)
    best_row = max(history, key=lambda item: item["val_macro_f1"])
```
```bash
python -u -m scripts.check_multi_epoch 2>&1 | tee outputs/reports/check_multi_epoch.log
```
```text
Epoch 3 complete | global_step=4032
Train Loss=0.586622 | Val Loss=0.573934 | Val Acc=0.763819 | Macro F1=0.717559
PMO: Precision=0.806620 | Recall=0.723814 | F1=0.762977
Train updates + unchanged validation state: PASS

========== THREE-EPOCH SUMMARY ==========
Epoch  Steps  Train Loss  Val Loss   Val Acc   Macro F1   PMO F1
    1   1344    0.811995  0.645464  0.738693   0.687963  0.732442
    2   2688    0.646480  0.609252  0.748930   0.698338  0.763934
    3   4032    0.586622  0.573934  0.763819   0.717559  0.762977
Highest observed validation Macro F1: epoch 3 (0.717559; NOT saved to disk)

Last-epoch per-class validation metrics:
Class  Precision  Recall     F1     Support
BLA    0.7781    0.9661    0.8619    1916
PMO    0.8066    0.7238    0.7630    1919
MYB    0.7077    0.5148    0.5960    1049
MMZ    0.6365    0.6626    0.6493    489

Multi-epoch training and validation check: PASS
Note: engineering run only; no test set, checkpoint, or JSONL log used.
```
可见到损失持续下降,说明模型有持续学习的迹象,暂未出现明显的验证损失恶化
我们用 Validation Macro F1 作为最佳 Checkpoint 的选择指标，而 PMO F1 作为研究重点指标。
当前的第3Epoch训练结果具有目前最佳的Macro F1,MMZ F1 已达到 0.6493，但 MYB F1 仍为 0.5960,模型依然有优化空间
### 保存Macro F1最高的函数并记录训练/验证日志
`scripts/check_check_training_persistence.py`
在循环训练的基础上新增最佳模型的判断保存以及日志记录
```python
    is_best = best_val_macro_f1 is None or macro_f1 > best_val_macro_f1
    if is_best:
      best_val_macro_f1 = macro_f1
      best_epoch = epoch
```
```python
        if is_best:
            save_training_checkpoint(
                BEST_PATH, model, optimizer,
                epoch_completed=epoch, global_step=global_step,
                best_val_macro_f1=best_val_macro_f1, run_config=run_config,
            )
        save_training_checkpoint(
            LAST_PATH, model, optimizer,
            epoch_completed=epoch, global_step=global_step,
            best_val_macro_f1=best_val_macro_f1, run_config=run_config,
        )
        append_jsonl(LOG_PATH, row)
        history.append(row)
```
保存日志
```python
 with LOG_PATH.open("r", encoding="utf-8") as file:
        logged_rows = [json.loads(line) for line in file if line.strip()]
```
```bash
python -u -m scripts.check_training_persistence
```
```text
========== PERSISTENCE SUMMARY ==========
Epoch 1: step=1344 train=0.811995 val=0.645464 macro_f1=0.687963 pmo_f1=0.732442 is_best=True
Epoch 2: step=2688 train=0.646480 val=0.609252 macro_f1=0.698338 pmo_f1=0.763934 is_best=True
Epoch 3: step=4032 train=0.586622 val=0.573934 macro_f1=0.717559 pmo_f1=0.762977 is_best=True
Best epoch: 3 (val Macro F1=0.717559)
Last checkpoint: outputs/checkpoints/stage03_loop_last.pt
Best checkpoint: outputs/checkpoints/stage03_loop_best.pt
JSONL: outputs/metrics/stage03_loop_history.jsonl
JSONL readback: PASS
Checkpoint metadata: PASS
Stage 03-05B-3: PASS
Engineering run only; no test set or formal E0/E1 comparison.
```

### 验证断点与恢复训练
这一轮将尝试从`last.py`恢复优化器的状态并继续训练,实现可恢复、可复现的训练闭环
`scripts/check_resume_training.py`
导入读取操作
```python
from src.checkpointing import load_training_checkpoint, save_training_checkpoint
```
读入日志
```python
def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
original_history = read_jsonl(SOURCE_LOG)
```
读入最佳参数和对应的性能指标
```python
source_best = torch.load(SOURCE_BEST, map_location="cpu", weights_only=True)
previous_best = float(source_best["best_val_macro_f1"])
previous_best_epoch = int(source_best["epoch_completed"])
```
统计信息的更新
```python
metadata = load_training_checkpoint(SOURCE_LAST, model, optimizer)
completed_epoch = metadata["epoch_completed"]
global_step = metadata["global_step"]
saved_config = metadata["run_config"]
```
执行训练（训练核心代码略）
```python
# 更新开始的批次信息
start_epoch = completed_epoch + 1
```
保留最佳性能模型
```python
 is_best = macro_f1 > previous_best
    updated_best = macro_f1 if is_best else previous_best
    best_epoch = start_epoch if is_best else previous_best_epoch
```
```bash
python -u -m scripts.check_resume_training 2>&1 | tee outputs/reports/check_resume_training.log
```
```text
========== RESUME EPOCH 4: TRAIN ==========
Batch    1/1344 | batch_loss=0.994213 | running_mean_loss=0.994213
Batch  200/1344 | batch_loss=0.547783 | running_mean_loss=0.556510
Batch  400/1344 | batch_loss=0.281737 | running_mean_loss=0.553043
Batch  600/1344 | batch_loss=0.316941 | running_mean_loss=0.553497
Batch  800/1344 | batch_loss=0.339227 | running_mean_loss=0.547585
Batch 1000/1344 | batch_loss=0.466283 | running_mean_loss=0.547907
Batch 1200/1344 | batch_loss=0.317050 | running_mean_loss=0.544826
Batch 1344/1344 | batch_loss=1.402362 | running_mean_loss=0.543536

========== RESUME EPOCH 4: VALIDATE ==========
Val batch   1/336 | running_mean_loss=0.368764
Val batch 200/336 | running_mean_loss=0.467668
Val batch 336/336 | running_mean_loss=0.508925

========== RESUME TRAINING SUMMARY ==========
Resumed from epoch: 3
Completed epoch: 4
Global step: 4032 -> 5376
AdamW FC step: 4032 -> 5376
Train loss: 0.543536
Validation loss: 0.508925
Validation accuracy: 0.799553
Validation Macro F1: 0.756586
PMO: Precision=0.827796 | Recall=0.779052 | F1=0.802685
Best epoch so far: 4 (Macro F1=0.756586)
Epoch 4 improved best: True
New last: outputs/checkpoints/stage03_resume_last.pt
New best: outputs/checkpoints/stage03_resume_best.pt
New JSONL: outputs/metrics/stage03_resume_history.jsonl (4 rows)
Original stage03_loop_* files: UNCHANGED
Resume training, checkpoints, and JSONL: PASS
Reminder: exact uninterrupted-run equivalence is not claimed (RNG not saved).
```
至此,我们完成了断点与恢复训练
|步骤|文件|作用|
|---|`scripts/check_train_validate.py`|单Epoch训练验证串联|
|---|`scripts/check_multi_epoch.py`|多Epoch训练验证串联|
|---|`scripts/check_training_persistence.py`|断点恢复训练|
|---|`outputs/metrics/stage03_loop_history.jsonl`|多Epoch训练验证指标记录|
|---|`outputs/metrics/stage03_resume_history.jsonl`|断点恢复训练指标记录|
|---|`outputs/reports/check_resume_training.log`|断点恢复训练训练和验证日志|


## 11.完整的训练闭环 - `train.py`的搭建
在这一步我们正式进行大量Epoch的训练,并将之前所做的所有步骤串联起来,一次运行就能够完成
- 初始化模型和训练配置
- 多Epoch训练和验证
- 记录训练集损失、验证值、Macro F1和PMO F1
- 保存最佳模型和训练日志

### 11.1.导入基础模块
```python
import argparse
import hashlib
import json
import math
import platform
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
# pytroch架构相关模块
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
# 自定义模块和操作
from src.checkpointing import save_training_checkpoint
from src.datasets import BoneMarrowDataset
from src.engine import train_one_epoch, validate_one_epoch
from src.evaluator import CLASS_NAMES
from src.image_transforms import (
    IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, build_transform,
)
from src.models import build_resnet18
from src.training_log import append_jsonl
```

### 11.2.设定路径和参数信息
```python
PROJECT_ROOT = Path(__file__).resolve().parent
SPLIT_CSV = PROJECT_ROOT / "data/splits/focus4_split_seed42.csv"
IMAGE_ROOT = PROJECT_ROOT / "data/bone_marrow_cell_dataset"
EXPECTED_TRAIN_SAMPLES = 21_489
EXPECTED_VAL_SAMPLES = 5_373
```

### 11.3.设置参数接口
```python
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a four-class ResNet18; select best epoch using validation Macro F1."
    )
    parser.add_argument("--run-name", default="stage03_full_scratch_seed42")
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5,
                        help="Stop after this many consecutive epochs without a new best val Macro F1.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=200)
    parser.add_argument("--pretrained", action="store_true",
                        help="Use ImageNet weights. Do not use for Stage 03 scratch run.")
    args = parser.parse_args()
```
其中,参数`--patience`耐心值,是训练终止条件,表示训练过多少轮没有出现最佳参数后停止训练。
### 11.4.统一随机种子
```python
def seed_everything(seed: int) -> None:
    random.seed(seed)
    # 取最大值的模确保种子在有效范围
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
```
### 11.5.记录读取文件的哈希编码
本次训练按照`data/splits/focus4_split_seed42.csv`所记录的子集划分,为确保可复现性,我们在后续记录实验配置时要记录其完整的哈希编码
```python
def sha256_file(path: Path) -> str:
    sha256 = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)
    return sha256.hexdigest()
# 在保存实验配置时记录:
"split_csv": str(SPLIT_CSV.relative_to(PROJECT_ROOT)),
"split_csv_sha256": sha256_file(SPLIT_CSV),

```
### 11.6.构建主函数
```python
def main() -> None:
```
#### 11.6.1 传入参数 路径、随机种子和训练设备等信息
```python
args = parse_args()
run_dir = PROJECT_ROOT / "outputs" / "runs" / args.run_name
best_path = run_dir / "best.pt"
last_path = run_dir / "last.pt"
history_path = run_dir / "history.jsonl"
config_path = run_dir / "config.json"
seed_everything(args.seed)
# 额外设定Dataloader洗牌的随机种子
train_generator = torch.Generator().manual_seed(args.seed)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
```

#### 11.6.2 构建Dataset
```python
    train_dataset = BoneMarrowDataset(
        split_csv=SPLIT_CSV, image_root=IMAGE_ROOT,
        split="train", transform=build_transform("train"),
    )
    val_dataset = BoneMarrowDataset(
        split_csv=SPLIT_CSV, image_root=IMAGE_ROOT,
        split="val", transform=build_transform("val"),
    )
```

#### 11.6.3 构建Dataloader
```python
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, drop_last=False, pin_memory=False,
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, drop_last=False, pin_memory=False,
    )
```

#### 11.6.4 构建模型、损失函数和优化器
```python
    model = build_resnet18(
        pretrained=args.pretrained, num_classes=len(CLASS_NAMES)
    ).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
```

#### 11.6.5 记录运行配置
```python
    run_config = {
        "purpose": "stage03_full_training_engineering_run",
        "run_name": args.run_name,
        "model": "resnet18",
        "pretrained": args.pretrained,
        "pretrained_weights": "IMAGENET1K_V1" if args.pretrained else None,
        "num_classes": len(CLASS_NAMES),
        "class_names": list(CLASS_NAMES),
        "optimizer": "AdamW",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "train_batches": len(train_loader),
        "val_batches": len(val_loader),
        "num_workers": 0,
        "drop_last": False,
        "pin_memory": False,
        "image_size": list(IMAGE_SIZE),
        "normalization_mean": list(IMAGENET_MEAN),
        "normalization_std": list(IMAGENET_STD),
        "train_augmentation": "random_horizontal_flip_p0.5+random_vertical_flip_p0.5",
        "max_epochs": args.max_epochs,
        "early_stopping_patience": args.patience,
        "best_checkpoint_rule": "strictly_higher_validation_macro_f1",
        "random_seed": args.seed,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "split_csv": str(SPLIT_CSV.relative_to(PROJECT_ROOT)),
        "split_csv_sha256": sha256_file(SPLIT_CSV),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "python_version": platform.python_version(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_set_used": False,
    }
```
保存配置信息
```python
    run_dir.mkdir(parents=True, exist_ok=False)
    config_path.write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
```

#### 11.6.6 记录迭代情况
```python
    global_step = 0
    best_val_macro_f1: float | None = None
    best_epoch: int | None = None
    epochs_without_improvement = 0
    end_reason = "max_epochs_reached"
    final_epoch = 0
```
#### 11.6.7 执行多批次训练
```python
for epoch in range(1, args.max_epochs +1):
  # 记录开始时间
  start_time = time.perf_counter()
  train_result = train_one_epoch(
    model,
    train_loader,
    loss_fn,
    optimizer,
    device,
    log_interval = args.log_interval,
  )
# 记录迭代次数
global_step += train_result["batches"]
```

#### 11.6.8 执行多批次验证
```python
val_result = validate_one_epoch(
  model,
  val_loader,
  loss_fn,
  device,
  log_interval = args.log_interval,
)
# 记录当前轮次性能指标
metrics = val_result["metrics"]
macroo_f1 = float(metrics["macro_f1"])
pmo = metrics["per_class"]["PMO"]
```

#### 11.6.9 更新最优模型参数记录
```python
is_best = best_val_macro_f1 is None or macro_f1 > best_val_macro_f1
if is_best:
  best_val_macro_f1 = macro_f1
  best_epoch = epoch
  # 更新了重制未更新轮次
  epochs_without_improvement = 0
else:
  # 本轮未更新,未更新轮次 + 1
  epochs_without_improvement += 1
```

#### 11.6.10 记录运行日志
```python
# 记录完成训练+ 验证的用时
epoch_seconds = time.perf_counter() - start_time
row = {
  "event": "epoch_end",
  "epoch": epoch,
  "global_step": global_step,
  "train_loss": float(train_result["mean_loss"]),
  "val_loss": float(val_result["mean_loss"]),
  "val_accuracy": float(metrics["accuracy"]),
  "val_macro_f1": macro_f1,
  "val_per_class": metrics["per_class"],
  "pmo_precision": float(pmo["precision"]),
  "pmo_recall": float(pmo["recall"]),
  "pmo_f1": float(pmo["f1"]),
  "is_best": is_best,
  "best_epoch_so_far": best_epoch,
  "epochs_without_improvement": epochs_without_improvement,
  "epoch_seconds": round(epoch_seconds, 2),
  "learning_rate": float(optimizer.param_groups[0]["lr"]),
  }
append_jsonl(history_path, row)
final_epoch = epoch
```

#### 11.6.11 保存checkpoint
```python
# 如果本轮结果为最佳则更新信息
if is_best:
  save_training_checkpoint(
    best_path, model, optimizer,
    epoch_completed=epoch,
    global_step=global_step,
    best_val_macro_f1=best_val_macro_f1, run_config=run_config,
  )
save_training_checkpoint(
  last_path, model, optimizer,
  epoch_completed=epoch,
  global_step=global_step,
  best_val_macro_f1=best_val_macro_f1, run_config=run_config,
  )
```

#### 11.6.12 设定训练提前结束条件
```python
if epochs_without_improvement >= args.patience:
  end_reason = "early_stopping"
  print(
  f"Early stopping: no new best val Macro F1 for "
  f"{args.patience} consecutive epochs.",
  flush=True,
  )
  break
```
#### 11.7 主函数运行收束
```python
if __name__ == "__main__":
  main()
```
---
执行训练

```bash
python -u train.py \
  --run-name stage03_full_scratch_seed42 \
  --max-epochs 30 \
  --patience 5 \
  2>&1 | tee outputs/reports/stage03_full_scratch_seed42_console.log
```
```text
========== FULL TRAINING SUMMARY ==========
Completed epochs: 18
Stop reason: early_stopping
Best epoch: 13
Best validation Macro F1: 0.798221
Last global step: 24192
Best checkpoint: outputs/runs/stage03_full_scratch_seed42/best.pt
Last checkpoint: outputs/runs/stage03_full_scratch_seed42/last.pt
JSONL: outputs/runs/stage03_full_scratch_seed42/history.jsonl (18 rows)
Training/validation/checkpoint/log checks: PASS
No TEST images were used. This Stage 03 run is not a formal E0/E1 comparison.
```
执行了18Epoch的训练,但在第13次之后验证集的Macro F1不再升高
尽管训练集损失依然在降低,但验证集的损失不降反增,验证集的准确率也企稳.

|步骤|文件|作用|
|---|---|---|
|---|`train.py`|正式的训练接口|
|---|`last.pt`|最后一次训练的权重信息|
|---|`best.pt`|最后更新的最佳权重信息|
|---|`/outputs/reports/stage03_full_scratch_seed42_console.log`|记录完整的训练过程日志|
|---|`/outputs/runs/stage03_full_scratch_seed42/config.json`|记录实验配置|
|---|`/outputs/runs/stage03_full_scratch_seed42/history.jsonl`|记录训练历史|

----

