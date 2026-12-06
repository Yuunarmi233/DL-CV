# 数据准备与预处理
这份文档对应了第一周第二个至第五个题目
更新了文件目录，包含源文件
```text
week01/
├── note/
│   └── Step02-05-data-preprocessing.md
├── src/
│   └── preprocess_pets.py
├── samples.txt              # 固定选取的图像 ID，便于复现
├── data/
│   └── pets/
│       ├── images/
│       └── annotations/
└── outputs/
    ├── task02/              # 样本信息、标注叠图
    ├── task03/              # 批次检查结果
    ├── task04/              # 缩放对照图
    └── task05/              # 统计结果、三类图表
```

大概流程如下
```text
选择样本、核对标注
    ↓
读取图片和记录原始信息
    ↓
预处理并组成批次
    ↓
比较缩放效果、计算统计量和保存图表
```

## 1.数据读取与检查
1. 数据集的下载
对于本题中的数据集，我查阅到了好几种常用的数据下载方式；需要分别下载图像文件`images.tar.gz` 和 注释文件 `annotations.tar.gz`
- 通过bittorren 客户端解析种子文件下载,但我无法打开Bittorren官网
- 在官方网站直接下载源文件压缩包 [The Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), 官网提供了普通HTTP下载方式
- 使用Pytorch自动下载: 这个数据库已经收录在`torchvision.dataset`中了
> 本次演示的是使用torch模块下载的方式，首先我们要去查看数据集的官方源码查看该数据集的初始化方式和主要类
[Oxford-IIIT Pet torchvision](https://github.com/pytorch/vision/blob/main/torchvision/datasets/oxford_iiit_pet.py)
检查初始化所需的函数和帮助文档
```python
    def __init__(
        self,
        root: Union[str, pathlib.Path], #接收下载路径
        split: str = "trainval", 
        target_types: Union[Sequence[str], str] = "category",
        # 默认为category"品种标签,含有37种品种分类
        # 猫和狗的二分类标签"binary-category" 猫0,狗1
        # “segmentation”为语义分割掩码，分类每一个像素
        # 含有 "Foreground","Background"和"Border"三种

        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        # 这三个参数是预处理设置选项,可根据数据具体性质来替代预处理流程
        # transform 是对图像数据进行处理,用于数据增强
        # target_transform 是对标签数据的预处理流程,主要用于修改数据类型,编码方式和数值范围
        # transforms 同时处理二者,比如同时翻转原始图像和分割掩码
        download: bool = False, #为True时,检查文件是否已经存在，避免重复下载
    ):

```
查看对象的属性
```python
print(dataset.classes)        # 所有品种名称
print(len(dataset.classes))   # 品种数量
print(dataset.class_to_idx)   # 品种名称与编号的映射关系
print(dataset.bin_classes)    # 所有物种名称
```
OxfordIIITPet 内部读取标签的核心操作
```python

        with open(self._anns_folder / f"{self._split}.txt") as file:
            for line in file:
                # label对应品种编号, bin_label 对应物种编号
                image_id, label, bin_label, _ = line.strip().split()
                image_ids.append(image_id)
                self._labels.append(int(label) - 1) # 原本标签从1开始，转化成从0开始
                self._bin_labels.append(int(bin_label) - 1)
```
可以看到标签部分是读取了`image_id`,`label`,`bin_label`和`_`(暂时不需要使用的后续的字段)
接下来进行初始化和下载
```bash
cd ./week01
mkdir ./data/
```
完整下载代码见`data_download.py`
```python
import os
from torchvision.datasets import OxfordIIITPet
src_dir_path = os.path.dirname(os.path.realpath(__file__))
project_dir = os.path.dirname(src_dir_path)

# 自动下载数据集
dataset = OxfordIIITPet(
    root=os.path.join(project_dir,"data"), # 指定下载目录
    split="trainval", # 分为"trainval" 和 "test" 训练数据和测试数据
    target_types="category", 
    download=True # 自动下载和解压
)
print("样本数量:", len(dataset))
# 获取第一张图片及其类别
image, label = dataset[0]
print("图片尺寸:", image.size)
print("类别编号:", label)
image.show()

```

## 2.图片检查、筛选和叠图
完成下载后，完整的原始数据存放在`.week01/data/oxford_iiit_pet/`目录下, 数据过大,加入到`.gitignore`中。本题筛选至少八张,涵盖至少3个品种的图片和标签数据，存放在`.week01/data/samples/`目录下。

| 文件名 | 品种 | 原始尺寸：宽×高 |
|---|---|---|
| Abyssinian_100.jpg | Abyssinian | 394×500 |
| Abyssinian_101.jpg | Abyssinian | 450×313 |
| Abyssinian_102.jpg | Abyssinian | 500×465 |
| beagle_100.jpg | beagle | 333×500 |
| beagle_101.jpg | beagle | 500×334 |
| beagle_102.jpg | beagle | 333×500 |
| pug_100.jpg | pug | 333×500 |
| pug_101.jpg | pug | 500×333 |

结果验收：
头部框叠图
![头部框叠图](../outputs/Abyssinian_100_head_box.png)
Trimap叠图
![Trimap 叠图](../outputs/Abyssinian_100_trimap_overlay.png)

## 3.图像预处理和批处理
编写程序扫描图片文件，完成读取、BGR转RGB、统一尺寸为224×224、转换为CHW排列、组成批次、转换为float32和除以255的操作。

打印批次的shape、dtype、最小值和最大值。8张有效图片组成的批次形状应为（8，3，224，224），像素值应在0到1之间。

程序遇到无法读取的图片时，应记录文件名并继续处理其他图片；没有有效图片时，应给出明确报错提示。





## 附录

### pathlib 与 os.path

以下示例使用 `from pathlib import Path` 和 `import os`。

| 操作 | `pathlib` 写法 | `os` / `os.path` 写法 |
| --- | --- | --- |
| 获取文件名 | `Path(p).name` | `os.path.basename(p)` |
| 获取父目录 | `Path(p).parent` | `os.path.dirname(p)` |
| 获取文件后缀 | `Path(p).suffix` | `os.path.splitext(p)[1]` |
| 获取不含后缀的文件名 | `Path(p).stem` | `os.path.splitext(os.path.basename(p))[0]` |
| 拼接路径 | `Path(a) / b` | `os.path.join(a, b)` |
| 获取绝对路径 | `Path(p).absolute()` | `os.path.abspath(p)` |
| 判断路径是否存在 | `Path(p).exists()` | `os.path.exists(p)` |
| 判断是否为文件 | `Path(p).is_file()` | `os.path.isfile(p)` |
| 判断是否为目录 | `Path(p).is_dir()` | `os.path.isdir(p)` |
| 创建目录（含父目录） | `Path(p).mkdir(parents=True, exist_ok=True)` | `os.makedirs(p, exist_ok=True)` |
| 获取当前工作目录 | `Path.cwd()` | `os.getcwd()` |

