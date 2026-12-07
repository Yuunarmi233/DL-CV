import os
src_dir = os.path.dirname(__file__)
Week_dir = os.path.dirname(src_dir)
# Week_dir = "/Users/yuunarmi/Desktop/Project/C-Learning/000-DeepLearning-CV/week01"
Data_dir = os.path.join(Week_dir,"data")
Pet_dir = os.path.join(Data_dir,"oxford-iiit-pet")
Sample_dir = os.path.join(Data_dir,"samples")

# 定义检查项目目录 Image, xml, mask ,list
image_dir = os.path.join(Pet_dir,"images")
xml_dir = os.path.join(Pet_dir,"annotations","xmls")
mask_dir = os.path.join(Pet_dir,"annotations","trimaps")
list_file = os.path.join(Pet_dir,"annotations","list.txt")
# ===================================================
# 2.0 建立索引词典
# ===================================================
def load_annotations(list_file, image_dir,xml_dir, mask_dir):
    # 记录图片索引
    records = {}
    with open(list_file,"r") as f:
        for line in f:
            # 跳过注释和空行
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # 解析标注文件
            image_id, class_id, species, breed_id = line.split()
            # 提取品种名称
            breed = image_id.rsplit("_",1)[0]
            # 获取对应路径
            image_path = os.path.join(image_dir , f"{image_id}.jpg")
            xml_path = os.path.join(xml_dir,f"{image_id}.xml")
            mask_path = os.path.join(mask_dir,f"{image_id}.png")

            # 保存标注和路径信息
            records[image_id] = {
                "breed":breed,
                "class_id":int(class_id),
                "species":int(species),
                "image": image_path,
                "xml": xml_path,
                "mask": mask_path
            }
    return records

original_records = load_annotations(list_file,image_dir, xml_dir, mask_dir)
# ===================================================
# 2.1 检查缺少标注的图片
# ===================================================
def find_valid_records(records):
    valid_records = {}
    for image_id, info in records.items():
        if(
            os.path.isfile(info["image"])
            and os.path.isfile(info["xml"])
            and os.path.isfile(info["mask"])
        ):
            valid_records[image_id] = info
    return valid_records
valid_records = find_valid_records(original_records)
print("原始样本数量:",len(original_records))
print("标注文件齐全的样本数量:",len(valid_records))
print("排除样本数量:",len(original_records)-len(valid_records))
#测试集的样本没有标注XML,所以被全数排除

# ===================================================
# 2.2 筛选和查看图片
# ===================================================
from collections import Counter
from PIL import Image
# 已标注记录的类别统计
valid_breeds = Counter(
    info["breed"] for info in valid_records.values()
)
print("有效样本覆盖品种数量:",len(valid_breeds))

for breed, count in sorted(valid_breeds.items()):
    print(f"{breed}:{count}")
# 选择示例图片id
sample_config = {
    "Abyssinian": range(100, 103),
    "beagle": [100, 101, 102],
    "pug": [100, 101]
}
sample_image_id = [
    f"{breed}_{i}"
    for breed, ids in sample_config.items()
    for i in ids
]
sample_image_id
# 检查文件是否齐全
unkonwn_ids = [
    image_id for image_id in sample_image_id
    if image_id not in valid_records
]
unkonwn_ids

# 品种覆盖
selected_breeds = {
    valid_records[image_id]["breed"]
    for image_id in sample_image_id
}
selected_breeds

# 记录原始尺寸
sample_records = []
for image_id in sample_image_id:
    info = valid_records[image_id]

    with Image.open(info["image"]) as image:
        image.load()
        width, height = image.size

    sample_records.append({
        "image_id":image_id,
        "filename":os.path.basename(info["image"]),
                "breed": info["breed"],
        "class_id": info["class_id"],
        "species": info["species"],
        "width": width,
        "height": height,
        "image": os.path.join("images", f"{image_id}.jpg"),
        "xml": os.path.join("annotations", "xmls", f"{image_id}.xml"),
        "mask": os.path.join("annotations", "trimaps", f"{image_id}.png"),
    })

print("| 文件名 | 品种 | 原始尺寸：宽×高 |")
print("|---|---|---|")
for record in sample_records:
    print(
        f"| {record['filename']} | {record['breed']} | "
        f"{record['width']}×{record['height']} |"
    )

# ===================================================
# 2.3 迁移示例数据
# ===================================================
print("将:",sample_image_id,"复制到./samples目录下")
import shutil
for record in sample_records:
    source_info = valid_records[record["image_id"]]

    for key in ("image","xml","mask"):
        source = source_info[key]
        destination = os.path.join(Sample_dir,record[key])
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        shutil.copy2(source, destination) # 复制操作
# 保存json记录方便后续读取
import json
sample_records_path = os.path.join(Sample_dir,"sample_records.json")
with open(sample_records_path,"w",encoding="utf-8")as f:
    f.write(
        json.dumps(
            sample_records,
            ensure_ascii=False,
            indent=2
        )
    )
print(f"已导出{len(sample_records)}个样本到:{Sample_dir}")
print(f"样本信息保留在{sample_records_path}中")

# ===================================================
# 2.4 绘制头部框叠图(xml标注)
# ===================================================
import xml.etree.ElementTree as ET #python中的xml解析模块
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.patches import Patch
selected_image_id = "Abyssinian_100" 
selected_record = next( # next 查找 选择第一个匹配条件的记录
    item for item in sample_records
    if item["image_id"] == selected_image_id
)

input_dir = Sample_dir
output_dir = os.path.join(Week_dir,"outputs")
os.makedirs(output_dir, exist_ok=True)
image_path = os.path.join(input_dir,selected_record["image"])
xml_path = os.path.join(input_dir,selected_record["xml"])
mask_path = os.path.join(input_dir,selected_record["mask"])

# NUMPY 读取图片数组
with Image.open(image_path) as image:
    rgb = np.array(image.convert("RGB"))  # 转化成RGB格式

# 获得图片大小尺寸，与xml相核查
height, width = rgb.shape[:2]
tree = ET.parse(xml_path) # 解析xml文件
root = tree.getroot() # 获取根结点
xml_size = ( # .findtext返回的是str,需要转化成int
    int(root.findtext("size/width")),# 查找第一个匹配内容,找到宽度信息
    int(root.findtext("size/height")), # 高度信息
)
if xml_size != (width, height):
    raise ValueError("XML 与图片尺寸不一致")



# 解析xml 文件
boxes = root.findall("object/bndbox") # 找到所有匹配的元素
if not boxes:
    raise ValueError("XML 中没有找到标注框")

# 使用matplotlib绘制叠图
extent = (0, width, height, 0) # extent 指定图像在axe中的覆盖范围
fig, ax = plt.subplots(figsize=(6, 7)) # 创建画布和绘图区
ax.imshow(rgb, extent=extent) # 显示原始图像
from matplotlib.patches import Rectangle # 描述矩形

for box in boxes: # 提取坐标信息
    xmin, ymin, xmax, ymax = [ 
        int(box.findtext(key))
        for key in ("xmin", "ymin", "xmax", "ymax")
    ]

    if not (
        1 <= xmin <= xmax <= width
        and 1 <= ymin <= ymax <= height
    ):
        raise ValueError("标注框坐标越界")


    ax.add_patch(Rectangle(
        (xmin - 1, ymin - 1),
        xmax - xmin + 1,
        ymax - ymin + 1,
        fill=False,
        edgecolor="red",
        linewidth=2,
    ))

ax.set_title(
    f"{selected_image_id} | Head box\n"
    f"Original size: {width} x {height}"
)
ax.axis("off") # 隐藏坐标轴

head_path = os.path.join(output_dir ,f"{selected_image_id}_head_box.png")
fig.savefig(head_path, dpi=200, bbox_inches="tight")
plt.close(fig)

print("已保存：", head_path)



# ===================================================
# 2.5 绘制trimap掩码叠图
# ===================================================
# 读取trimap
with Image.open(mask_path) as image:
    mask = np.array(image)
if mask.shape != (height, width):
    raise ValueError("trimap 与图片尺寸不一致")

# 初始化叠加图像
rgba = np.zeros((height, width, 4), dtype=np.float32)
rgba[mask == 1] = [0, 1, 0, 0.35]  # 前景Foreground：半透明绿色,标注宠物区
# mask == 2 保持 [0, 0, 0, 0] # mask==2 是背景Background,保持透明
rgba[mask == 3] = [1, 1, 0, 0.70]  # 边界Boundary：黄色

fig, ax = plt.subplots(figsize=(6, 7))
ax.imshow(rgb, extent=extent) 
ax.imshow(rgba, extent=extent, interpolation="nearest")

ax.set_title(
    f"{selected_image_id} | Trimap overlay\n"
    f"Original size: {width} x {height}"
)
ax.legend( 
    handles=[
        Patch(facecolor="lime", alpha=0.35,
              label="Foreground (1)"),
        Patch(facecolor="none", edgecolor="gray",
              label="Background (2): unchanged"),
        Patch(facecolor="yellow", alpha=0.70,
              label="Boundary / uncertain (3)"),
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.02),
    fontsize=9,
)
ax.axis("off")
trimap_path = os.path.join(output_dir,f"{selected_image_id}_trimap_overlay.png")
fig.savefig(trimap_path, dpi=200, bbox_inches="tight")
plt.close(fig)
print("已保存：", trimap_path)

# ===================================================
# 3.图像预处理与批处理
# ===================================================
import cv2
import numpy as np
def load_batch(image_dir): # 定义批处理的函数
    # 检查路径是否存在
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"图片目录不存在:{image_dir}")
    # 扫描并记录目录下图片文件的地址
    paths = []
    for filename in os.listdir(image_dir): 
        path = os.path.join(image_dir,filename)
        if os.path.isfile(path):
            suffix = os.path.splitext(path)[1].lower() # 获取拓展名部分并统一为小写
            # 保留是指定图片格式的路径
            if suffix in {".jpg", ".jpeg", ".png"}:
                paths.append(path)
    paths.sort() #排序

    # 依次读取图像文件,记录读取结果
    images = []
    valid_paths = [] # 有效读取
    skipped_paths = [] # 读取失败时的记录
    for path in paths:
        try:
            # cv2.imread 用于读取图像,返回Numpy数组
            bgr = cv2.imread(path, cv2.IMREAD_COLOR) 
            #cv2.IMREAD_COLOR 指定读取BGR三通道,输出形状为(H,W,3)
        except cv2.error as error:
            print(f"跳过{os.path.basename(path)}:读取异常:{error}")
            skipped_paths.append(path) # 记录读取失败的图片
            continue # 进入下个循环
        if bgr is None: #读取未报错,但无内容
            print(f"跳过{os.path.basename(path)},读取失败")
            skipped_paths.append(path)
            continue

        # 从BGR转化成RGB通道,适应Matplotlib、PIL等模块的顺序
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # 统一图片尺寸为224*224
        resized = cv2.resize(
            rgb,(224,224), interpolation=cv2.INTER_AREA
            # 注意opencv的尺寸是(W,H),NumPy数组形状是(H,W,C)
            # interpolation指定插值算法 INTER_AREA是采用均值重采样
        )
        # HWC转化成CHW 
        # CHW是 nn.Conv2d 的接收形式，将每个颜色通道单独排列
        chw = resized.transpose(2,0,1)
        # transpose的参数是对应原顺序中的索引,交换维度顺序,也会改变形状
        # 将原来的第 2 轴放在最前面，原来的第 0 轴放在中间，原来的第 1 轴放在最后。
        images.append(chw)
        valid_paths.append(path)
    if not images:
        raise ValueError(f"没有有效图片:{image_dir}")
    # 构建批次 stack将图像堆叠,新增维度N
    batch = np.stack(images, axis=0).astype(np.float32)
    batch /= np.float32(255.0)# 归一化处理

    return batch,valid_paths,skipped_paths

sample_images_dir = os.path.join(input_dir,"images")
batch, valid_paths, skipped_paths = load_batch(sample_images_dir)

print("有效图片数量：", len(valid_paths))
print("跳过文件：", [os.path.basename(path) for path in skipped_paths])
print("shape：", batch.shape)
print("dtype：", batch.dtype)
print("min：", float(batch.min()))
print("max：", float(batch.max()))
# ===================================================
# 4.检查缩放效果
# ===================================================
import os
import cv2
import matplotlib.pyplot as plt

def save_resize_comparison(
        image_path, # 原始图像文件路径
        processed_chw, # 预处理完成后的图像,ndarray
        output_dir # 输出目录
):
    # 读取原图
    bgr = cv2.imread(image_path,cv2.IMREAD_COLOR)
    # cv2.imshow('IMREAD_UNCHANGED+Color',bgr)
    if bgr is None:
        raise ValueError(f"无法读取图片:{image_path}")
    # 
    orginal_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) # shape为hwc
    original_height,original_width = orginal_rgb.shape[:2]  # 记录原始尺寸
    # 处理后的图像形状为chw, 恢复成原始的形状hwc方便对比
    resized_rgb = processed_chw.transpose(1,2,0) 
    new_height, new_width = resized_rgb.shape[:2]

    image_id = os.path.splitext(os.path.basename(image_path))[0]# 提取文件名
    # 一行两列排图
    fig,axes = plt.subplots(1,2,
                            figsize = (8,4.8))
    axes[0].imshow(orginal_rgb, aspect = "equal")
    axes[0].set_title(
        f"Original\n{original_width}x{original_height}(W x H)"
    )
    
    axes[1].imshow(resized_rgb, aspect = "equal")
    axes[1].set_title(
        f"Resized\n{new_width}x{new_height}(W x H)"
    )
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{image_id} Resize comparison")
    fig.tight_layout(rect=(0,0,1,0.94)) # left, bottom, right, top 调整子图布局


    os.makedirs(output_dir,exist_ok = True)
    save_path = os.path.join(output_dir,f"{image_id}_resize_comparison.png")
    fig.savefig(save_path, dpi=200, bbox_inches="tight") # 保存图片
    plt.close(fig) # 关闭视图
    print(f"已保存{os.path.basename(image_path)}的resize前后对比图于{save_path}")


save_resize_comparison(
    image_path=str(valid_paths[0]), # 第一张图的路径
    processed_chw=batch[0], # 第一张图的数组
    output_dir = output_dir # 输出目录
)


# ===================================================
# 5. 数据统计和可视化
# ===================================================
from collections import Counter # 导入计数函数

# 按照ID 对其元素和batch
record_by_id  = {
    record["image_id"]:record
    for record in sample_records
}
used_records = [
    record_by_id[os.path.splitext(os.path.basename(path))[0]]
    for path in valid_paths
]
batch.shape # 应该为(8,3,224,224)
len(used_records) # 8

breed_counts = Counter( # 统计品种数量
    record["breed"] for record in used_records
)
print("品种数量：", len(breed_counts))
print("各品种图片数量：", dict(breed_counts))
# 打印文件名、品种和尺寸信息
for record in used_records:
    print(
        f"{record['filename']} | {record['breed']} | "
        f"{record['width']}×{record['height']}"
    )
# 跨图片、高度、宽度统计，保留 RGB 通道维度
channel_mean = batch.mean(
    # batch.shape = (N,3,224,224) axis对应数量,高H和宽W 纳入统计
    axis=(0, 2, 3), dtype=np.float64
) 
# 求标准差
channel_std = batch.std(
    axis=(0, 2, 3), dtype=np.float64, ddof=0 # ddof是自由度
)
# zip组合 ["R",R_mean,R_std], ["G",G_mean,G_std]
for name, mean, std in zip("RGB", channel_mean, channel_std):
    print(f"{name}: mean={mean:.6f}, std={std:.6f}")

# 绘图前定义统一保存函数
stat_output_dir = os.path.join(output_dir,"task05")
os.makedirs(stat_output_dir,exist_ok= True)

def save_stat_figure(fig, filename):
    save_path = os.path.join(stat_output_dir,filename)
    fig.tight_layout()
    fig.savefig(save_path,dpi =200,bbox_inches = "tight")
    plt.close(fig)
    print(f"已保存{save_path}")
# ===================================================
# 5.1 品种数量柱状图
# ===================================================
breeds = sorted(breed_counts)
counts = [breed_counts[breed] for breed in breeds]

fig, ax = plt.subplots(figsize = (6,4))
bars = ax.bar(breeds, counts, color = "steelblue") # 柱状图
ax.bar_label(bars, padding= 3)# 添加标签
ax.set(
    title = "Breed counts distribution in selected samples",
    xlabel = "Breed",
    ylabel = "Counts",
)
ax.set_yticks(range(max(counts)+1))
ax.set_ylim(0,max(counts)+1)
save_stat_figure(fig, "breed_counts.png")
# ===================================================
# 5.2 RGB像素值直方图
# ===================================================
fig, ax = plt.subplots(figsize = (6,4))
bins = np.linspace(0.0, 1.0, 51) # 设定0到1的50个区间

for index, (name, color) in enumerate( # enumerate为zip组合设置索引列
    zip(("R", "G", "B"), ("red", "green", "blue"))
):  # NCHW index指定颜色通道,分别提取所有图像的红绿蓝
    values = batch[:, index, :, :].ravel()# ravel展平为一维数组(向量)

    ax.hist( # 绘制直方图
        values, # 数据
        bins=bins, # 区间
        histtype="step",# 绘制类型还可以指定"bar","stepfilled"
        color=color, # 采用和通道相同的颜色
        linewidth=1.5,
        label=name,
    )
ax.set(
    title="RGB distribution (224 x 224, divided by 255)",
    xlabel="Pixel value",
    ylabel="Pixel count",
    xlim=(0, 1),
)
ax.legend(title="Channel")

save_stat_figure(fig, "rgb_histogram.png")
# ===================================================
# 5.3 原始尺寸分布图
# ===================================================
# 横轴Width,纵轴为Height
fig, ax = plt.subplots(figsize=(6, 5))
# 后续绘图发现散点之间有重合,指定不同的形状（marker）
styles = {
    "Abyssinian": {
        "marker": "^",
        "s": 80,
        "color": "tab:blue",
    },
    "beagle": {
        "marker": "o",
        "s": 180,
        "facecolors": "none",
        "edgecolors": "tab:orange",
        "linewidths": 1.8,
    },
    "pug": {
        "marker": "x",
        "s": 65,
        "color": "tab:green",
        "linewidths": 1.8,
    },
}
for breed in breeds:
    group = [
        record for record in used_records
        if record["breed"] == breed
    ]

    ax.scatter( # 散点图
        [record["width"] for record in group],# x轴
        [record["height"] for record in group], # y轴
        label=breed, # 记录标签(自动分配颜色)
        # s=65,  #size 指定散点大小
        # alpha=0.75, # 散点透明度
        **styles[breed], #指定了预先定义的形状
    )

limit = max(
    max(record["width"], record["height"])
    for record in used_records
) * 1.1 # 设置边界范围,比最大或最小边界稍宽

ax.plot(
    [0, limit], [0, limit],
    linestyle="--",
    color="gray",
    label="Width = height",
)

ax.set(
    title="Original image sizes",
    xlabel="Width (pixels)",
    ylabel="Height (pixels)",
    xlim=(0, limit),
    ylim=(0, limit),
)
ax.set_aspect("equal", adjustable="box")
ax.legend()

save_stat_figure(fig, "original_sizes.png")