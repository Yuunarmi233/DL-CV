# ========================================================
#  1. 数据集下载
# ========================================================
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
# ========================================================
#  2. 图片选取和预处理
# ========================================================



