# 导入依赖包
import sys
import platform
import torch
import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

print("========== 环境验证 ==========")

print("Python 版本:", sys.version)
print("Python 路径:", sys.executable)
print("CPU 架构:", platform.machine())

print("\n========== 依赖版本 ==========")

print("PyTorch:", torch.__version__)
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("Matplotlib:", matplotlib.__version__)

print("\n========== 硬件加速 ==========")

print("CUDA 是否可用:", torch.cuda.is_available())
print("MPS 是否构建:", torch.backends.mps.is_built())
print("MPS 是否可用:", torch.backends.mps.is_available())

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

x = torch.rand(3, 3).to(device)

print("当前计算设备:", device)
print("张量计算测试:\n", x)


print("\n========== 依赖包检查 ==========")

# 3. PyTorch 前向传播和反向传播
print("\n========== PyTorch测试 ==========")

model = torch.nn.Linear(4, 2).to(device)
x = torch.randn(8, 4, device=device) # 生成随机tensor

output = model(x)
loss = output.pow(2).mean() 
loss.backward()

print(f"输出形状: {tuple(output.shape)}")
print(f"Loss: {loss.item():.6f}")
print(f"模型参数设备: {model.weight.device}")
print("前向传播和反向传播成功！")

# 4. OpenCV 图像操作
print("\n========== OpenCV 测试 ==========")

img = np.zeros((200, 200, 3), dtype=np.uint8)
cv2.circle(img, (100, 100), 60, (0, 255, 0), -1)
rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

print(f"图像形状: {rgb_img.shape}")
print(f"图像类型: {rgb_img.dtype}")
print("OpenCV 图像处理成功！")


# 5. Matplotlib 可视化
print("\n========== Matplotlib 测试 ==========")

plt.figure(figsize=(4, 4))
plt.imshow(rgb_img)
plt.title("Environment Verification")
plt.axis("off")
plt.savefig("./week01/verification.png", dpi=150)
plt.close()

print("已保存 ./week01/verification.png")
print("\n========== 验证结束 ==========")