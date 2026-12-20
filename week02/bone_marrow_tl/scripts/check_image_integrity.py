
from pathlib import Path
from PIL import Image


# 1. 数据集路径
# __file__ 指当前脚本的路径
project_root = Path(__file__).resolve().parent.parent

data_root = project_root / "data" / "bone_marrow_cell_dataset"

# 2. 本轮只检查四个目标类别
classes = ["BLA", "PMO", "MYB", "MMZ"]

# 3. 统计变量
total = 0
success = 0
failed_files = []


# 4. 按类别检查图片
for class_name in classes:
    class_dir = data_root / class_name
    image_paths = sorted(class_dir.rglob("*.jpg"))
    print(f"\nChecking {class_name}: {len(image_paths)} files")
    for image_path in image_paths:
        total += 1
        try:
            # 打开图像并完整解码像素
            with Image.open(image_path) as img:
                img.load()
            success += 1
        except Exception as error:
            failed_files.append((str(image_path), str(error)))
            print(f"FAILED: {image_path.name} | {error}")


# 5. 输出检查结果
print("\n========== RESULT ==========")
print(f"Total:   {total}")
print(f"Success: {success}")
print(f"Failed:  {len(failed_files)}")

if len(failed_files) == 0 and total == 33579:
    print("PASS: All expected images decoded successfully.")
else:
    print("CHECK REQUIRED: Unexpected count or unreadable images.")
    for path, error in failed_files:
        print(f"{path} | {error}")
