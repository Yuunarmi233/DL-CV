# 第一周第一题：完成环境配置与验证
2026.12.03
## 检查当前的环境配置：
```text
计算机	MacBook Air M4 
CPU 架构	ARM64（Apple Silicon）# 注意M芯片不采用CUDA，而是由Apple 提供的GPU计算后端MPS
Python	推荐 3.12,该版本对原生的ARM 64 Python有较好的兼容
IDE	VS Code
```


## 需求清单：所需依赖
```text
虚拟环境	venv
包管理	pip
深度学习	PyTorch
图像处理	OpenCV
数值计算	NumPy
数据可视化	Matplotlib
GPU 加速	Apple Metal / MPS
```

# 操作步骤
## Python安装
检查Python版本和架构
```bash
python3 --version
python3 -c "import platform; print(platform.machine())" 
```
预计返回为:
```bash
Python 3.xx.x
arm64
```

为方便后续管理，这里指定了Python的版本为3.12
在Mac系统可以通过Homebrew快速安装
```bash
brew update
brew install python@3.12
```
检查安装状态
```bash
which python3.12
```
## 创建虚拟环境
本库的根目录绝对路径位于`/Users/yuunarmi/Desktop/Project/C-Learning/000-DeepLearning-CV`
创建前检查工作目录是否正确
```bash
yuunarmi@YuunarmideMacBook-Air 000-DeepLearning-CV % pwd
/Users/yuunarmi/Desktop/Project/C-Learning/000-DeepLearning-CV
```
在根目录上创建虚拟环境：
```bash
python3.12 -m venv .venv
```
如果`python3.12`未被找到但已经通过Homebrew安装，可以直接指定完整路径
```bash
"$(brew --prefix python@3.12)/bin/python3.12" -m venv .venv
```
在这一步我遇到了第一步的报错：
```bash
yuunarmi@YuunarmideMacBook-Air 000-DeepLearning-CV % python3.12 -m venv .venv
Error: Command '['/Users/yuunarmi/Desktop/Project/C-Learning/000-DeepLearning-CV/.venv/bin/python3.12', '-m', 'ensurepip', '--upgrade', '--default-pip']' returned non-zero exit status 1.
```
错误发生在`venv`自动执行的`ensurepip`，即`venv`想要通过安装`pip`

### 排查错误：

|潜在原因|说明|
|---|---|
|Python 安装不完整或损坏|ensurepip 或其他标准库模块无法正常执行|
|Homebrew Python 依赖异常|	动态库版本或链接出现问题|
|环境变量冲突|	PYTHONPATH、PYTHONHOME 或 PIP_* 影响安装|
|.venv 残留|	已存在的虚拟环境不完整或状态异常
权限或磁盘问题	无法向目标目录写入文件|

先尝试获取真正的报错信息：
```bash
python3.12 --version
which -a python3.12
sw_vers -productVersion
python3.12 -c "import ensurepip, ssl, pyexpat; print('模块检查通过')"
python3.12 -m ensurepip --upgrade --default-pip -v
```
特别关注输出中的 `Traceback`、`ImportError`、`Permission denied` 或 `No module named`。 这些才是定位根本原因的关键。
```bash
yuunarmi@YuunarmideMacBook-Air 000-DeepLearning-CV % python3.12 -m ensurepip --upgrade --default-pip -v
ImportError: dlopen(/opt/homebrew/Cellar/python@3.12/3.12.16/Frameworks/Python.framework/Versions/3.12/lib/python3.12/lib-dynload/pyexpat.cpython-312-darwin.so, 0x0002): Symbol not found: _XML_SetAllocTrackerActivationThreshold
  Referenced from: <3DFE0C12-AE66-382E-A80F-D05D3E8282EC> /opt/homebrew/Cellar/python@3.12/3.12.16/Frameworks/Python.framework/Versions/3.12/lib/python3.12/lib-dynload/pyexpat.cpython-312-darwin.so
  Expected in:     <4D62FA9D-D86A-3DD0-98F2-C6D0718849E8> /usr/lib/libexpat.1.dylib
Using pip 26.2.2 from /var/folders/vh/dydqr2f10hlf23t0d8g02sn40000gn/T/tmpdtoj96iy/pip-26.2.2-py3-none-any.whl/pip (python 3.12)
```
经过联网搜索之后，错误原因较为复杂，错误出现在当前Mac OS版本缺少与pip相关拓展命令的符号[[https://github.com/orgs/Homebrew/discussions/6798?utm_source=chatgpt.com]];这一报错被Homebrew 维护者于 2026 年 4 月 14 日明确指出，需要升级至 macOS 26.3 或更高版本，因为 Apple 在该版本中更新了系统自带的 Expat 库；
所以解决方法是更新macOS;
但我选择了不更新macOS的方法：即用`uv`来管理Python
### 使用uv来管理Python
`uv`是一个使用 Rust 编写的 Python 包和项目管理工具，能够独立下载、管理 Python 解释器，并创建虚拟环境，而不必依赖你当前存在问题的 Homebrew Python。

1. 安装uv
```bash
brew install uv
uv --version
```
2. 安装独立的Pyhton3.12
```bash
uv python install 3.12
```
查看当前计算机的Pyhton解释器
```bash
uv python list --only-installed
```
3. 创造虚拟环境
```bash
pwd
rm -rf .venv
uv venv --python 3.12 --managed-python --seed .venv
```
4. 激活和验证虚拟环境
```bash
source .venv/bin/activate

python --version
python -m pip --version
python -c "import pyexpat, ssl, platform; print(platform.mac_ver())"
```

## 配置深度学习环境
1. 安装依赖包
```bash
uv pip install torch torchvision opencv-python numpy matplotlib
```
2. 验证环境程序并保存运行记录
项目下创建`check_env.py`
```python
# 导入依赖包
import sys
import platform
import torch
import cv2
import numpy as np
import matplotlib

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
```
运行py文件并保存运行记录
```bash
python ./week01/check_env.py | tee environment_report.txt
```

3. 保留依赖清单
```bash
python -m pip freeze > requirements.txt
```
检查依赖是否存在冲突：
```bash
python -m pip check
```
正常情况应该返回
```text
No broken requirements found.
```
后续在新运行环境中快速迁移可以执行:
```bash
uv python -m pip install -r requirements.txt
```
4. 保存工作区配置
>File -> Save WorkSpace As...
保存工作区配置，下次直接执行
>File -> open WorkSpace
## Git 管理初始化和第一次版本提交
1. 配置`.gitignore`
在根目录下创建`.gitignore`
填写环境配置信息
```gitignore
.venv/
__pycache__/
*.pyc
.DS_Store
*.pdf
*.code-workspace
subbmit/

# 暂存旧目录，配合下面的仓库整理方案
/Untitled/
```

保留`requirements.txt`,`check_env.py`,`environment_report.txt`

#本轮执行结束新增的文件
- ./vnev 目录下的环境配置
- ./week01/check_env.py 检查环境所执行的python文件
- ./requirements.txt 依赖项的保存
- ./environment_report.txt 执行检查环境的记录
- ./verfication.png 验证matplotlib的生图结果

## 提交版本
- 深度学习环境配置
- GitHub仓库初始化与第一次版本更新

### 特殊说明
本库是根据我自身的习惯配置：即`cmd+enter`对应了单行执行代码
修改的快捷键在`Preferences: Open Keyboard shortcuts (JSON)`中，即`keybinding.json`
```json
[
    {
        "key": "cmd+enter",
        "command": "python.execSelectionInTerminal",
        "when": "editorTextFocus && editorLangId == 'python'"
    },
    {
        "key": "cmd+shift+enter",
        "command": "python.execInTerminal",
        "when": "editorTextFocus && editorLangId == 'python'"
    }
]
```
后来发现这套操作流程会与插件`Python Environment`天然冲突，所以禁用了这个插件
