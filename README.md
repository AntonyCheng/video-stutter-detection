# 视频卡顿检测小工具

```bash
# 创建环境
conda create -n video-stutter-detection python=3.11

# 激活环境
conda activate video-stutter-detection

# 安装依赖
pip install opencv-python scikit-image pyinstaller numpy

# 打包EXE
pyinstaller detector-gui.spec

```


