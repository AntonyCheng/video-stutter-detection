# -*- mode: python ; coding: utf-8 -*-
import os
import sys

block_cipher = None

# 设置 ffmpeg 文件路径（根据你的实际路径修改）
ffmpeg_dir = './ffmpeg/bin'  # 假设你把 ffmpeg 放在这个目录
ffmpeg_exe = os.path.join(ffmpeg_dir, 'ffmpeg.exe')
ffprobe_exe = os.path.join(ffmpeg_dir, 'ffprobe.exe')

# 检查文件是否存在
if not os.path.exists(ffmpeg_exe):
    print(f"错误: 找不到 {ffmpeg_exe}")
    sys.exit(1)
if not os.path.exists(ffprobe_exe):
    print(f"错误: 找不到 {ffprobe_exe}")
    sys.exit(1)

a = Analysis(
    ['detector-gui.py'],
    pathex=[],
    binaries=[
        # 添加 ffmpeg 和 ffprobe
        (ffmpeg_exe, '.'),
        (ffprobe_exe, '.'),
    ],
    datas=[],
    hiddenimports=[
        'cv2',
        'numpy',
        'skimage',
        'skimage.metrics',
        'scipy.ndimage',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'matplotlib',
        'pandas',
        'sphinx',
        'sphinxcontrib',
        'paramiko',
        'cryptography',
        'jupyter',
        'notebook',
        'ipython',
        'pytest',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='VideoFreezeDetector',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=['ffmpeg.exe', 'ffprobe.exe'],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    cofile=None,
    icon=None,
)
