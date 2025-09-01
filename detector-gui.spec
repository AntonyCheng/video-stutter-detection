# -*- mode: python ; coding: utf-8 -*-
import sys
from pathlib import Path

block_cipher = None

# 获取必要的包路径
import cv2
import skimage
import numpy

cv2_path = Path(cv2.__file__).parent
skimage_path = Path(skimage.__file__).parent
numpy_path = Path(numpy.__file__).parent

a = Analysis(
    ['detector-gui.py'],
    pathex=[],
    binaries=[
        ('./ffmpeg/bin/ffmpeg.exe', '.'),
        ('./ffmpeg/bin/ffprobe.exe', '.'),
    ],
    datas=[
        # 添加必要的数据文件
        (cv2_path, 'cv2'),
    ],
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
        # 排除不需要的模块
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
        'jedi',
        'pylint',
        'setuptools',
        'pip',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# 过滤不需要的二进制文件
a.binaries = [x for x in a.binaries if not x[0].startswith('sphinx')]
a.binaries = [x for x in a.binaries if not x[0].startswith('paramiko')]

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
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    cofile=None,
    icon=None,
)
