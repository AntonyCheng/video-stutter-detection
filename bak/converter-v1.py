"""
视频帧率转换器
将任意MP4视频文件转换为10fps的MP4视频
"""

import argparse
import subprocess
import sys
from pathlib import Path


def check_ffmpeg():
    """检查系统是否安装了ffmpeg"""
    try:
        subprocess.run(['ffmpeg', '-version'],
                       stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL,
                       check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def get_video_info(input_file):
    """获取视频基本信息"""
    try:
        cmd = [
            'ffprobe', '-v', 'quiet', '-print_format', 'json',
            '-show_format', '-show_streams', input_file
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)

        import json
        info = json.loads(result.stdout)

        # 查找视频流
        video_stream = None
        for stream in info['streams']:
            if stream['codec_type'] == 'video':
                video_stream = stream
                break

        if video_stream:
            fps = eval(video_stream.get('r_frame_rate', '0/1'))
            duration = float(info['format'].get('duration', 0))
            width = video_stream.get('width', 0)
            height = video_stream.get('height', 0)

            return {
                'fps': fps,
                'duration': duration,
                'width': width,
                'height': height,
                'total_frames': int(fps * duration) if fps > 0 else 0
            }
    except Exception as e:
        print(f"获取视频信息失败: {e}")
        return None


def convert_fps(input_file, output_file, target_fps=20, quality='medium'):
    """
    转换视频帧率

    Args:
        input_file: 输入视频文件路径
        output_file: 输出视频文件路径
        target_fps: 目标帧率，默认10fps
        quality: 输出质量 ('low', 'medium', 'high')
    """

    # 质量设置
    quality_settings = {
        'low': {'crf': '28', 'preset': 'fast'},
        'medium': {'crf': '23', 'preset': 'medium'},
        'high': {'crf': '18', 'preset': 'slow'}
    }

    settings = quality_settings.get(quality, quality_settings['medium'])

    # 构建ffmpeg命令
    cmd = [
        'ffmpeg',
        '-i', input_file,  # 输入文件
        '-r', str(target_fps),  # 设置输出帧率
        '-c:v', 'libx264',  # 视频编码器
        '-crf', settings['crf'],  # 质量控制
        '-preset', settings['preset'],  # 编码预设
        '-c:a', 'aac',  # 音频编码器
        '-b:a', '128k',  # 音频比特率
        '-movflags', '+faststart',  # 优化网络播放
        '-y',  # 覆盖输出文件
        output_file
    ]

    try:
        print(f"开始转换: {input_file} -> {output_file}")
        print(f"目标帧率: {target_fps}fps")
        print(f"质量设置: {quality}")
        print("转换中，请稍候...")

        # 执行转换
        process = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )

        print("转换完成！")
        return True

    except subprocess.CalledProcessError as e:
        print(f"转换失败: {e}")
        print(f"错误信息: {e.stderr}")
        return False


def batch_convert(input_dir, output_dir, target_fps=10, quality='medium'):
    """批量转换目录中的所有MP4文件"""

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # 创建输出目录
    output_path.mkdir(parents=True, exist_ok=True)

    # 查找所有MP4文件
    mp4_files = list(input_path.glob('*.mp4')) + list(input_path.glob('*.MP4'))

    if not mp4_files:
        print(f"在 {input_dir} 中没有找到MP4文件")
        return

    print(f"找到 {len(mp4_files)} 个MP4文件")

    success_count = 0
    for i, input_file in enumerate(mp4_files, 1):
        print(f"\n处理第 {i}/{len(mp4_files)} 个文件...")

        # 生成输出文件名
        output_file = output_path / f"{input_file.stem}_{target_fps}fps{input_file.suffix}"

        if convert_fps(str(input_file), str(output_file), target_fps, quality):
            success_count += 1

    print(f"\n批量转换完成！成功转换 {success_count}/{len(mp4_files)} 个文件")


def main():
    parser = argparse.ArgumentParser(description='将MP4视频转换为指定帧率')
    parser.add_argument('input', help='输入文件或目录路径')
    parser.add_argument('-o', '--output', help='输出文件或目录路径')
    parser.add_argument('-f', '--fps', type=int, default=20, help='目标帧率 (默认: 20)')
    parser.add_argument('-q', '--quality', choices=['low', 'medium', 'high'],
                        default='medium', help='输出质量 (默认: medium)')
    parser.add_argument('-b', '--batch', action='store_true',
                        help='批量处理模式（当输入为目录时）')

    args = parser.parse_args()

    # 检查ffmpeg是否可用
    if not check_ffmpeg():
        print("错误: 未找到ffmpeg。请先安装ffmpeg。")
        print("安装方法:")
        print("  Windows: 下载 https://ffmpeg.org/download.html")
        print("  macOS: brew install ffmpeg")
        print("  Ubuntu: sudo apt install ffmpeg")
        sys.exit(1)

    input_path = Path(args.input)

    # 检查输入路径是否存在
    if not input_path.exists():
        print(f"错误: 输入路径不存在: {args.input}")
        sys.exit(1)

    # 判断是文件还是目录
    if input_path.is_file():
        # 单文件转换
        if args.output:
            output_file = args.output
        else:
            # 自动生成输出文件名
            output_file = f"{input_path.stem}_{args.fps}fps{input_path.suffix}"

        # 显示输入视频信息
        print("输入视频信息:")
        video_info = get_video_info(str(input_path))
        if video_info:
            print(f"  分辨率: {video_info['width']}x{video_info['height']}")
            print(f"  当前帧率: {video_info['fps']:.2f}fps")
            print(f"  时长: {video_info['duration']:.2f}秒")
            print(f"  总帧数: {video_info['total_frames']}")

        convert_fps(str(input_path), output_file, args.fps, args.quality)

    elif input_path.is_dir() and args.batch:
        # 批量转换
        if args.output:
            output_dir = args.output
        else:
            output_dir = input_path / f"converted_{args.fps}fps"

        batch_convert(str(input_path), output_dir, args.fps, args.quality)

    else:
        print("错误: 请指定有效的文件路径，或使用 -b 参数进行批量处理")
        sys.exit(1)


if __name__ == "__main__":
    main()

# 使用示例:
"""
# 单文件转换
python converter-v1.py input.mp4 -o output_10fps.mp4

# 指定帧率和质量
python converter-v1.py input.mp4 -f 15 -q high -o output_15fps.mp4

# 批量转换目录中的所有MP4文件
python converter-v1.py /path/to/videos -b -o /path/to/output

# 简单转换（自动生成输出文件名）
python converter-v1.py input.mp4
"""
