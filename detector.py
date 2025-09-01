"""
整合的视频帧率转换与冻结检测工具
先检测视频帧率，如不符合要求则转换，然后检测冻结片段
"""

import argparse
import time
import subprocess
import sys
import json
import tempfile
import os
from pathlib import Path

import cv2
from skimage.metrics import structural_similarity as ssim


class IntegratedVideoProcessor:
    def __init__(self, similarity_threshold=0.95, min_freeze_duration=1.0, target_fps=10):
        """
        整合的视频处理器

        Args:
            similarity_threshold: 相似度阈值，超过此值认为画面相似（默认0.95）
            min_freeze_duration: 最小冻结时长（秒），低于此时长不认为是冻结（默认1.0秒）
            target_fps: 目标帧率，必须是10、20或30之一（默认10）
        """
        self.similarity_threshold = similarity_threshold
        self.min_freeze_duration = min_freeze_duration
        self.target_fps = target_fps
        self.freeze_segments = []

        # 验证目标帧率
        if target_fps not in [10, 20, 30]:
            raise ValueError("目标帧率必须是10、20或30之一")

    def check_ffmpeg(self):
        """检查系统是否安装了ffmpeg"""
        try:
            subprocess.run(['ffmpeg', '-version'],
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL,
                           check=True)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    def get_video_info(self, video_path):
        """获取视频基本信息"""
        try:
            cmd = [
                'ffprobe', '-v', 'quiet', '-print_format', 'json',
                '-show_format', '-show_streams', video_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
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

    def needs_conversion(self, current_fps):
        """判断是否需要转换帧率"""
        # 直接数字比较，29.97 != 30.0
        if current_fps != self.target_fps:
            return True, self.target_fps

        # 完全相等才不转换
        return False, current_fps

    def convert_fps(self, input_file, output_file, target_fps, quality='medium'):
        """
        转换视频帧率

        Args:
            input_file: 输入视频文件路径
            output_file: 输出视频文件路径
            target_fps: 目标帧率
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
            print(f"正在转换视频帧率: {target_fps}fps")
            print("转换中，请稍候...")

            # 执行转换
            process = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )

            print("帧率转换完成！")
            return True

        except subprocess.CalledProcessError as e:
            print(f"转换失败: {e}")
            print(f"错误信息: {e.stderr}")
            return False

    def format_time(self, seconds):
        """
        将秒数转换为时:分:秒格式

        Args:
            seconds: 时间（秒）

        Returns:
            格式化的时间字符串 (HH:MM:SS.SS)
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"

    def calculate_frame_similarity(self, frame1, frame2):
        """
        计算两帧之间的相似度
        """
        # 转换为灰度图
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY) if len(frame1.shape) == 3 else frame1
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY) if len(frame2.shape) == 3 else frame2

        # 调整尺寸以提高计算速度（可选）
        height, width = gray1.shape
        if height > 480:  # 如果分辨率太高，缩小以提高速度
            scale = 480 / height
            new_width = int(width * scale)
            gray1 = cv2.resize(gray1, (new_width, 480))
            gray2 = cv2.resize(gray2, (new_width, 480))

        # 使用SSIM计算相似度
        similarity, _ = ssim(gray1, gray2, full=True)
        return similarity

    def detect_freeze(self, video_path):
        """
        检测视频中的冻结片段

        Args:
            video_path: 视频文件路径

        Returns:
            freeze_segments: 冻结片段列表，每个元素包含 (start_time, end_time, duration)
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")

        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps

        print(f"\n冻结检测视频信息: {total_frames} 帧, {fps:.2f} FPS, 时长 {self.format_time(duration)}")
        print(f"相似度阈值: {self.similarity_threshold}")
        print(f"最小冻结时长: {self.min_freeze_duration} 秒")
        print("开始检测冻结片段...")

        # 读取第一帧
        ret, prev_frame = cap.read()
        if not ret:
            raise ValueError("无法读取视频帧")

        frame_count = 1
        high_similarity_start = None
        self.freeze_segments = []  # 重置冻结片段列表

        while True:
            ret, current_frame = cap.read()
            if not ret:
                break

            # 计算当前帧与前一帧的相似度
            similarity = self.calculate_frame_similarity(prev_frame, current_frame)
            current_time = frame_count / fps

            # 检测冻结开始
            if similarity > self.similarity_threshold:
                if high_similarity_start is None:
                    high_similarity_start = current_time
            else:
                # 相似度降低，检查是否需要记录冻结片段
                if high_similarity_start is not None:
                    freeze_duration = current_time - high_similarity_start
                    if freeze_duration >= self.min_freeze_duration:
                        self.freeze_segments.append({
                            'start_time': high_similarity_start,
                            'end_time': current_time,
                            'duration': freeze_duration
                        })
                        print(
                            f"检测到冻结: {self.format_time(high_similarity_start)} - {self.format_time(current_time)} (时长: {freeze_duration:.2f}s)")

                high_similarity_start = None

            # 显示进度
            if frame_count % 100 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"处理进度: {progress:.1f}% ({frame_count}/{total_frames})")

            prev_frame = current_frame.copy()
            frame_count += 1

        # 处理视频结束时仍在冻结状态的情况
        if high_similarity_start is not None:
            freeze_duration = duration - high_similarity_start
            if freeze_duration >= self.min_freeze_duration:
                self.freeze_segments.append({
                    'start_time': high_similarity_start,
                    'end_time': duration,
                    'duration': freeze_duration
                })
                print(
                    f"检测到冻结: {self.format_time(high_similarity_start)} - {self.format_time(duration)} (时长: {freeze_duration:.2f}s)")

        cap.release()
        return self.freeze_segments

    def print_results(self):
        """打印检测结果"""
        print("\n" + "=" * 60)
        print("冻结检测结果:")
        print("=" * 60)

        if not self.freeze_segments:
            print("未检测到画面冻结")
        else:
            print(f"共检测到 {len(self.freeze_segments)} 个冻结片段:")
            total_freeze_time = 0

            for i, segment in enumerate(self.freeze_segments, 1):
                start_time_str = self.format_time(segment['start_time'])
                end_time_str = self.format_time(segment['end_time'])

                print(f"{i}. {start_time_str} - {end_time_str} "
                      f"(时长: {segment['duration']:.2f}s)")

                total_freeze_time += segment['duration']

            total_freeze_str = self.format_time(total_freeze_time)
            print(f"\n总冻结时长: {total_freeze_str}")

    def save_results(self, output_file, original_video_path):
        """保存结果到文件"""
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"原始视频文件: {original_video_path}\n")
            f.write(f"目标帧率: {self.target_fps}fps\n")
            f.write(f"检测参数: 相似度阈值={self.similarity_threshold}, 最小冻结时长={self.min_freeze_duration}s\n")
            f.write(f"检测时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            if not self.freeze_segments:
                f.write("未检测到画面冻结\n")
            else:
                f.write(f"共检测到 {len(self.freeze_segments)} 个冻结片段:\n\n")
                total_freeze_time = 0

                for i, segment in enumerate(self.freeze_segments, 1):
                    start_time_str = self.format_time(segment['start_time'])
                    end_time_str = self.format_time(segment['end_time'])

                    f.write(f"{i}. {start_time_str} - {end_time_str} "
                            f"(时长: {segment['duration']:.2f}s)\n")

                    total_freeze_time += segment['duration']

                total_freeze_str = self.format_time(total_freeze_time)
                f.write(f"\n总冻结时长: {total_freeze_str}\n")

    def process_video(self, video_path, output_file=None):
        """
        完整的视频处理流程：检测帧率 -> 转换帧率（如需要）-> 检测冻结

        Args:
            video_path: 输入视频文件路径
            output_file: 输出结果文件路径（可选）

        Returns:
            freeze_segments: 冻结片段列表
        """
        print("=" * 60)
        print("视频处理开始")
        print("=" * 60)

        # 检查ffmpeg是否可用
        if not self.check_ffmpeg():
            raise RuntimeError("未找到ffmpeg。请先安装ffmpeg。")

        # 获取原始视频信息
        print(f"分析视频文件: {video_path}")
        video_info = self.get_video_info(video_path)

        if not video_info:
            raise ValueError("无法获取视频信息")

        current_fps = video_info['fps']
        print(f"原始视频信息:")
        print(f"  分辨率: {video_info['width']}x{video_info['height']}")
        print(f"  当前帧率: {current_fps:.2f}fps")
        print(f"  时长: {video_info['duration']:.2f}秒")
        print(f"  总帧数: {video_info['total_frames']}")

        # 检查是否需要转换帧率
        needs_convert, final_fps = self.needs_conversion(current_fps)

        if needs_convert:
            print(f"\n当前帧率 {current_fps:.2f}fps 不是目标帧率 {self.target_fps}fps，需要转换")

            # 创建临时文件用于转换后的视频
            with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_file:
                temp_video_path = temp_file.name

            try:
                # 转换帧率
                if not self.convert_fps(video_path, temp_video_path, self.target_fps):
                    raise RuntimeError("视频帧率转换失败")

                # 使用转换后的视频进行冻结检测
                video_for_detection = temp_video_path
                print(f"使用转换后的视频进行冻结检测（{self.target_fps}fps）")

            except Exception as e:
                # 清理临时文件
                if os.path.exists(temp_video_path):
                    os.unlink(temp_video_path)
                raise e
        else:
            print(f"\n当前帧率 {current_fps:.2f}fps 完全匹配目标帧率 {self.target_fps}fps，直接进行冻结检测")
            video_for_detection = video_path
            temp_video_path = None

        try:
            # 进行冻结检测
            freeze_segments = self.detect_freeze(video_for_detection)

            # 输出结果
            self.print_results()

            # 保存结果到文件
            if output_file:
                self.save_results(output_file, video_path)
                print(f"\n结果已保存到: {output_file}")

            return freeze_segments

        finally:
            # 清理临时文件
            if temp_video_path and os.path.exists(temp_video_path):
                os.unlink(temp_video_path)
                print(f"已清理临时文件")

    def needs_conversion(self, current_fps):
        """判断是否需要转换帧率"""
        # 允许小范围误差（±0.1fps）
        tolerance = 0.1

        # 判断当前帧率是否与目标帧率相同
        if abs(current_fps - self.target_fps) <= tolerance:
            return False, current_fps

        return True, self.target_fps

    def convert_fps(self, input_file, output_file, target_fps, quality='medium'):
        """转换视频帧率"""
        quality_settings = {
            'low': {'crf': '28', 'preset': 'fast'},
            'medium': {'crf': '23', 'preset': 'medium'},
            'high': {'crf': '18', 'preset': 'slow'}
        }

        settings = quality_settings.get(quality, quality_settings['medium'])

        cmd = [
            'ffmpeg',
            '-i', input_file,
            '-r', str(target_fps),
            '-c:v', 'libx264',
            '-crf', settings['crf'],
            '-preset', settings['preset'],
            '-c:a', 'aac',
            '-b:a', '128k',
            '-movflags', '+faststart',
            '-y',
            output_file
        ]

        try:
            process = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            return True

        except subprocess.CalledProcessError as e:
            print(f"转换失败: {e}")
            return False

    def detect_freeze(self, video_path):
        """检测视频中的冻结片段"""
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")

        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps

        print(f"冻结检测视频信息: {total_frames} 帧, {fps:.2f} FPS, 时长 {self.format_time(duration)}")

        # 读取第一帧
        ret, prev_frame = cap.read()
        if not ret:
            raise ValueError("无法读取视频帧")

        frame_count = 1
        high_similarity_start = None
        self.freeze_segments = []

        while True:
            ret, current_frame = cap.read()
            if not ret:
                break

            # 计算当前帧与前一帧的相似度
            similarity = self.calculate_frame_similarity(prev_frame, current_frame)
            current_time = frame_count / fps

            # 检测冻结开始
            if similarity > self.similarity_threshold:
                if high_similarity_start is None:
                    high_similarity_start = current_time
            else:
                # 相似度降低，检查是否需要记录冻结片段
                if high_similarity_start is not None:
                    freeze_duration = current_time - high_similarity_start
                    if freeze_duration >= self.min_freeze_duration:
                        self.freeze_segments.append({
                            'start_time': high_similarity_start,
                            'end_time': current_time,
                            'duration': freeze_duration
                        })
                        print(
                            f"检测到冻结: {self.format_time(high_similarity_start)} - {self.format_time(current_time)} (时长: {freeze_duration:.2f}s)")

                high_similarity_start = None

            prev_frame = current_frame.copy()
            frame_count += 1

        # 处理视频结束时仍在冻结状态的情况
        if high_similarity_start is not None:
            freeze_duration = duration - high_similarity_start
            if freeze_duration >= self.min_freeze_duration:
                self.freeze_segments.append({
                    'start_time': high_similarity_start,
                    'end_time': duration,
                    'duration': freeze_duration
                })
                print(
                    f"检测到冻结: {self.format_time(high_similarity_start)} - {self.format_time(duration)} (时长: {freeze_duration:.2f}s)")

        cap.release()
        return self.freeze_segments

    def print_results(self):
        """打印检测结果"""
        print("\n" + "=" * 60)
        print("冻结检测结果:")
        print("=" * 60)

        if not self.freeze_segments:
            print("未检测到画面冻结")
        else:
            print(f"共检测到 {len(self.freeze_segments)} 个冻结片段:")
            total_freeze_time = 0

            for i, segment in enumerate(self.freeze_segments, 1):
                start_time_str = self.format_time(segment['start_time'])
                end_time_str = self.format_time(segment['end_time'])

                print(f"{i}. {start_time_str} - {end_time_str} "
                      f"(时长: {segment['duration']:.2f}s)")

                total_freeze_time += segment['duration']

            total_freeze_str = self.format_time(total_freeze_time)
            print(f"\n总冻结时长: {total_freeze_str}")


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="检测视频帧率并转换，然后检测冻结片段",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python detector.py test.mp4 -f 10
  python detector.py test.mp4 -f 20 -t 0.98
  python detector.py test.mp4 -f 30 -t 0.95 -d 2.0
  python detector.py test.mp4 -f 20 -t 0.98 -d 0.5 -o result.txt

目标帧率选项:
  10fps - 低帧率，适合快速检测
  20fps - 中等帧率，平衡速度和精度
  30fps - 高帧率，更精确的检测
        """
    )

    parser.add_argument(
        "video_path",
        help="视频文件路径"
    )

    parser.add_argument(
        "-f", "--fps",
        type=int,
        choices=[10, 20, 30],
        default=20,
        help="目标帧率，必须是10、20或30之一 (默认: 20)"
    )

    parser.add_argument(
        "-t", "--threshold",
        type=float,
        default=0.95,
        help="相似度阈值 (0-1，默认: 0.95)"
    )

    parser.add_argument(
        "-d", "--duration",
        type=float,
        default=1.0,
        help="最小冻结时长（秒，默认: 1.0）"
    )

    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="输出结果文件路径（可选）"
    )

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_arguments()

    # 参数验证
    if not (0 <= args.threshold <= 1):
        print("错误: 相似度阈值必须在 0-1 之间")
        return

    if args.duration <= 0:
        print("错误: 最小冻结时长必须大于 0")
        return

    # 检查输入文件是否存在
    if not Path(args.video_path).exists():
        print(f"错误: 找不到视频文件 '{args.video_path}'")
        return

    # 创建处理器
    processor = IntegratedVideoProcessor(
        similarity_threshold=args.threshold,
        min_freeze_duration=args.duration,
        target_fps=args.fps
    )

    print(f"视频文件: {args.video_path}")
    print(f"目标帧率: {args.fps}fps")

    try:
        # 开始完整处理流程
        start_time = time.time()
        freeze_segments = processor.process_video(
            video_path=args.video_path,
            output_file=args.output
        )

        end_time = time.time()
        processing_time = end_time - start_time

        # 最终摘要
        print("\n" + "=" * 60)
        print("处理完成摘要:")
        print("=" * 60)
        print(f"处理耗时: {processing_time:.2f} 秒")

        if freeze_segments:
            print(f"✓ 发现 {len(freeze_segments)} 个冻结片段")
            total_freeze_time = sum(segment['duration'] for segment in freeze_segments)
            print(f"✓ 总冻结时长: {processor.format_time(total_freeze_time)}")
            if args.output:
                print(f"✓ 结果已保存到: {args.output}")
        else:
            print("✓ 未发现画面冻结")

    except FileNotFoundError:
        print(f"错误: 找不到视频文件 '{args.video_path}'")
    except RuntimeError as e:
        print(f"运行时错误: {e}")
        if "ffmpeg" in str(e):
            print("安装方法:")
            print("  Windows: 下载 https://ffmpeg.org/download.html")
            print("  macOS: brew install ffmpeg")
            print("  Ubuntu: sudo apt install ffmpeg")
    except Exception as e:
        print(f"处理过程中出现错误: {e}")


if __name__ == "__main__":
    main()