"""
基于FFmpeg的视频卡顿检测器
通过分析帧时间戳检测卡顿，只依赖系统自带的json和subprocess
适用场景：视频文件损坏、编码问题、帧率不稳定
"""

import json
import os
import subprocess
import sys
from datetime import datetime


class FFmpegStutterDetector:
    def __init__(self):
        self.frame_interval_threshold = 1.5  # 帧间隔异常倍数阈值
        self.min_stutter_duration = 0.3  # 最小卡顿持续时间(秒)

    def check_ffmpeg(self):
        """检查FFmpeg是否可用"""
        try:
            subprocess.run(['ffmpeg', '-version'],
                           capture_output=True, check=True)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("❌错误: 未找到FFmpeg")
            print("请先安装FFmpeg:")
            print("  Windows: 下载 https://ffmpeg.org/download.html")
            print("  macOS: brew install ffmpeg")
            print("  Linux: sudo apt install ffmpeg")
            return False

    def get_video_info(self, video_path):
        """获取视频基本信息"""
        cmd = [
            'ffprobe', '-v', 'quiet',
            '-print_format', 'json',
            '-show_format', '-show_streams',
            video_path
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(result.stdout)

            # 找到视频流
            video_stream = None
            for stream in data.get('streams', []):
                if stream.get('codec_type') == 'video':
                    video_stream = stream
                    break

            if not video_stream:
                return None

            duration = float(data['format'].get('duration', 0))
            fps = eval(video_stream.get('avg_frame_rate', '0/1'))
            width = video_stream.get('width', 0)
            height = video_stream.get('height', 0)

            return {
                'duration': duration,
                'fps': fps,
                'width': width,
                'height': height,
                'frame_count': int(duration * fps)
            }

        except (subprocess.CalledProcessError, json.JSONDecodeError) as e:
            print(f"❌获取视频信息失败: {e}")
            return None

    def get_frame_timestamps(self, video_path):
        """获取所有帧的时间戳"""
        cmd = [
            'ffprobe', '-v', 'quiet',
            '-select_streams', 'v:0',
            '-show_entries', 'frame=pts_time',
            '-print_format', 'csv=p=0',
            video_path
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            timestamps = []

            for line in result.stdout.strip().split('\n'):
                if line and line != 'N/A':
                    try:
                        timestamp = float(line)
                        timestamps.append(timestamp)
                    except ValueError:
                        continue

            return sorted(timestamps)

        except subprocess.CalledProcessError as e:
            print(f"❌获取帧时间戳失败: {e}")
            return []

    def analyze_frame_intervals(self, timestamps):
        """分析帧间隔，检测卡顿"""
        if len(timestamps) < 10:  # 至少需要10帧来计算基准
            print("⚠️警告: 帧数太少，无法进行可靠分析")
            return []

        # 计算所有帧间隔
        intervals = []
        for i in range(1, len(timestamps)):
            interval = timestamps[i] - timestamps[i - 1]
            intervals.append(interval)

        # 计算正常帧间隔的基准值（去掉异常值后的中位数）
        sorted_intervals = sorted(intervals)
        # 去掉前后10%的极值
        trim_start = len(sorted_intervals) // 10
        trim_end = len(sorted_intervals) - trim_start
        trimmed_intervals = sorted_intervals[trim_start:trim_end]

        if not trimmed_intervals:
            trimmed_intervals = sorted_intervals

        median_interval = trimmed_intervals[len(trimmed_intervals) // 2]
        threshold_interval = median_interval * self.frame_interval_threshold

        print(f"📊帧间隔分析:")
        print(f"  正常帧间隔: {median_interval * 1000:.1f}ms")
        print(f"  异常阈值: {threshold_interval * 1000:.1f}ms")
        print(f"  总帧数: {len(timestamps)}")

        # 检测异常帧间隔
        stutter_points = []
        for i, interval in enumerate(intervals):
            if interval > threshold_interval:
                stutter_points.append({
                    'start_time': timestamps[i],
                    'end_time': timestamps[i + 1],
                    'duration': interval,
                    'severity': interval / median_interval,
                    'frame_index': i
                })

        # 合并相邻的卡顿点
        return self.merge_stutters(stutter_points)

    def merge_stutters(self, stutter_points):
        """合并相邻的卡顿片段"""
        if not stutter_points:
            return []

        merged = []
        current = stutter_points[0].copy()

        for i in range(1, len(stutter_points)):
            next_stutter = stutter_points[i]

            # 如果两个卡顿点间隔很小（小于0.5秒），则合并
            if next_stutter['start_time'] - current['end_time'] < 0.5:
                # 合并卡顿段
                current['end_time'] = next_stutter['end_time']
                current['duration'] += next_stutter['duration']
                current['severity'] = max(current['severity'], next_stutter['severity'])
            else:
                # 保存当前卡顿段（如果满足最小持续时间）
                if current['duration'] >= self.min_stutter_duration:
                    merged.append(current)
                current = next_stutter.copy()

        # 添加最后一个卡顿段
        if current['duration'] >= self.min_stutter_duration:
            merged.append(current)

        return merged

    def detect_stutters(self, video_path):
        """主检测方法"""
        print(f"正在分析视频: {video_path}")
        print("-" * 50)

        # 检查FFmpeg
        if not self.check_ffmpeg():
            return []

        # 获取视频信息
        video_info = self.get_video_info(video_path)
        if not video_info:
            return []

        print(f"📹视频信息:")
        print(f"  分辨率: {video_info['width']}×{video_info['height']}")
        print(f"  帧率: {video_info['fps']:.2f} FPS")
        print(f"  时长: {video_info['duration']:.2f}秒")
        print(f"  总帧数: {video_info['frame_count']}")
        print()

        # 获取帧时间戳
        print("🔍正在提取帧时间戳...")
        timestamps = self.get_frame_timestamps(video_path)

        if not timestamps:
            print("❌无法获取帧时间戳")
            return []

        print(f"✅成功提取 {len(timestamps)} 个时间戳")
        print()

        # 分析卡顿
        print("🔍正在分析帧间隔异常...")
        stutters = self.analyze_frame_intervals(timestamps)

        return stutters

    def format_time(self, seconds):
        """格式化时间为 时:分:秒.毫秒"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"

    def get_severity_level(self, severity):
        """根据严重程度返回等级"""
        if severity > 5:
            return "严重", "🔴"
        elif severity > 3:
            return "中等", "🟡"
        elif severity > 2:
            return "轻微", "🟠"
        else:
            return "很轻", "🟢"

    def print_results(self, stutters, video_path):
        """打印检测结果"""
        print("\n" + "=" * 60)
        print("FFmpeg 卡顿检测结果")
        print("=" * 60)
        print(f"📁 文件: {os.path.basename(video_path)}")
        print(f"📍 路径: {video_path}")

        if not stutters:
            print("✅未检测到明显卡顿现象")
            print("📊视频播放流畅度良好")
            return

        print(f"⚠️检测到 {len(stutters)} 个卡顿片段:")
        print("-" * 60)

        total_stutter_time = 0
        for i, stutter in enumerate(stutters, 1):
            start_str = self.format_time(stutter['start_time'])
            end_str = self.format_time(stutter['end_time'])
            duration = stutter['duration']
            severity = stutter['severity']
            total_stutter_time += duration

            severity_text, severity_icon = self.get_severity_level(severity)

            print(f"{severity_icon} 卡顿片段 #{i} - {severity_text}")
            print(f"   ⏰时间范围: {start_str} → {end_str}")
            print(f"   ⏱️卡顿时长: {duration * 1000:.1f}ms ({duration:.3f}秒)")
            print(f"   📊严重倍数: {severity:.2f}倍")
            print(f"   📍精确时间: {stutter['start_time']:.3f}s - {stutter['end_time']:.3f}s")
            print()

        print("📈汇总统计:")
        print(f"   总卡顿片段: {len(stutters)}个")
        print(f"   总卡顿时长: {total_stutter_time * 1000:.1f}ms ({total_stutter_time:.3f}秒)")

        # 计算卡顿占比（如果有视频时长信息）
        video_info = self.get_video_info(video_path)
        if video_info and video_info['duration'] > 0:
            stutter_ratio = (total_stutter_time / video_info['duration']) * 100
            print(f"   卡顿占比: {stutter_ratio:.2f}%")

        # 保存结果
        self.save_to_file(stutters, video_path, total_stutter_time)

    def save_to_file(self, stutters, video_path, total_time):
        """保存结果到文件"""
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        output_file = f"{base_name}_FFmpeg卡顿检测报告.txt"

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("FFmpeg 视频卡顿检测报告\n")
            f.write("=" * 40 + "\n")
            f.write(f"视频文件: {video_path}\n")
            f.write(f"检测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"检测方法: FFmpeg帧时间戳分析\n\n")

            if not stutters:
                f.write("检测结果: ✅未发现卡顿现象\n")
                f.write("视频播放流畅度良好\n")
            else:
                f.write(f"检测结果: ⚠️发现 {len(stutters)} 个卡顿片段\n")
                f.write(f"总卡顿时长: {total_time * 1000:.1f}ms ({total_time:.3f}秒)\n\n")

                # 获取视频信息计算占比
                video_info = self.get_video_info(video_path)
                if video_info and video_info['duration'] > 0:
                    stutter_ratio = (total_time / video_info['duration']) * 100
                    f.write(f"卡顿占比: {stutter_ratio:.2f}%\n\n")

                f.write("详细信息:\n")
                f.write("-" * 40 + "\n")

                for i, stutter in enumerate(stutters, 1):
                    severity_text, _ = self.get_severity_level(stutter['severity'])
                    f.write(f"卡顿片段 #{i} ({severity_text}):\n")
                    f.write(f"  开始时间: {self.format_time(stutter['start_time'])}\n")
                    f.write(f"  结束时间: {self.format_time(stutter['end_time'])}\n")
                    f.write(f"  卡顿时长: {stutter['duration'] * 1000:.1f}ms\n")
                    f.write(f"  严重倍数: {stutter['severity']:.2f}倍\n")
                    f.write(f"  精确时间: {stutter['start_time']:.3f}s - {stutter['end_time']:.3f}s\n")
                    f.write("\n")

                # 添加技术说明
                f.write("技术说明:\n")
                f.write("-" * 20 + "\n")
                f.write("本检测基于FFmpeg的帧时间戳分析，通过检测异常的帧间隔来识别卡顿。\n")
                f.write("卡顿严重程度 = 异常帧间隔 / 正常帧间隔\n")
                f.write("检测精度可达毫秒级别。\n")

        print(f"📁检测报告已保存到: {output_file}")

    def get_current_time(self):
        """获取当前时间字符串"""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def main():
    if len(sys.argv) != 2:
        print("FFmpeg视频卡顿检测工具")
        print("=" * 30)
        print("使用方法:")
        print(f"  python {sys.argv[0]} <视频文件路径>")
        print("\n示例:")
        print(f"  python {sys.argv[0]} test.mp4")
        print(f"  python {sys.argv[0]} /path/to/video.avi")
        print("\n支持格式:")
        print("  MP4, AVI, MOV, MKV, FLV, WMV 等主流视频格式")
        print("\n特点:")
        print("  • 基于FFmpeg帧时间戳分析")
        print("  • 毫秒级检测精度")
        print("  • 自动生成详细报告")
        print("  • 支持各种视频编码格式")
        sys.exit(1)

    video_path = sys.argv[1]

    # 检查文件是否存在
    if not os.path.exists(video_path):
        print(f"❌错误: 文件不存在")
        print(f"📍路径: {video_path}")
        sys.exit(1)

    print("🎬 FFmpeg视频卡顿检测工具")
    print("=" * 50)

    # 创建检测器并开始检测
    detector = FFmpegStutterDetector()
    stutters = detector.detect_stutters(video_path)
    detector.print_results(stutters, video_path)


if __name__ == "__main__":
    main()
