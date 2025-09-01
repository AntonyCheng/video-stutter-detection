"""
视频卡顿检测工具
用于检测本地视频和手机录屏视频的卡顿情况
"""

import cv2
import numpy as np
import argparse
import os
import sys
from collections import deque
import matplotlib.pyplot as plt
from datetime import datetime
import json


class VideoStutterDetector:
    """视频卡顿检测器基类"""

    def __init__(self, video_path, is_screen_recording=False):
        """
        初始化检测器

        Args:
            video_path: 视频文件路径
            is_screen_recording: 是否为手机录屏视频
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        self.video_path = video_path
        self.is_screen_recording = is_screen_recording
        self.cap = cv2.VideoCapture(video_path)

        # 获取视频基本信息
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 检测参数
        self.freeze_threshold = 0.95 if is_screen_recording else 0.98  # 录屏视频阈值更低
        self.min_freeze_duration = 0.05 if is_screen_recording else 0.1  # 最小卡顿时长(秒)
        self.block_size = 64  # 用于局部检测的块大小

        # 结果存储
        self.stutter_events = []
        self.frame_metrics = []
        self.network_lag_patterns = []

        print(f"\n=== 视频信息 ===")
        print(f"文件: {os.path.basename(video_path)}")
        print(f"分辨率: {self.width}x{self.height}")
        print(f"帧率: {self.fps:.2f} FPS")
        print(f"总帧数: {self.frame_count}")
        print(f"时长: {self.frame_count / self.fps:.2f} 秒")
        print(f"模式: {'手机录屏检测' if is_screen_recording else '普通视频检测'}")
        print("")

    def detect_stutters(self):
        """主检测函数"""
        print("开始分析视频卡顿...")

        prev_frame = None
        freeze_start = None
        freeze_frames = 0
        frame_idx = 0

        # 用于计算移动平均的队列
        similarity_queue = deque(maxlen=5)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            if prev_frame is not None:
                # 计算帧间相似度
                similarity = self._calculate_similarity(prev_frame, frame)
                similarity_queue.append(similarity)

                # 使用移动平均平滑相似度
                avg_similarity = np.mean(similarity_queue) if len(similarity_queue) > 0 else similarity

                # 如果是录屏视频，进行额外的网络卡顿检测
                network_lag = False
                if self.is_screen_recording:
                    network_lag = self._detect_network_lag(prev_frame, frame, frame_idx)

                # 记录指标
                self.frame_metrics.append({
                    'frame': frame_idx,
                    'similarity': similarity,
                    'avg_similarity': avg_similarity,
                    'network_lag': network_lag
                })

                # 检测卡顿
                if avg_similarity > self.freeze_threshold or network_lag:
                    if freeze_start is None:
                        freeze_start = frame_idx
                    freeze_frames += 1
                else:
                    if freeze_start is not None:
                        # 卡顿结束，记录事件
                        duration = freeze_frames / self.fps
                        if duration >= self.min_freeze_duration:
                            self.stutter_events.append({
                                'start_frame': freeze_start,
                                'end_frame': frame_idx - 1,
                                'duration': duration,
                                'start_time': freeze_start / self.fps,
                                'end_time': (frame_idx - 1) / self.fps,
                                'severity': self._calculate_severity(duration),
                                'type': 'network' if network_lag else 'freeze'
                            })
                        freeze_start = None
                        freeze_frames = 0

            prev_frame = frame.copy()
            frame_idx += 1

            # 显示进度
            if frame_idx % 100 == 0:
                progress = (frame_idx / self.frame_count) * 100
                print(f"进度: {progress:.1f}% ({frame_idx}/{self.frame_count})")

        # 检查最后一段是否有未结束的卡顿
        if freeze_start is not None:
            duration = freeze_frames / self.fps
            if duration >= self.min_freeze_duration:
                self.stutter_events.append({
                    'start_frame': freeze_start,
                    'end_frame': frame_idx - 1,
                    'duration': duration,
                    'start_time': freeze_start / self.fps,
                    'end_time': (frame_idx - 1) / self.fps,
                    'severity': self._calculate_severity(duration),
                    'type': 'freeze'
                })

        self.cap.release()
        print("分析完成！")
        return self.stutter_events

    def _calculate_similarity(self, frame1, frame2):
        """计算两帧相似度（使用多种方法综合）"""
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # 方法1：直方图比较
        hist1 = cv2.calcHist([gray1], [0], None, [256], [0, 256])
        hist2 = cv2.calcHist([gray2], [0], None, [256], [0, 256])
        hist1 = cv2.normalize(hist1, hist1).flatten()
        hist2 = cv2.normalize(hist2, hist2).flatten()
        hist_similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

        # 方法2：均方误差
        mse = np.mean((gray1.astype(float) - gray2.astype(float)) ** 2)
        mse_similarity = 1 / (1 + mse / 1000)  # 归一化到0-1

        # 综合相似度
        similarity = (hist_similarity * 0.7 + mse_similarity * 0.3)

        return similarity

    def _detect_network_lag(self, prev_frame, curr_frame, frame_idx):
        """检测网络延迟导致的卡顿（针对录屏视频）"""
        if not self.is_screen_recording:
            return False

        # 检测局部更新（网络卡顿的特征）
        diff_map = cv2.absdiff(prev_frame, curr_frame)
        gray_diff = cv2.cvtColor(diff_map, cv2.COLOR_BGR2GRAY)

        # 将差异图分块分析
        h, w = gray_diff.shape
        block_changes = []

        for y in range(0, h - self.block_size, self.block_size):
            for x in range(0, w - self.block_size, self.block_size):
                block = gray_diff[y:y + self.block_size, x:x + self.block_size]
                block_change = np.mean(block)
                block_changes.append(block_change)

        if len(block_changes) > 0:
            # 计算块变化的标准差
            std_change = np.std(block_changes)
            mean_change = np.mean(block_changes)

            # 如果部分块有显著变化而其他块没有，可能是网络卡顿
            if std_change > 15 and mean_change > 5:
                self.network_lag_patterns.append({
                    'frame': frame_idx,
                    'std_change': std_change,
                    'mean_change': mean_change
                })
                return True

        return False

    def _calculate_severity(self, duration):
        """计算卡顿严重程度"""
        if self.is_screen_recording:
            # 录屏视频的严重程度判定更严格
            if duration < 0.1:
                return "轻微"
            elif duration < 0.3:
                return "中等"
            else:
                return "严重"
        else:
            if duration < 0.2:
                return "轻微"
            elif duration < 0.5:
                return "中等"
            else:
                return "严重"

    def generate_report(self, save_plot=True):
        """生成检测报告"""
        print("\n" + "=" * 50)
        print("视频卡顿检测报告")
        print("=" * 50)
        print(f"检测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"视频文件: {os.path.basename(self.video_path)}")
        print(f"视频时长: {self.frame_count / self.fps:.2f} 秒")
        print(f"检测模式: {'手机录屏' if self.is_screen_recording else '普通视频'}")
        print(f"\n检测结果:")
        print(f"  - 卡顿次数: {len(self.stutter_events)}")

        if self.stutter_events:
            total_stutter_time = sum(e['duration'] for e in self.stutter_events)
            print(f"  - 总卡顿时长: {total_stutter_time:.3f} 秒")
            print(f"  - 卡顿占比: {(total_stutter_time / (self.frame_count / self.fps)) * 100:.2f}%")

            # 按严重程度统计
            severity_count = {'轻微': 0, '中等': 0, '严重': 0}
            for event in self.stutter_events:
                severity_count[event['severity']] += 1

            print(f"\n严重程度分布:")
            for severity, count in severity_count.items():
                if count > 0:
                    print(f"  - {severity}: {count} 次")

            print(f"\n详细卡顿列表:")
            print("-" * 50)
            for i, event in enumerate(self.stutter_events, 1):
                print(f"\n卡顿 #{i}:")
                print(f"  时间范围: {event['start_time']:.2f}s - {event['end_time']:.2f}s")
                print(f"  持续时间: {event['duration']:.3f} 秒")
                print(f"  严重程度: {event['severity']}")
                if self.is_screen_recording:
                    print(f"  类型: {'网络卡顿' if event['type'] == 'network' else '画面冻结'}")
        else:
            print("  未检测到明显卡顿")

        print("\n" + "=" * 50)

        # 绘制可视化图表
        if save_plot:
            self._plot_results()

        # 保存JSON报告
        self._save_json_report()

    def _plot_results(self):
        """可视化检测结果"""
        if not self.frame_metrics:
            print("没有数据可以绘制")
            return

        print("\n正在生成可视化图表...")

        frames = [m['frame'] for m in self.frame_metrics]
        similarities = [m['similarity'] for m in self.frame_metrics]
        times = [f / self.fps for f in frames]  # 转换为时间（秒）

        plt.figure(figsize=(14, 8))

        # 图1：相似度曲线
        plt.subplot(3, 1, 1)
        plt.plot(times, similarities, 'b-', alpha=0.6, linewidth=0.5, label='帧间相似度')
        plt.axhline(y=self.freeze_threshold, color='r', linestyle='--',
                    label=f'卡顿阈值 ({self.freeze_threshold})', linewidth=1)

        # 标记卡顿区域
        for event in self.stutter_events:
            color = 'red' if event['severity'] == '严重' else 'orange' if event['severity'] == '中等' else 'yellow'
            plt.axvspan(event['start_time'], event['end_time'],
                        alpha=0.3, color=color)

        plt.xlabel('时间 (秒)')
        plt.ylabel('相似度')
        plt.title('帧间相似度分析')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.ylim([0, 1.05])

        # 图2：卡顿分布
        plt.subplot(3, 1, 2)
        if self.stutter_events:
            for event in self.stutter_events:
                color = 'red' if event['severity'] == '严重' else 'orange' if event['severity'] == '中等' else 'yellow'
                plt.bar(event['start_time'], event['duration'],
                        width=event['duration'], color=color, alpha=0.7,
                        edgecolor='black', linewidth=0.5)

            plt.xlabel('时间 (秒)')
            plt.ylabel('卡顿时长 (秒)')
            plt.title('卡顿时间分布')
            plt.grid(True, alpha=0.3)
        else:
            plt.text(0.5, 0.5, '未检测到卡顿', ha='center', va='center',
                     transform=plt.gca().transAxes, fontsize=12)
            plt.title('卡顿时间分布')

        # 图3：卡顿统计
        plt.subplot(3, 1, 3)
        if self.stutter_events:
            # 统计每秒的卡顿情况
            time_bins = np.arange(0, self.frame_count / self.fps, 1)  # 每秒一个bin
            stutter_density = np.zeros(len(time_bins))

            for event in self.stutter_events:
                start_bin = int(event['start_time'])
                end_bin = min(int(event['end_time']) + 1, len(stutter_density))
                for i in range(start_bin, end_bin):
                    if i < len(stutter_density):
                        stutter_density[i] += event['duration']

            plt.bar(time_bins, stutter_density, width=0.8, color='red', alpha=0.5)
            plt.xlabel('时间 (秒)')
            plt.ylabel('卡顿累计时长 (秒)')
            plt.title('每秒卡顿累计')
            plt.grid(True, alpha=0.3)
        else:
            plt.text(0.5, 0.5, '未检测到卡顿', ha='center', va='center',
                     transform=plt.gca().transAxes, fontsize=12)
            plt.title('每秒卡顿累计')

        plt.tight_layout()

        # 保存图表
        output_name = os.path.splitext(os.path.basename(self.video_path))[0]
        plot_filename = f"{output_name}_stutter_analysis.png"
        plt.savefig(plot_filename, dpi=100, bbox_inches='tight')
        print(f"图表已保存: {plot_filename}")

        # 显示图表
        plt.show()

    def _save_json_report(self):
        """保存JSON格式的详细报告"""
        output_name = os.path.splitext(os.path.basename(self.video_path))[0]
        json_filename = f"{output_name}_stutter_report.json"

        report = {
            'video_info': {
                'filename': os.path.basename(self.video_path),
                'resolution': f"{self.width}x{self.height}",
                'fps': self.fps,
                'frame_count': self.frame_count,
                'duration': self.frame_count / self.fps,
                'is_screen_recording': self.is_screen_recording
            },
            'detection_params': {
                'freeze_threshold': self.freeze_threshold,
                'min_freeze_duration': self.min_freeze_duration
            },
            'results': {
                'total_stutters': len(self.stutter_events),
                'total_stutter_time': sum(e['duration'] for e in self.stutter_events) if self.stutter_events else 0,
                'stutter_events': self.stutter_events
            },
            'analysis_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"JSON报告已保存: {json_filename}")


def main():
    """主函数"""
    # 设置命令行参数
    parser = argparse.ArgumentParser(
        description='视频卡顿检测工具 - 检测本地视频和手机录屏视频的卡顿情况',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  检测普通视频:     python video_stutter_detector.py video.mp4
  检测手机录屏:     python video_stutter_detector.py screen_record.mp4 --screen-recording
  不显示图表:       python video_stutter_detector.py video.mp4 --no-plot
        """
    )

    parser.add_argument('video_file',
                        help='视频文件路径')
    parser.add_argument('--screen-recording', '-s',
                        action='store_true',
                        help='指定视频为手机录屏（会使用针对性的检测算法）')
    parser.add_argument('--no-plot',
                        action='store_true',
                        help='不生成可视化图表')

    args = parser.parse_args()

    # 检查文件是否存在
    if not os.path.exists(args.video_file):
        print(f"错误: 文件不存在 - {args.video_file}")
        sys.exit(1)

    # 检查文件格式
    valid_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm']
    file_ext = os.path.splitext(args.video_file)[1].lower()
    if file_ext not in valid_extensions:
        print(f"警告: 文件格式 {file_ext} 可能不被支持")
        print(f"支持的格式: {', '.join(valid_extensions)}")

    try:
        # 创建检测器
        print("\n" + "=" * 50)
        print("视频卡顿检测工具 v1.0")
        print("=" * 50)

        detector = VideoStutterDetector(
            args.video_file,
            is_screen_recording=args.screen_recording
        )

        # 执行检测
        detector.detect_stutters()

        # 生成报告
        detector.generate_report(save_plot=not args.no_plot)

        print("\n检测完成！")

    except Exception as e:
        print(f"\n错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
