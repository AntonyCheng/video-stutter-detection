"""
优化版OpenCV视频卡顿检测器
多维度检测算法，提高准确性并评估卡顿严重程度
"""

import sys
import cv2
import numpy as np
from collections import deque
import os
from datetime import datetime


class AdvancedStutterDetector:
    def __init__(self):
        # 检测参数
        self.similarity_threshold = 0.95  # 相似度阈值
        self.min_stutter_duration = 0.3   # 最小卡顿持续时间
        self.motion_threshold = 2.0       # 运动阈值
        self.edge_threshold = 0.98        # 边缘相似度阈值

        # 滑动窗口参数
        self.window_size = 5              # 滑动窗口大小
        self.consecutive_threshold = 3    # 连续相似帧阈值

        # 严重程度评估参数
        self.severity_thresholds = {
            'light': 0.5,    # 轻微卡顿
            'moderate': 1.5,  # 中等卡顿
            'severe': 3.0     # 严重卡顿
        }

    def detect_stutters(self, video_path):
        """检测视频卡顿"""
        print(f"正在分析视频: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"错误: 无法打开视频文件 {video_path}")
            return []

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps

        print(f"视频信息:")
        print(f"  总帧数: {frame_count}")
        print(f"  帧率: {fps:.2f} FPS")
        print(f"  时长: {duration:.2f}秒")
        print("-" * 40)

        stutter_segments = []
        frame_buffer = deque(maxlen=self.window_size)
        frame_idx = 0

        # 卡顿检测状态
        in_stutter = False
        stutter_start_time = 0
        stutter_start_frame = 0
        consecutive_similar_count = 0
        stutter_metrics = []  # 存储卡顿期间的指标

        print("开始逐帧分析...")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            current_time = frame_idx / fps
            frame_buffer.append(frame)

            if len(frame_buffer) >= 2:
                # 多维度相似性检测
                is_similar = self.is_frame_similar_advanced(
                    frame_buffer[-2], frame_buffer[-1]
                )

                if is_similar:
                    consecutive_similar_count += 1

                    if not in_stutter and consecutive_similar_count >= self.consecutive_threshold:
                        # 开始卡顿
                        in_stutter = True
                        stutter_start_time = (frame_idx - consecutive_similar_count) / fps
                        stutter_start_frame = frame_idx - consecutive_similar_count
                        stutter_metrics = []

                    if in_stutter:
                        # 收集卡顿期间的指标
                        metrics = self.calculate_frame_metrics(frame_buffer[-2], frame_buffer[-1])
                        stutter_metrics.append(metrics)
                else:
                    if in_stutter and consecutive_similar_count > 0:
                        # 卡顿可能结束，检查持续时间
                        stutter_duration = current_time - stutter_start_time
                        if stutter_duration >= self.min_stutter_duration:
                            severity = self.calculate_severity(stutter_duration, stutter_metrics)
                            stutter_segments.append({
                                'start_time': stutter_start_time,
                                'end_time': current_time,
                                'duration': stutter_duration,
                                'start_frame': stutter_start_frame,
                                'end_frame': frame_idx,
                                'severity': severity,
                                'severity_score': self.get_severity_score(severity),
                                'metrics': stutter_metrics
                            })
                        in_stutter = False
                        stutter_metrics = []

                    consecutive_similar_count = 0

            frame_idx += 1

            # 显示进度
            if frame_idx % 300 == 0:
                progress = (frame_idx / frame_count) * 100
                print(f"分析进度: {progress:.1f}% ({frame_idx}/{frame_count})")

        # 处理视频结束时仍在卡顿的情况
        if in_stutter:
            stutter_duration = (frame_count - stutter_start_frame) / fps
            if stutter_duration >= self.min_stutter_duration:
                severity = self.calculate_severity(stutter_duration, stutter_metrics)
                stutter_segments.append({
                    'start_time': stutter_start_time,
                    'end_time': frame_count / fps,
                    'duration': stutter_duration,
                    'start_frame': stutter_start_frame,
                    'end_frame': frame_count,
                    'severity': severity,
                    'severity_score': self.get_severity_score(severity),
                    'metrics': stutter_metrics
                })

        cap.release()
        return stutter_segments

    def is_frame_similar_advanced(self, frame1, frame2):
        """多维度帧相似性检测"""
        # 1. 基础相似度检测
        basic_similarity = self.calculate_similarity(frame1, frame2)

        # 2. 边缘检测相似度
        edge_similarity = self.calculate_edge_similarity(frame1, frame2)

        # 3. 运动检测
        motion_magnitude = self.calculate_motion(frame1, frame2)

        # 4. 直方图相似度
        hist_similarity = self.calculate_histogram_similarity(frame1, frame2)

        # 综合判断
        is_similar = (
            basic_similarity > self.similarity_threshold and
            edge_similarity > self.edge_threshold and
            motion_magnitude < self.motion_threshold and
            hist_similarity > 0.95
        )

        return is_similar

    def calculate_similarity(self, frame1, frame2):
        """计算基础相似度"""
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # 使用结构相似性指数(SSIM)的简化版本
        diff = cv2.absdiff(gray1, gray2)
        mean_diff = diff.mean()
        similarity = 1.0 - (mean_diff / 255.0)
        return similarity

    def calculate_edge_similarity(self, frame1, frame2):
        """计算边缘相似度"""
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # Canny边缘检测
        edges1 = cv2.Canny(gray1, 50, 150)
        edges2 = cv2.Canny(gray2, 50, 150)

        # 计算边缘相似度
        diff = cv2.absdiff(edges1, edges2)
        similarity = 1.0 - (diff.mean() / 255.0)
        return similarity

    def calculate_motion(self, frame1, frame2):
        """计算帧间运动幅度"""
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # 计算光流
        flow = cv2.calcOpticalFlowPyrLK(
            gray1, gray2,
            np.array([[x, y] for x in range(0, gray1.shape[1], 20)
                     for y in range(0, gray1.shape[0], 20)], dtype=np.float32).reshape(-1, 1, 2),
            None
        )[0]

        if flow is not None and len(flow) > 0:
            # 计算运动向量的平均幅度
            motion_vectors = flow.reshape(-1, 2)
            motion_magnitude = np.mean(np.linalg.norm(motion_vectors, axis=1))
            return motion_magnitude
        return 0

    def calculate_histogram_similarity(self, frame1, frame2):
        """计算直方图相似度"""
        # 转换为HSV色彩空间
        hsv1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2HSV)
        hsv2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2HSV)

        # 计算直方图
        hist1 = cv2.calcHist([hsv1], [0, 1, 2], None, [50, 60, 60], [0, 180, 0, 256, 0, 256])
        hist2 = cv2.calcHist([hsv2], [0, 1, 2], None, [50, 60, 60], [0, 180, 0, 256, 0, 256])

        # 使用相关性比较直方图
        correlation = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        return correlation

    def calculate_frame_metrics(self, frame1, frame2):
        """计算帧间详细指标"""
        return {
            'similarity': self.calculate_similarity(frame1, frame2),
            'edge_similarity': self.calculate_edge_similarity(frame1, frame2),
            'motion': self.calculate_motion(frame1, frame2),
            'hist_similarity': self.calculate_histogram_similarity(frame1, frame2)
        }

    def calculate_severity(self, duration, metrics_list):
        """计算卡顿严重程度"""
        if not metrics_list:
            return 'unknown'

        # 基于持续时间的基础评分
        duration_score = duration

        # 基于相似度的评分（相似度越高，卡顿越严重）
        avg_similarity = np.mean([m['similarity'] for m in metrics_list])
        similarity_score = (avg_similarity - 0.9) * 10  # 归一化到0-1

        # 基于运动的评分（运动越少，卡顿越严重）
        avg_motion = np.mean([m['motion'] for m in metrics_list])
        motion_score = max(0, (2.0 - avg_motion) / 2.0)  # 归一化到0-1

        # 综合评分
        total_score = duration_score + similarity_score + motion_score

        if total_score < self.severity_thresholds['light']:
            return 'light'
        elif total_score < self.severity_thresholds['moderate']:
            return 'moderate'
        elif total_score < self.severity_thresholds['severe']:
            return 'severe'
        else:
            return 'critical'

    def get_severity_score(self, severity):
        """获取严重程度数值评分"""
        severity_scores = {
            'light': 1,
            'moderate': 2,
            'severe': 3,
            'critical': 4,
            'unknown': 0
        }
        return severity_scores.get(severity, 0)

    def get_severity_emoji(self, severity):
        """获取严重程度表情符号"""
        severity_emojis = {
            'light': '🟡',
            'moderate': '🟠',
            'severe': '🔴',
            'critical': '🚨',
            'unknown': '❓'
        }
        return severity_emojis.get(severity, '❓')

    def get_severity_description(self, severity):
        """获取严重程度描述"""
        descriptions = {
            'light': '轻微卡顿',
            'moderate': '中等卡顿',
            'severe': '严重卡顿',
            'critical': '极严重卡顿',
            'unknown': '未知程度'
        }
        return descriptions.get(severity, '未知程度')

    def format_time(self, seconds):
        """格式化时间为 时:分:秒.毫秒"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"

    def print_results(self, stutter_segments, video_path):
        """打印检测结果"""
        print("\n" + "="*60)
        print("视频卡顿检测结果")
        print("="*60)
        print(f"文件: {video_path}")

        if not stutter_segments:
            print("✅未检测到明显卡顿现象")
            return

        # 按严重程度统计
        severity_stats = {}
        total_stutter_time = 0

        for segment in stutter_segments:
            severity = segment['severity']
            total_stutter_time += segment['duration']

            if severity not in severity_stats:
                severity_stats[severity] = {'count': 0, 'total_time': 0}
            severity_stats[severity]['count'] += 1
            severity_stats[severity]['total_time'] += segment['duration']

        print(f"⚠️检测到 {len(stutter_segments)} 个卡顿片段:")
        print("-" * 60)

        # 显示严重程度统计
        print("📊严重程度统计:")
        for severity in ['light', 'moderate', 'severe', 'critical']:
            if severity in severity_stats:
                stats = severity_stats[severity]
                emoji = self.get_severity_emoji(severity)
                desc = self.get_severity_description(severity)
                print(f"  {emoji} {desc}: {stats['count']}个 (总时长: {stats['total_time']:.3f}秒)")
        print()

        # 显示详细信息
        print("📋详细卡顿信息:")
        print("-" * 60)

        for i, segment in enumerate(stutter_segments, 1):
            start_str = self.format_time(segment['start_time'])
            end_str = self.format_time(segment['end_time'])
            duration = segment['duration']
            severity = segment['severity']
            emoji = self.get_severity_emoji(severity)
            desc = self.get_severity_description(severity)

            print(f"卡顿片段 #{i}: {emoji} {desc}")
            print(f"  ⏰时间: {start_str} → {end_str}")
            print(f"  ⏱️持续: {duration:.3f}秒")
            print(f"  🎞️帧数: {segment['start_frame']} → {segment['end_frame']}")
            print(f"  📍精确时间: {segment['start_time']:.3f}s - {segment['end_time']:.3f}s")
            print(f"  📊严重程度评分: {segment['severity_score']}/4")

            # 显示技术指标
            if segment['metrics']:
                avg_metrics = {
                    'similarity': np.mean([m['similarity'] for m in segment['metrics']]),
                    'edge_similarity': np.mean([m['edge_similarity'] for m in segment['metrics']]),
                    'motion': np.mean([m['motion'] for m in segment['metrics']]),
                    'hist_similarity': np.mean([m['hist_similarity'] for m in segment['metrics']])
                }
                print(f"  🔍技术指标:")
                print(f"    相似度: {avg_metrics['similarity']:.3f}")
                print(f"    边缘相似度: {avg_metrics['edge_similarity']:.3f}")
                print(f"    运动幅度: {avg_metrics['motion']:.3f}")
                print(f"    直方图相似度: {avg_metrics['hist_similarity']:.3f}")
            print()

        print(f"📈总结:")
        print(f"  总卡顿时间: {total_stutter_time:.3f}秒")
        print(f"  卡顿片段数: {len(stutter_segments)}个")
        print(f"  平均卡顿时长: {total_stutter_time / len(stutter_segments):.3f}秒")

        # 计算卡顿密度
        cap = cv2.VideoCapture(video_path)
        total_duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        stutter_density = (total_stutter_time / total_duration) * 100
        print(f"  卡顿密度: {stutter_density:.2f}%")

        # 保存结果到文件
        self.save_to_file(stutter_segments, video_path, total_stutter_time, severity_stats)

    def save_to_file(self, stutter_segments, video_path, total_time, severity_stats):
        """保存结果到文件"""
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        output_file = f"{base_name}_高级卡顿检测报告.txt"

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("视频卡顿检测报告 (高级版)\n")
            f.write("=" * 40 + "\n")
            f.write(f"视频文件: {video_path}\n")
            f.write(f"检测时间: {self.get_current_time()}\n")
            f.write(f"检测算法: 多维度相似性分析\n\n")

            if not stutter_segments:
                f.write("检测结果: 未发现明显卡顿现象\n")
            else:
                f.write(f"检测结果: 发现 {len(stutter_segments)} 个卡顿片段\n")
                f.write(f"总卡顿时间: {total_time:.3f}秒\n\n")

                # 严重程度统计
                f.write("严重程度统计:\n")
                f.write("-" * 30 + "\n")
                for severity in ['light', 'moderate', 'severe', 'critical']:
                    if severity in severity_stats:
                        stats = severity_stats[severity]
                        desc = self.get_severity_description(severity)
                        f.write(f"{desc}: {stats['count']}个 (总时长: {stats['total_time']:.3f}秒)\n")
                f.write("\n")

                f.write("详细信息:\n")
                f.write("-" * 30 + "\n")

                for i, segment in enumerate(stutter_segments, 1):
                    desc = self.get_severity_description(segment['severity'])
                    f.write(f"卡顿片段 #{i}: {desc}\n")
                    f.write(f"  开始时间: {self.format_time(segment['start_time'])}\n")
                    f.write(f"  结束时间: {self.format_time(segment['end_time'])}\n")
                    f.write(f"  持续时长: {segment['duration']:.3f}秒\n")
                    f.write(f"  严重程度评分: {segment['severity_score']}/4\n")
                    f.write(f"  精确时间: {segment['start_time']:.3f}s - {segment['end_time']:.3f}s\n")

                    if segment['metrics']:
                        avg_metrics = {
                            'similarity': np.mean([m['similarity'] for m in segment['metrics']]),
                            'edge_similarity': np.mean([m['edge_similarity'] for m in segment['metrics']]),
                            'motion': np.mean([m['motion'] for m in segment['metrics']]),
                            'hist_similarity': np.mean([m['hist_similarity'] for m in segment['metrics']])
                        }
                        f.write(f"  技术指标:\n")
                        f.write(f"    相似度: {avg_metrics['similarity']:.3f}\n")
                        f.write(f"    边缘相似度: {avg_metrics['edge_similarity']:.3f}\n")
                        f.write(f"    运动幅度: {avg_metrics['motion']:.3f}\n")
                        f.write(f"    直方图相似度: {avg_metrics['hist_similarity']:.3f}\n")
                    f.write("\n")

        print(f"📁检测报告已保存到: {output_file}")

    def get_current_time(self):
        """获取当前时间字符串"""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def main():
    if len(sys.argv) != 2:
        print("使用方法:")
        print(f"  python {sys.argv[0]} <视频文件路径>")
        print("\n示例:")
        print(f"  python {sys.argv[0]} test.mp4")
        print("\n新功能:")
        print("  ✅ 多维度检测算法，提高准确性")
        print("  ✅ 卡顿严重程度评估 (轻微/中等/严重/极严重)")
        print("  ✅ 详细技术指标分析")
        print("  ✅ 卡顿密度统计")
        sys.exit(1)

    video_path = sys.argv[1]

    # 检查文件是否存在
    if not os.path.exists(video_path):
        print(f"错误: 文件不存在 - {video_path}")
        sys.exit(1)

    # 创建检测器并开始检测
    detector = AdvancedStutterDetector()
    stutter_segments = detector.detect_stutters(video_path)
    detector.print_results(stutter_segments, video_path)

if __name__ == "__main__":
    main()
