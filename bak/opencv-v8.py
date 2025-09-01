"""
高精度视频卡顿检测工具 v5.0
修复版：解决误判问题，提高检测准确性
"""

import argparse
import os
import sys
import warnings
from collections import deque
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple
import time

import cv2
import numpy as np
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
import matplotlib as mpl

warnings.filterwarnings('ignore')

# 解决matplotlib中文显示问题
mpl.rcParams['font.sans-serif'] = ['DejaVu Sans']
mpl.rcParams['axes.unicode_minus'] = False


@dataclass
class FrameFeatures:
    """帧特征数据类"""
    frame_idx: int
    hash_value: int
    histogram: np.ndarray
    brightness: float
    edge_density: float  # 新增：边缘密度
    color_variance: float  # 新增：颜色方差
    timestamp: float
    actual_timestamp: float


class StutterDetector:
    """视频卡顿检测器 - 修复版"""

    def __init__(self, video_path: str, is_screen_recording: bool = False, debug: bool = False):
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        self.video_path = video_path
        self.is_screen_recording = is_screen_recording
        self.debug = debug

        # 打开视频
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")

        # 获取视频基本信息
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if self.fps <= 0 or self.frame_count <= 0:
            raise ValueError("无法读取视频信息")

        # 分析视频特性
        self._analyze_video_characteristics()

        # 设置检测参数
        self._setup_parameters()

        # 结果存储
        self.stutter_events = []
        self.scene_changes = []  # 场景变化点

        self._print_video_info()

    def _analyze_video_characteristics(self):
        """分析视频特性，自动调整检测策略"""
        print("分析视频特性...")

        # 采样分析
        sample_size = min(100, self.frame_count)
        sample_interval = max(1, self.frame_count // sample_size)

        motion_scores = []
        brightness_values = []

        prev_frame = None
        for i in range(0, self.frame_count, sample_interval):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = self.cap.read()
            if not ret:
                break

            # 降采样处理
            small_frame = cv2.resize(frame, (320, 240))
            gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)

            brightness_values.append(np.mean(gray))

            if prev_frame is not None:
                # 计算帧间差异
                diff = cv2.absdiff(prev_frame, gray)
                motion_scores.append(np.mean(diff))

            prev_frame = gray

        # 重置视频位置
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # 分析结果
        if motion_scores:
            self.avg_motion = np.mean(motion_scores)
            self.motion_std = np.std(motion_scores)
            self.brightness_range = np.ptp(brightness_values)

            # 判断视频类型
            if self.avg_motion < 5:
                self.video_type = "static"  # 静态视频（如PPT录制）
            elif self.avg_motion < 15:
                self.video_type = "low_motion"  # 低运动视频
            elif self.avg_motion < 30:
                self.video_type = "normal"  # 正常视频
            else:
                self.video_type = "high_motion"  # 高运动视频

            if self.debug:
                print(f"视频类型: {self.video_type}")
                print(f"平均运动量: {self.avg_motion:.2f}")
                print(f"运动标准差: {self.motion_std:.2f}")
        else:
            self.video_type = "normal"
            self.avg_motion = 10
            self.motion_std = 5
            self.brightness_range = 50

    def _setup_parameters(self):
        """根据视频特性设置检测参数"""
        # 基础参数
        self.resize_factor = 0.5 if self.width > 1280 else 0.75
        self.hash_size = 16
        self.buffer_size = max(3, int(self.fps * 0.15))

        # 根据视频类型调整阈值
        if self.video_type == "static":
            # 静态视频（如PPT）需要极低的阈值
            self.hash_threshold = 2
            self.motion_threshold = 2.0
            self.histogram_threshold = 0.99
            self.min_stutter_duration = 0.3
            self.scene_change_threshold = 50
        elif self.video_type == "low_motion":
            # 低运动视频
            self.hash_threshold = 5
            self.motion_threshold = 5.0
            self.histogram_threshold = 0.97
            self.min_stutter_duration = 0.2
            self.scene_change_threshold = 60
        elif self.video_type == "high_motion":
            # 高运动视频
            self.hash_threshold = 15
            self.motion_threshold = 20.0
            self.histogram_threshold = 0.90
            self.min_stutter_duration = 0.1
            self.scene_change_threshold = 100
        else:
            # 正常视频
            self.hash_threshold = 10
            self.motion_threshold = 10.0
            self.histogram_threshold = 0.95
            self.min_stutter_duration = 0.15
            self.scene_change_threshold = 80

        # 录屏特殊处理
        if self.is_screen_recording:
            self.motion_threshold *= 0.7
            self.min_stutter_duration *= 0.8

        # 最小卡顿帧数
        self.min_stutter_frames = max(2, int(self.fps * self.min_stutter_duration))

        # 连续相似帧阈值
        self.max_similar_frames = int(self.fps * 2)  # 最多2秒的相似帧

        if self.debug:
            print(f"\n检测参数:")
            print(f"  视频类型: {self.video_type}")
            print(f"  运动阈值: {self.motion_threshold}")
            print(f"  哈希阈值: {self.hash_threshold}")
            print(f"  最小卡顿时长: {self.min_stutter_duration}秒")
            print(f"  最小卡顿帧数: {self.min_stutter_frames}")

    def _print_video_info(self):
        """打印视频信息"""
        print(f"\n{'=' * 60}")
        print(f"视频信息")
        print(f"{'=' * 60}")
        print(f"文件: {os.path.basename(self.video_path)}")
        print(f"分辨率: {self.width}x{self.height}")
        print(f"帧率: {self.fps:.2f} FPS")
        print(f"总帧数: {self.frame_count}")
        print(f"时长: {self._format_time(self.frame_count / self.fps)}")
        print(f"视频类型: {self.video_type}")
        print(f"检测模式: {'手机录屏' if self.is_screen_recording else '普通视频'}")
        print(f"{'=' * 60}\n")

    def _format_time(self, seconds: float) -> str:
        """格式化时间显示"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60

        if hours > 0:
            return f"{hours}小时{minutes}分{secs:.2f}秒"
        elif minutes > 0:
            return f"{minutes}分{secs:.2f}秒"
        else:
            return f"{secs:.2f}秒"

    def _compute_perceptual_hash(self, frame: np.ndarray) -> int:
        """计算感知哈希"""
        try:
            # 缩放到固定大小
            resized = cv2.resize(frame, (self.hash_size, self.hash_size))

            # 转灰度
            if len(resized.shape) == 3:
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            else:
                gray = resized

            # DCT变换
            dct = cv2.dct(np.float32(gray))
            dct_low = dct[:8, :8]

            # 计算哈希
            avg = np.mean(dct_low)
            hash_value = 0
            for i in range(8):
                for j in range(8):
                    hash_value = (hash_value << 1) | (1 if dct_low[i, j] > avg else 0)

            return hash_value
        except:
            return 0

    def _compute_frame_features(self, frame: np.ndarray, frame_idx: int) -> FrameFeatures:
        """提取帧的多维特征"""
        # 降采样
        if self.resize_factor < 1.0:
            small_frame = cv2.resize(frame, None, fx=self.resize_factor, fy=self.resize_factor)
        else:
            small_frame = frame

        # 灰度图
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)

        # 1. 哈希值
        hash_value = self._compute_perceptual_hash(small_frame)

        # 2. 直方图
        hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()

        # 3. 亮度
        brightness = np.mean(gray)

        # 4. 边缘密度
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.mean(edges) / 255.0

        # 5. 颜色方差
        color_variance = np.var(small_frame)

        return FrameFeatures(
            frame_idx=frame_idx,
            hash_value=hash_value,
            histogram=hist,
            brightness=brightness,
            edge_density=edge_density,
            color_variance=color_variance,
            timestamp=frame_idx / self.fps,
            actual_timestamp=self.cap.get(cv2.CAP_PROP_POS_MSEC)
        )

    def _detect_scene_change(self, prev_features: FrameFeatures, curr_features: FrameFeatures) -> bool:
        """检测场景变化"""
        # 亮度突变
        brightness_change = abs(curr_features.brightness - prev_features.brightness)

        # 边缘密度变化
        edge_change = abs(curr_features.edge_density - prev_features.edge_density)

        # 颜色方差变化
        color_change = abs(curr_features.color_variance - prev_features.color_variance)

        # 直方图差异
        hist_diff = cv2.compareHist(prev_features.histogram, curr_features.histogram, cv2.HISTCMP_CHISQR)

        # 综合判断
        is_scene_change = (
                brightness_change > self.scene_change_threshold or
                edge_change > 0.3 or
                color_change > 1000 or
                hist_diff > 100
        )

        return is_scene_change

    def _analyze_frame_sequence(self, features_buffer: List[FrameFeatures],
                                frames_buffer: List[np.ndarray]) -> Tuple[bool, Dict]:
        """分析帧序列是否存在卡顿"""
        if len(features_buffer) < 2:
            return False, {}

        # 检测场景变化
        for i in range(1, len(features_buffer)):
            if self._detect_scene_change(features_buffer[i - 1], features_buffer[i]):
                # 场景变化，不是卡顿
                return False, {'scene_change': True}

        # 计算帧间差异
        motion_scores = []
        hash_distances = []
        hist_similarities = []

        for i in range(1, len(features_buffer)):
            # 哈希距离
            hash_dist = bin(features_buffer[i].hash_value ^ features_buffer[i - 1].hash_value).count('1')
            hash_distances.append(hash_dist)

            # 直方图相似度
            hist_sim = cv2.compareHist(features_buffer[i].histogram,
                                       features_buffer[i - 1].histogram,
                                       cv2.HISTCMP_CORREL)
            hist_similarities.append(hist_sim)

            # 帧差
            if i < len(frames_buffer):
                gray1 = cv2.cvtColor(frames_buffer[i - 1], cv2.COLOR_BGR2GRAY)
                gray2 = cv2.cvtColor(frames_buffer[i], cv2.COLOR_BGR2GRAY)
                diff = cv2.absdiff(gray1, gray2)
                motion_scores.append(np.mean(diff))

        # 统计分析
        avg_hash_dist = np.mean(hash_distances) if hash_distances else float('inf')
        avg_hist_sim = np.mean(hist_similarities) if hist_similarities else 0
        avg_motion = np.mean(motion_scores) if motion_scores else float('inf')

        # 判断是否为卡顿
        is_stutter = False
        confidence = 0.0

        # 条件1：哈希相似且运动量低
        hash_similar = avg_hash_dist <= self.hash_threshold
        low_motion = avg_motion < self.motion_threshold
        high_hist_sim = avg_hist_sim > self.histogram_threshold

        # 需要多个条件同时满足
        conditions_met = sum([hash_similar, low_motion, high_hist_sim])

        if conditions_met >= 2:  # 至少2个条件满足
            is_stutter = True

            # 计算置信度
            confidence_scores = []
            if hash_similar:
                confidence_scores.append(1.0 - (avg_hash_dist / max(self.hash_threshold, 1)))
            if low_motion:
                confidence_scores.append(1.0 - (avg_motion / max(self.motion_threshold, 1)))
            if high_hist_sim:
                confidence_scores.append(avg_hist_sim)

            confidence = np.mean(confidence_scores) if confidence_scores else 0.5

        return is_stutter, {
            'confidence': confidence,
            'avg_motion': avg_motion,
            'avg_hash_dist': avg_hash_dist,
            'avg_hist_sim': avg_hist_sim
        }

    def detect_stutters(self):
        """主检测函数"""
        print("开始卡顿检测...")

        frame_idx = 0
        features_buffer = []
        frames_buffer = deque(maxlen=3)  # 只保留最近3帧

        # 卡顿状态
        consecutive_similar_frames = 0
        stutter_start = None
        current_stutter_confidence = []

        with tqdm(total=self.frame_count, desc="检测进度", unit="帧") as pbar:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break

                # 提取特征
                features = self._compute_frame_features(frame, frame_idx)
                features_buffer.append(features)
                frames_buffer.append(frame)

                # 保持缓冲区大小
                if len(features_buffer) > self.buffer_size:
                    features_buffer.pop(0)

                # 分析当前缓冲区
                if len(features_buffer) >= 2:
                    is_stutter, analysis = self._analyze_frame_sequence(
                        features_buffer[-2:],  # 只比较最近两帧
                        list(frames_buffer)[-2:]
                    )

                    if is_stutter and not analysis.get('scene_change', False):
                        consecutive_similar_frames += 1
                        current_stutter_confidence.append(analysis['confidence'])

                        if stutter_start is None:
                            stutter_start = frame_idx - 1
                    else:
                        # 检查是否需要记录卡顿
                        if consecutive_similar_frames >= self.min_stutter_frames:
                            # 但不能太长（避免把整个静态视频判为卡顿）
                            if consecutive_similar_frames <= self.max_similar_frames:
                                duration = consecutive_similar_frames / self.fps
                                avg_confidence = np.mean(current_stutter_confidence)

                                self.stutter_events.append({
                                    'start_frame': stutter_start,
                                    'end_frame': frame_idx - 1,
                                    'duration': duration,
                                    'start_time': stutter_start / self.fps,
                                    'end_time': (frame_idx - 1) / self.fps,
                                    'confidence': avg_confidence,
                                    'frame_count': consecutive_similar_frames
                                })

                        # 重置
                        consecutive_similar_frames = 0
                        stutter_start = None
                        current_stutter_confidence = []

                frame_idx += 1
                pbar.update(1)

        # 处理最后的卡顿
        if consecutive_similar_frames >= self.min_stutter_frames and consecutive_similar_frames <= self.max_similar_frames:
            duration = consecutive_similar_frames / self.fps
            avg_confidence = np.mean(current_stutter_confidence) if current_stutter_confidence else 0.5

            self.stutter_events.append({
                'start_frame': stutter_start,
                'end_frame': frame_idx - 1,
                'duration': duration,
                'start_time': stutter_start / self.fps,
                'end_time': (frame_idx - 1) / self.fps,
                'confidence': avg_confidence,
                'frame_count': consecutive_similar_frames
            })

        self.cap.release()

        # 后处理
        self._post_process_stutters()

        print(f"\n检测完成！发现 {len(self.stutter_events)} 处卡顿")
        return self.stutter_events

    def _post_process_stutters(self):
        """后处理：过滤和合并卡顿"""
        if not self.stutter_events:
            return

        # 过滤置信度过低的
        self.stutter_events = [e for e in self.stutter_events if e['confidence'] > 0.5]

        # 合并相邻卡顿
        if len(self.stutter_events) > 1:
            merged = []
            current = self.stutter_events[0]

            for event in self.stutter_events[1:]:
                gap = event['start_time'] - current['end_time']

                if gap < 0.5:  # 间隔小于0.5秒，合并
                    current['end_frame'] = event['end_frame']
                    current['end_time'] = event['end_time']
                    current['duration'] += event['duration']
                    current['frame_count'] += event['frame_count']
                    current['confidence'] = max(current['confidence'], event['confidence'])
                else:
                    merged.append(current)
                    current = event

            merged.append(current)
            self.stutter_events = merged

    def generate_report(self):
        """生成检测报告"""
        print("\n" + "=" * 60)
        print("视频卡顿检测报告")
        print("=" * 60)

        video_duration = self.frame_count / self.fps

        print(f"视频文件: {os.path.basename(self.video_path)}")
        print(f"视频时长: {self._format_time(video_duration)}")
        print(f"视频类型: {self.video_type}")
        print(f"检测到卡顿: {len(self.stutter_events)} 处")

        if self.stutter_events:
            total_stutter_time = sum(e['duration'] for e in self.stutter_events)
            print(f"总卡顿时长: {self._format_time(total_stutter_time)}")
            print(f"卡顿占比: {(total_stutter_time / video_duration) * 100:.2f}%")

            print("\n卡顿详情:")
            for i, event in enumerate(self.stutter_events[:10], 1):
                severity = self._get_severity(event['duration'])
                print(f"\n#{i} [{severity}]")
                print(f"  时间: {event['start_time']:.2f}s - {event['end_time']:.2f}s")
                print(f"  持续: {event['duration']:.3f}秒 ({event['frame_count']}帧)")
                print(f"  置信度: {event['confidence']:.1%}")

            if len(self.stutter_events) > 10:
                print(f"\n... 还有 {len(self.stutter_events) - 10} 处卡顿")
        else:
            print("\n✅ 视频播放流畅，未检测到明显卡顿")

        print("\n" + "=" * 60)

    def _get_severity(self, duration: float) -> str:
        """判断卡顿严重程度"""
        if duration < 0.1:
            return "轻微"
        elif duration < 0.3:
            return "中等"
        elif duration < 1.0:
            return "严重"
        else:
            return "非常严重"


def main():
    parser = argparse.ArgumentParser(
        description='视频卡顿检测工具 v5.0（修复版）'
    )

    parser.add_argument('video_file', help='视频文件路径')
    parser.add_argument('-s', '--screen-recording', action='store_true',
                        help='指定为录屏视频')
    parser.add_argument('-d', '--debug', action='store_true',
                        help='调试模式')

    args = parser.parse_args()

    if not os.path.exists(args.video_file):
        print(f"错误: 文件不存在 - {args.video_file}")
        sys.exit(1)

    try:
        detector = StutterDetector(
            args.video_file,
            is_screen_recording=args.screen_recording,
            debug=args.debug
        )

        detector.detect_stutters()
        detector.generate_report()

    except Exception as e:
        print(f"\n错误: {str(e)}")
        if args.debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
