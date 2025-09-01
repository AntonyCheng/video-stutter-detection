"""
高精度视频卡顿检测工具 v4.0
自适应帧率版本：支持非标准帧率和VFR视频
"""

import argparse
import os
import sys
import time
import warnings
from collections import deque
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple

import cv2
import matplotlib as mpl
import numpy as np
from tqdm import tqdm

warnings.filterwarnings('ignore')

# 解决matplotlib中文显示问题
mpl.rcParams['font.sans-serif'] = ['DejaVu Sans']
mpl.rcParams['axes.unicode_minus'] = False


@dataclass
class FrameFeatures:
    """帧特征数据类，用于减少内存占用"""
    frame_idx: int
    hash_value: int
    histogram: np.ndarray
    brightness: float
    timestamp: float
    actual_timestamp: float  # 实际时间戳（毫秒）


class OptimizedFrameBuffer:
    """优化的帧缓冲区，只存储必要的特征而非完整帧"""

    def __init__(self, max_size: int):
        self.max_size = max_size
        self.features = deque(maxlen=max_size)
        self.recent_frames = deque(maxlen=3)  # 保留最近3帧
        self.timestamps = deque(maxlen=max_size)  # 存储时间戳

    def append(self, frame: np.ndarray, features: FrameFeatures, timestamp: float):
        """添加帧和特征"""
        self.features.append(features)
        self.recent_frames.append(frame)
        self.timestamps.append(timestamp)

    def get_features(self) -> List[FrameFeatures]:
        """获取所有特征"""
        return list(self.features)

    def get_recent_frames(self) -> List[np.ndarray]:
        """获取最近的帧"""
        return list(self.recent_frames)

    def get_timestamps(self) -> List[float]:
        """获取时间戳"""
        return list(self.timestamps)

    def clear(self):
        """清空缓冲区"""
        self.features.clear()
        self.recent_frames.clear()
        self.timestamps.clear()

    def __len__(self):
        return len(self.features)


class AdvancedStutterDetector:
    """高级视频卡顿检测器 - 自适应帧率版"""

    def __init__(self, video_path: str, is_screen_recording: bool = False, debug: bool = False):
        """
        初始化检测器

        Args:
            video_path: 视频文件路径
            is_screen_recording: 是否为手机录屏视频
            debug: 是否输出调试信息
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        self.video_path = video_path
        self.is_screen_recording = is_screen_recording
        self.debug = debug

        # 安全打开视频
        self.cap = self._safe_open_video(video_path)

        # 获取视频基本信息
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 验证视频信息
        if self.fps <= 0 or self.frame_count <= 0:
            raise ValueError("无法读取视频信息，文件可能已损坏")

        # 分析实际帧率和VFR
        print("分析视频特性...")
        self.actual_fps, self.is_vfr, self.frame_intervals = self._analyze_video_timing()

        # 自适应参数设置
        self._setup_adaptive_parameters()

        # 结果存储
        self.stutter_events = []
        self.frame_metrics = []

        # 性能统计
        self.processing_times = []

        self._print_video_info()

    def _safe_open_video(self, video_path: str) -> cv2.VideoCapture:
        """安全打开视频文件"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"无法打开视频文件: {video_path}")
            return cap
        except Exception as e:
            raise ValueError(f"打开视频文件失败: {str(e)}")

    def _analyze_video_timing(self) -> Tuple[float, bool, List[float]]:
        """分析视频的实际帧率和时序特性"""
        sample_size = min(500, self.frame_count)  # 采样前500帧
        timestamps = []
        frame_positions = []

        # 读取采样帧的时间戳
        for i in range(sample_size):
            ret = self.cap.grab()  # 使用grab更快
            if not ret:
                break
            timestamp = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            timestamps.append(timestamp)
            frame_positions.append(i)

        # 重置视频位置
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        if len(timestamps) > 1:
            # 计算帧间隔
            intervals = []
            for i in range(1, len(timestamps)):
                interval = timestamps[i] - timestamps[i - 1]
                if interval > 0:  # 过滤掉无效间隔
                    intervals.append(interval)

            if intervals:
                # 使用中位数计算实际帧率（更稳定）
                median_interval = np.median(intervals)
                actual_fps = 1000.0 / median_interval if median_interval > 0 else self.fps

                # 检测VFR：计算间隔的变异系数
                std_dev = np.std(intervals)
                mean_interval = np.mean(intervals)
                cv = std_dev / mean_interval if mean_interval > 0 else 0
                is_vfr = cv > 0.15  # 变异系数大于15%认为是VFR

                if self.debug:
                    print(f"\n帧率分析结果:")
                    print(f"  标称FPS: {self.fps:.2f}")
                    print(f"  实际FPS: {actual_fps:.2f}")
                    print(f"  帧间隔: 中位数={median_interval:.1f}ms, 变异系数={cv:.3f}")
                    print(f"  视频类型: {'可变帧率(VFR)' if is_vfr else '固定帧率(CFR)'}")

                return actual_fps, is_vfr, intervals

        return self.fps, False, []

    def _print_video_info(self):
        """打印视频信息"""
        print(f"\n{'=' * 60}")
        print(f"视频信息")
        print(f"{'=' * 60}")
        print(f"文件: {os.path.basename(self.video_path)}")
        print(f"分辨率: {self.width}x{self.height}")
        print(f"标称帧率: {self.fps:.2f} FPS")
        print(f"实际帧率: {self.actual_fps:.2f} FPS")
        print(f"帧率类型: {'可变帧率(VFR)' if self.is_vfr else '固定帧率(CFR)'}")
        print(f"总帧数: {self.frame_count}")
        print(f"时长: {self._format_time(self.frame_count / self.fps)}")
        print(f"检测模式: {'手机录屏' if self.is_screen_recording else '普通视频'}")
        print(f"{'=' * 60}\n")

    def _setup_adaptive_parameters(self):
        """根据视频特性自适应设置参数"""
        total_pixels = self.width * self.height

        # 基于实际帧率的基础间隔
        base_interval = 1000.0 / self.actual_fps  # 毫秒

        # 降采样参数
        if total_pixels > 1920 * 1080:
            self.resize_factor = 0.3
            self.hash_size = 8
        elif total_pixels > 1280 * 720:
            self.resize_factor = 0.5
            self.hash_size = 12
        else:
            self.resize_factor = 0.7
            self.hash_size = 16

        # 根据实际帧率调整检测参数
        if self.actual_fps < 20:  # 低帧率（如监控视频）
            self.motion_threshold = 20.0
            self.min_freeze_duration = 0.2  # 200ms
            self.hash_threshold = 15
            self.ssim_threshold = 0.90
            self.adaptive_window = 3
        elif self.actual_fps < 25:  # 24fps电影
            self.motion_threshold = 15.0
            self.min_freeze_duration = 0.125  # 125ms
            self.hash_threshold = 12
            self.ssim_threshold = 0.93
            self.adaptive_window = 4
        elif self.actual_fps < 35:  # 30fps标准视频
            self.motion_threshold = 10.0
            self.min_freeze_duration = 0.1  # 100ms
            self.hash_threshold = 10
            self.ssim_threshold = 0.95
            self.adaptive_window = 5
        elif self.actual_fps < 55:  # 48-50fps高帧率
            self.motion_threshold = 8.0
            self.min_freeze_duration = 0.08  # 80ms
            self.hash_threshold = 8
            self.ssim_threshold = 0.96
            self.adaptive_window = 6
        else:  # 60fps+游戏视频
            self.motion_threshold = 5.0
            self.min_freeze_duration = 0.05  # 50ms
            self.hash_threshold = 5
            self.ssim_threshold = 0.97
            self.adaptive_window = 8

        # VFR视频需要更宽松的阈值
        if self.is_vfr:
            self.motion_threshold *= 1.5
            self.min_freeze_duration *= 1.5
            self.hash_threshold = int(self.hash_threshold * 1.2)
            self.confidence_threshold = 0.6
        else:
            self.confidence_threshold = 0.75

        # 录屏视频的特殊处理
        if self.is_screen_recording:
            self.motion_threshold *= 0.8  # 录屏通常变化较小
            self.confidence_threshold *= 0.9

        # 计算最小卡顿帧数
        self.min_freeze_frames = max(2, int(self.actual_fps * self.min_freeze_duration))

        # 缓冲区大小
        self.buffer_size = min(self.adaptive_window, max(3, int(self.actual_fps * 0.15)))

        # 跳帧设置（长视频优化）
        if self.frame_count > 10000:
            self.skip_frames = 2
        else:
            self.skip_frames = 1

        if self.debug:
            print(f"自适应参数配置:")
            print(f"  降采样: {self.resize_factor}")
            print(f"  运动阈值: {self.motion_threshold}")
            print(f"  最小卡顿时长: {self.min_freeze_duration}秒")
            print(f"  最小卡顿帧数: {self.min_freeze_frames}")
            print(f"  置信度阈值: {self.confidence_threshold}")
            print(f"  缓冲区大小: {self.buffer_size}")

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

    def _compute_fast_hash(self, frame: np.ndarray) -> int:
        """计算快速哈希值（均值哈希）"""
        try:
            small = cv2.resize(frame, (self.hash_size, self.hash_size), interpolation=cv2.INTER_LINEAR)

            if len(small.shape) == 3:
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            else:
                gray = small

            avg = gray.mean()

            hash_value = 0
            for i in range(self.hash_size):
                for j in range(self.hash_size):
                    hash_value = (hash_value << 1) | (1 if gray[i, j] > avg else 0)

            return hash_value
        except Exception as e:
            if self.debug:
                print(f"哈希计算错误: {e}")
            return 0

    def _hamming_distance_int(self, hash1: int, hash2: int) -> int:
        """计算两个整数哈希的汉明距离"""
        xor = hash1 ^ hash2
        distance = 0
        while xor:
            distance += xor & 1
            xor >>= 1
        return distance

    def _compute_histogram(self, frame: np.ndarray) -> np.ndarray:
        """计算帧的直方图特征"""
        try:
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame

            hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()

            return hist
        except Exception as e:
            if self.debug:
                print(f"直方图计算错误: {e}")
            return np.zeros(32)

    def _compute_adaptive_frame_diff(self, prev_frame: np.ndarray, curr_frame: np.ndarray,
                                     time_interval: float) -> float:
        """自适应帧差计算，考虑时间间隔"""
        try:
            if prev_frame.shape != curr_frame.shape:
                curr_frame = cv2.resize(curr_frame, (prev_frame.shape[1], prev_frame.shape[0]))

            if len(prev_frame.shape) == 3:
                prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            else:
                prev_gray = prev_frame
                curr_gray = curr_frame

            # 计算帧差
            diff = cv2.absdiff(prev_gray, curr_gray)
            raw_score = np.mean(diff)

            # 时间归一化
            expected_interval = 1000.0 / self.actual_fps  # 期望间隔（毫秒）

            if time_interval > 0:
                # 根据实际间隔调整分数
                if time_interval > expected_interval * 1.5:
                    # 间隔过大，可能是丢帧或VFR
                    if self.is_vfr:
                        # VFR视频，降低权重
                        motion_score = raw_score * 0.7
                    else:
                        # CFR视频，这是异常
                        motion_score = raw_score * 1.5
                else:
                    # 正常间隔
                    time_factor = expected_interval / max(time_interval, 1.0)
                    motion_score = raw_score * time_factor
            else:
                motion_score = raw_score

            return motion_score

        except Exception as e:
            if self.debug:
                print(f"帧差计算错误: {e}")
            return 0.0

    def _extract_frame_features(self, frame: np.ndarray, frame_idx: int, timestamp: float) -> Optional[FrameFeatures]:
        """提取帧特征"""
        try:
            if self.resize_factor < 1.0:
                process_frame = cv2.resize(frame, None, fx=self.resize_factor, fy=self.resize_factor,
                                           interpolation=cv2.INTER_LINEAR)
            else:
                process_frame = frame

            hash_value = self._compute_fast_hash(process_frame)
            histogram = self._compute_histogram(process_frame)
            brightness = np.mean(process_frame)

            return FrameFeatures(
                frame_idx=frame_idx,
                hash_value=hash_value,
                histogram=histogram,
                brightness=brightness,
                timestamp=frame_idx / self.fps,
                actual_timestamp=timestamp
            )
        except Exception as e:
            if self.debug:
                print(f"特征提取错误 (帧 {frame_idx}): {e}")
            return None

    def _detect_stutter_with_timing(self, features: List[FrameFeatures],
                                    recent_frames: List[np.ndarray],
                                    timestamps: List[float]) -> Tuple[bool, Dict]:
        """综合多种特征检测卡顿，考虑时间戳"""
        if len(features) < 2:
            return False, {}

        analysis = {
            'is_stutter': False,
            'confidence': 0.0,
            'type': 'unknown',
            'duplicate_count': 0,
            'timing_anomaly': False
        }

        try:
            # 1. 时间间隔分析
            time_intervals = []
            expected_interval = 1000.0 / self.actual_fps

            for i in range(1, len(timestamps)):
                interval = timestamps[i] - timestamps[i - 1]
                time_intervals.append(interval)

            # 检测异常间隔
            timing_anomalies = sum(1 for interval in time_intervals
                                   if interval > expected_interval * 2.0 or interval < expected_interval * 0.1)

            # 2. 哈希相似度分析
            hash_distances = []
            for i in range(1, len(features)):
                dist = self._hamming_distance_int(features[i - 1].hash_value, features[i].hash_value)
                hash_distances.append(dist)

            avg_hash_dist = np.mean(hash_distances) if hash_distances else float('inf')
            duplicate_count = sum(1 for d in hash_distances if d <= self.hash_threshold)

            # 3. 直方图相似度
            hist_similarities = []
            for i in range(1, len(features)):
                correlation = cv2.compareHist(features[i - 1].histogram, features[i].histogram,
                                              cv2.HISTCMP_CORREL)
                hist_similarities.append(correlation)

            avg_hist_sim = np.mean(hist_similarities) if hist_similarities else 0

            # 4. 亮度变化
            brightness_changes = []
            for i in range(1, len(features)):
                change = abs(features[i].brightness - features[i - 1].brightness)
                brightness_changes.append(change)

            avg_brightness_change = np.mean(brightness_changes) if brightness_changes else float('inf')

            # 5. 运动分析（自适应）
            motion_scores = []
            if len(recent_frames) >= 2 and len(time_intervals) > 0:
                for i in range(min(len(recent_frames) - 1, len(time_intervals))):
                    motion = self._compute_adaptive_frame_diff(
                        recent_frames[i],
                        recent_frames[i + 1],
                        time_intervals[i] if i < len(time_intervals) else expected_interval
                    )
                    motion_scores.append(motion)

            avg_motion = np.mean(motion_scores) if motion_scores else 0

            # 6. 综合判断
            confidence_scores = []
            stutter_indicators = 0

            # 时间异常（强信号）
            if timing_anomalies > 0:
                confidence_scores.append(0.9)
                stutter_indicators += 2
                analysis['timing_anomaly'] = True

            # 哈希重复
            if avg_hash_dist <= self.hash_threshold:
                hash_confidence = 1.0 - (avg_hash_dist / max(self.hash_threshold, 1))
                confidence_scores.append(hash_confidence * 0.8)
                stutter_indicators += 1

            # 直方图相似
            if avg_hist_sim > self.ssim_threshold:
                confidence_scores.append(avg_hist_sim * 0.7)
                stutter_indicators += 1

            # 低运动
            if avg_motion < self.motion_threshold:
                motion_confidence = 1.0 - (avg_motion / max(self.motion_threshold, 1))
                confidence_scores.append(motion_confidence * 0.8)
                stutter_indicators += 1

            # 亮度稳定
            if avg_brightness_change < 2.0:
                brightness_confidence = 1.0 - min(avg_brightness_change / 10.0, 1.0)
                confidence_scores.append(brightness_confidence * 0.5)
                stutter_indicators += 1

            # 需要多个指标支持才判定为卡顿
            min_indicators = 2 if not self.is_vfr else 3  # VFR需要更多证据

            if stutter_indicators >= min_indicators and confidence_scores:
                analysis['is_stutter'] = True
                analysis['confidence'] = np.mean(confidence_scores)
                analysis['duplicate_count'] = duplicate_count

                # 判断卡顿类型
                if analysis['timing_anomaly']:
                    analysis['type'] = 'timing'  # 时序卡顿
                elif avg_motion < 1.0:
                    analysis['type'] = 'freeze'  # 完全冻结
                elif avg_motion < self.motion_threshold / 2:
                    analysis['type'] = 'partial'  # 部分卡顿
                else:
                    analysis['type'] = 'slight'  # 轻微卡顿

            # 调试信息
            if self.debug and analysis['is_stutter']:
                print(f"检测到卡顿: hash_dist={avg_hash_dist:.1f}, motion={avg_motion:.1f}, "
                      f"hist_sim={avg_hist_sim:.3f}, timing_anomalies={timing_anomalies}")

            return analysis['is_stutter'], analysis

        except Exception as e:
            if self.debug:
                print(f"卡顿检测错误: {e}")
            return False, analysis

    def _safe_read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """安全读取帧"""
        try:
            ret, frame = self.cap.read()
            if not ret:
                return False, None

            if frame is None or frame.size == 0:
                if self.debug:
                    print("警告: 读取到空帧")
                return False, None

            if len(frame.shape) != 3 or frame.shape[2] != 3:
                if self.debug:
                    print(f"警告: 无效帧格式 {frame.shape}")
                return False, None

            return True, frame

        except Exception as e:
            if self.debug:
                print(f"读取帧错误: {e}")
            return False, None

    def detect_stutters(self):
        """主检测函数 - 自适应帧率版本"""
        print("开始自适应卡顿检测...")
        print(f"检测策略: 基于实际帧率 {self.actual_fps:.1f} FPS {'(VFR)' if self.is_vfr else '(CFR)'}")

        frame_buffer = OptimizedFrameBuffer(self.buffer_size)
        frame_idx = 0
        skip_counter = 0

        # 卡顿状态跟踪
        in_stutter = False
        stutter_start_frame = None
        stutter_start_time = None
        stutter_frames_count = 0
        stutter_confidence_sum = 0.0

        # 性能监控
        start_time = time.time()
        frames_processed = 0

        with tqdm(total=self.frame_count, desc="检测进度", unit="帧") as pbar:
            while True:
                ret, frame = self._safe_read_frame()
                if not ret:
                    break

                # 获取当前时间戳
                current_timestamp = self.cap.get(cv2.CAP_PROP_POS_MSEC)

                # 跳帧逻辑
                skip_counter += 1
                if skip_counter < self.skip_frames:
                    frame_idx += 1
                    pbar.update(1)
                    continue
                skip_counter = 0

                # 提取特征
                features = self._extract_frame_features(frame, frame_idx, current_timestamp)
                if features is None:
                    frame_idx += 1
                    pbar.update(1)
                    continue

                # 添加到缓冲区
                frame_buffer.append(frame, features, current_timestamp)
                frames_processed += 1

                # 当缓冲区满时进行分析
                if len(frame_buffer) >= self.buffer_size:
                    is_stutter, analysis = self._detect_stutter_with_timing(
                        frame_buffer.get_features(),
                        frame_buffer.get_recent_frames(),
                        frame_buffer.get_timestamps()
                    )

                    if is_stutter:
                        if not in_stutter:
                            # 新的卡顿开始
                            in_stutter = True
                            stutter_start_frame = frame_idx - self.buffer_size + 1
                            stutter_start_time = frame_buffer.get_timestamps()[0]
                            stutter_frames_count = self.buffer_size
                            stutter_confidence_sum = analysis['confidence']
                        else:
                            # 卡顿持续
                            stutter_frames_count += 1
                            stutter_confidence_sum += analysis['confidence']
                    else:
                        if in_stutter:
                            # 卡顿结束
                            end_time = frame_buffer.get_timestamps()[-1]
                            duration = (end_time - stutter_start_time) / 1000.0  # 转换为秒

                            if duration >= self.min_freeze_duration and stutter_frames_count >= self.min_freeze_frames:
                                avg_confidence = stutter_confidence_sum / stutter_frames_count

                                # 只记录高置信度的卡顿
                                if avg_confidence >= self.confidence_threshold:
                                    self._record_stutter_event(
                                        stutter_start_frame,
                                        frame_idx - 1,
                                        stutter_frames_count,
                                        duration,
                                        avg_confidence,
                                        analysis.get('type', 'unknown')
                                    )

                            in_stutter = False
                            stutter_frames_count = 0
                            stutter_confidence_sum = 0.0

                frame_idx += 1
                pbar.update(1)

                # 定期清理内存
                if frame_idx % 1000 == 0:
                    frame_buffer.clear()

        # 处理最后可能未结束的卡顿
        if in_stutter and stutter_frames_count >= self.min_freeze_frames:
            timestamps = frame_buffer.get_timestamps()
            if timestamps and stutter_start_time is not None:
                duration = (timestamps[-1] - stutter_start_time) / 1000.0
                if duration >= self.min_freeze_duration:
                    avg_confidence = stutter_confidence_sum / stutter_frames_count
                    if avg_confidence >= self.confidence_threshold:
                        self._record_stutter_event(
                            stutter_start_frame,
                            frame_idx - 1,
                            stutter_frames_count,
                            duration,
                            avg_confidence,
                            'unknown'
                        )

        # 释放资源
        self.cap.release()

        # 性能统计
        total_time = time.time() - start_time
        processing_speed = frames_processed / total_time if total_time > 0 else 0

        print(f"\n处理完成！")
        print(f"处理时间: {self._format_time(total_time)}")
        print(f"处理速度: {processing_speed:.1f} 帧/秒")
        print(f"实际处理帧数: {frames_processed}/{self.frame_count}")

        # 后处理
        self._post_process_stutters()

        print(f"检测到卡顿: {len(self.stutter_events)} 处")

        return self.stutter_events

    def _record_stutter_event(self, start_frame: int, end_frame: int,
                              frame_count: int, duration: float,
                              confidence: float, stutter_type: str):
        """记录卡顿事件"""
        self.stutter_events.append({
            'start_frame': start_frame,
            'end_frame': end_frame,
            'frame_count': frame_count,
            'duration': duration,
            'start_time': start_frame / self.actual_fps,  # 使用实际帧率
            'end_time': end_frame / self.actual_fps,
            'severity': self._calculate_severity(duration),
            'type': stutter_type,
            'confidence': min(confidence, 1.0)
        })

    def _post_process_stutters(self):
        """后处理：合并相邻卡顿，过滤误报"""
        if not self.stutter_events:
            return

        # 按开始时间排序
        self.stutter_events.sort(key=lambda x: x['start_frame'])

        # 合并相邻的卡顿
        merged_events = []
        current_event = self.stutter_events[0].copy()

        for event in self.stutter_events[1:]:
            # 计算时间间隔
            gap_time = event['start_time'] - current_event['end_time']

            # 根据帧率调整合并阈值
            merge_threshold = 0.5 if self.actual_fps < 30 else 0.3

            if gap_time < merge_threshold:  # 间隔小于阈值，合并
                current_event['end_frame'] = event['end_frame']
                current_event['end_time'] = event['end_time']
                current_event['frame_count'] += event['frame_count']
                current_event['duration'] += event['duration']
                current_event['severity'] = self._calculate_severity(current_event['duration'])
                current_event['confidence'] = max(current_event['confidence'], event['confidence'])

                # 更新类型
                if event['type'] == 'freeze' or current_event['type'] == 'freeze':
                    current_event['type'] = 'freeze'
                elif event['type'] == 'timing' or current_event['type'] == 'timing':
                    current_event['type'] = 'timing'
            else:
                merged_events.append(current_event)
                current_event = event.copy()

        merged_events.append(current_event)

        # 二次过滤
        self.stutter_events = merged_events

        # 如果检测到太多卡顿，提高阈值
        if len(self.stutter_events) > 100:
            self.stutter_events = sorted(self.stutter_events,
                                         key=lambda x: (x['duration'], x['confidence']),
                                         reverse=True)[:100]

    def _calculate_severity(self, duration: float) -> str:
        """根据帧率自适应计算卡顿严重程度"""
        # 根据帧率调整严重程度阈值
        if self.actual_fps >= 60:
            # 高帧率视频，阈值更严格
            if duration < 0.05:
                return "轻微"
            elif duration < 0.15:
                return "中等"
            elif duration < 0.5:
                return "严重"
            else:
                return "非常严重"
        elif self.actual_fps >= 30:
            # 标准帧率
            if duration < 0.1:
                return "轻微"
            elif duration < 0.3:
                return "中等"
            elif duration < 1.0:
                return "严重"
            else:
                return "非常严重"
        else:
            # 低帧率视频，阈值更宽松
            if duration < 0.2:
                return "轻微"
            elif duration < 0.5:
                return "中等"
            elif duration < 1.5:
                return "严重"
            else:
                return "非常严重"

    def generate_report(self):
        """生成检测报告"""
        print("\n" + "=" * 70)
        print("视频卡顿检测报告（自适应帧率版 v4.0）")
        print("=" * 70)

        video_duration = self.frame_count / self.fps
        total_stutter_time = sum(e['duration'] for e in self.stutter_events)

        print(f"视频文件: {os.path.basename(self.video_path)}")
        print(f"视频时长: {self._format_time(video_duration)}")
        print(f"帧率信息: {self.actual_fps:.1f} FPS {'(VFR)' if self.is_vfr else '(CFR)'}")
        print(f"检测到卡顿: {len(self.stutter_events)} 处")

        if self.stutter_events:
            print(f"总卡顿时长: {self._format_time(total_stutter_time)}")
            print(f"卡顿占比: {(total_stutter_time / video_duration) * 100:.2f}%")

            # 统计
            severity_count = {'轻微': 0, '中等': 0, '严重': 0, '非常严重': 0}
            type_count = {'freeze': 0, 'partial': 0, 'slight': 0, 'timing': 0, 'unknown': 0}

            for event in self.stutter_events:
                severity_count[event['severity']] = severity_count.get(event['severity'], 0) + 1
                type_count[event['type']] = type_count.get(event['type'], 0) + 1

            print("\n卡顿严重程度分布:")
            for severity in ['轻微', '中等', '严重', '非常严重']:
                if severity_count[severity] > 0:
                    print(f"  - {severity}: {severity_count[severity]} 次")

            print("\n卡顿类型分布:")
            type_names = {
                'freeze': '完全冻结',
                'partial': '部分卡顿',
                'slight': '轻微卡顿',
                'timing': '时序异常',
                'unknown': '未知类型'
            }
            for type_key, type_name in type_names.items():
                if type_count.get(type_key, 0) > 0:
                    print(f"  - {type_name}: {type_count[type_key]} 次")

            # 平均置信度
            avg_confidence = np.mean([e['confidence'] for e in self.stutter_events])
            print(f"\n平均检测置信度: {avg_confidence:.1%}")

            # 详细列表
            print("\n详细卡顿列表（前15个最严重的）:")
            sorted_events = sorted(self.stutter_events, key=lambda x: x['duration'], reverse=True)

            for i, event in enumerate(sorted_events[:15], 1):
                print(f"\n#{i} [{event['severity']}] {event['start_time']:.2f}s - {event['end_time']:.2f}s")
                print(f"   持续: {event['duration']:.3f}秒 ({event['frame_count']}帧)")
                print(f"   类型: {type_names.get(event['type'], event['type'])}")
                print(f"   置信度: {event['confidence']:.1%}")

            if len(self.stutter_events) > 15:
                print(f"\n... 还有 {len(self.stutter_events) - 15} 处卡顿")

            # 时间分布
            print("\n卡顿时间分布:")
            time_segments = [0, 0, 0, 0]
            for event in self.stutter_events:
                segment = min(3, int((event['start_time'] / video_duration) * 4))
                time_segments[segment] += 1

            segment_names = ["0-25%", "25-50%", "50-75%", "75-100%"]
            for i, count in enumerate(time_segments):
                if count > 0:
                    print(f"  - 视频{segment_names[i]}部分: {count} 处卡顿")

            # 质量评估
            print("\n视频质量评估:")
            if total_stutter_time / video_duration < 0.01:
                quality = "优秀"
            elif total_stutter_time / video_duration < 0.03:
                quality = "良好"
            elif total_stutter_time / video_duration < 0.05:
                quality = "一般"
            else:
                quality = "较差"
            print(f"  整体质量: {quality}")

        else:
            print("\n✅ 视频播放流畅，未检测到明显卡顿")
            print("  整体质量: 优秀")

        print("\n" + "=" * 70)

        # 导出结果
        self._export_results()

    def _export_results(self):
        """导出检测结果到文件"""
        output_file = os.path.splitext(self.video_path)[0] + "_stutter_report.txt"

        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"视频卡顿检测报告\n")
                f.write(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"视频文件: {os.path.basename(self.video_path)}\n")
                f.write(f"视频帧率: {self.actual_fps:.1f} FPS {'(VFR)' if self.is_vfr else '(CFR)'}\n")
                f.write(f"检测到卡顿: {len(self.stutter_events)} 处\n\n")

                if self.stutter_events:
                    f.write("详细卡顿列表:\n")
                    for i, event in enumerate(self.stutter_events, 1):
                        f.write(f"{i}. [{event['severity']}] {event['start_time']:.2f}s - {event['end_time']:.2f}s\n")
                        f.write(
                            f"   持续: {event['duration']:.3f}秒, 类型: {event['type']}, 置信度: {event['confidence']:.1%}\n")
                else:
                    f.write("未检测到卡顿\n")

            print(f"\n检测报告已保存到: {output_file}")

        except Exception as e:
            if self.debug:
                print(f"保存报告失败: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='高精度视频卡顿检测工具 v4.0（自适应帧率版）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
功能特性:
  - 自动检测实际帧率（支持非标准帧率）
  - 支持VFR（可变帧率）视频
  - 自适应参数调整
  - 多特征融合检测
  - 时序异常检测

示例:
  %(prog)s video.mp4                    # 检测普通视频
  %(prog)s screen_record.mp4 -s         # 检测手机录屏
  %(prog)s game_video.mp4 -d            # 开启调试模式
        """
    )

    parser.add_argument('video_file', help='视频文件路径')
    parser.add_argument('--screen-recording', '-s', action='store_true',
                        help='指定视频为手机录屏（将使用优化的检测参数）')
    parser.add_argument('--debug', '-d', action='store_true',
                        help='输出调试信息')

    args = parser.parse_args()

    if not os.path.exists(args.video_file):
        print(f"错误: 文件不存在 - {args.video_file}")
        sys.exit(1)

    try:
        # 检查依赖
        try:
            import tqdm
        except ImportError:
            print("请安装tqdm库: pip install tqdm")
            sys.exit(1)

        # 创建检测器
        detector = AdvancedStutterDetector(
            args.video_file,
            is_screen_recording=args.screen_recording,
            debug=args.debug
        )

        # 执行检测
        detector.detect_stutters()

        # 生成报告
        detector.generate_report()

    except KeyboardInterrupt:
        print("\n\n检测被用户中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n错误: {str(e)}")
        if args.debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
