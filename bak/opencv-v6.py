"""
高精度视频卡顿检测工具 v3.0
优化版本：提升性能、减少内存占用、增强准确性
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
    """帧特征数据类，用于减少内存占用"""
    frame_idx: int
    hash_value: int
    histogram: np.ndarray
    brightness: float
    timestamp: float


class OptimizedFrameBuffer:
    """优化的帧缓冲区，只存储必要的特征而非完整帧"""

    def __init__(self, max_size: int):
        self.max_size = max_size
        self.features = deque(maxlen=max_size)
        self.recent_frames = deque(maxlen=2)  # 只保留最近2帧用于必要的比较

    def append(self, frame: np.ndarray, features: FrameFeatures):
        """添加帧和特征"""
        self.features.append(features)
        self.recent_frames.append(frame)

    def get_features(self) -> List[FrameFeatures]:
        """获取所有特征"""
        return list(self.features)

    def get_recent_frames(self) -> List[np.ndarray]:
        """获取最近的帧"""
        return list(self.recent_frames)

    def clear(self):
        """清空缓冲区"""
        self.features.clear()
        self.recent_frames.clear()

    def __len__(self):
        return len(self.features)


class AdvancedStutterDetector:
    """高级视频卡顿检测器 - 优化版"""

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

    def _print_video_info(self):
        """打印视频信息"""
        print(f"\n{'=' * 50}")
        print(f"视频信息")
        print(f"{'=' * 50}")
        print(f"文件: {os.path.basename(self.video_path)}")
        print(f"分辨率: {self.width}x{self.height}")
        print(f"帧率: {self.fps:.2f} FPS")
        print(f"总帧数: {self.frame_count}")
        print(f"时长: {self._format_time(self.frame_count / self.fps)}")
        print(f"模式: {'手机录屏检测' if self.is_screen_recording else '普通视频检测'}")
        print(f"检测策略: 多特征融合检测（优化版）")
        print(f"{'=' * 50}\n")

    def _setup_adaptive_parameters(self):
        """根据视频特性自适应设置参数"""
        total_pixels = self.width * self.height

        # 降采样参数 - 更激进的降采样以提升性能
        if total_pixels > 1920 * 1080:  # 超过1080p
            self.resize_factor = 0.3  # 更激进的降采样
            self.hash_size = 8
        elif total_pixels > 1280 * 720:  # 超过720p
            self.resize_factor = 0.5
            self.hash_size = 12
        else:
            self.resize_factor = 0.7
            self.hash_size = 16

        # 光流计算的降采样因子
        self.flow_scale = 0.25  # 光流计算时额外降采样

        # 检测参数
        if self.is_screen_recording:
            # 录屏视频参数
            self.hash_threshold = 5  # 哈希差异容忍度
            self.ssim_threshold = 0.98
            self.motion_threshold = 5.0  # 像素差异阈值
            self.min_freeze_frames = max(2, int(self.fps * 0.05))
        else:
            # 普通视频参数
            self.hash_threshold = 10
            self.ssim_threshold = 0.95
            self.motion_threshold = 10.0
            self.min_freeze_frames = max(3, int(self.fps * 0.1))

        # 缓冲区大小 - 减小以节省内存
        self.buffer_size = min(5, max(2, int(self.fps * 0.1)))

        # 跳帧检测（用于长视频）
        if self.frame_count > 10000:
            self.skip_frames = 2  # 每2帧检测一次
        else:
            self.skip_frames = 1

        if self.debug:
            print(f"参数配置: resize={self.resize_factor}, buffer={self.buffer_size}, skip={self.skip_frames}")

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
        """计算快速哈希值（均值哈希）- 优化版"""
        try:
            # 快速降采样
            small = cv2.resize(frame, (self.hash_size, self.hash_size), interpolation=cv2.INTER_LINEAR)

            # 转换为灰度
            if len(small.shape) == 3:
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            else:
                gray = small

            # 计算均值
            avg = gray.mean()

            # 生成哈希值（使用整数而非字符串，更快）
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
            # 转换为灰度
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame

            # 计算直方图
            hist = cv2.calcHist([gray], [0], None, [32], [0, 256])

            # 归一化
            hist = cv2.normalize(hist, hist).flatten()

            return hist
        except Exception as e:
            if self.debug:
                print(f"直方图计算错误: {e}")
            return np.zeros(32)

    def _compute_frame_diff(self, prev_frame: np.ndarray, curr_frame: np.ndarray) -> float:
        """计算帧差（替代光流，更快）"""
        try:
            # 确保帧大小相同
            if prev_frame.shape != curr_frame.shape:
                curr_frame = cv2.resize(curr_frame, (prev_frame.shape[1], prev_frame.shape[0]))

            # 转换为灰度
            if len(prev_frame.shape) == 3:
                prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            else:
                prev_gray = prev_frame
                curr_gray = curr_frame

            # 计算帧差
            diff = cv2.absdiff(prev_gray, curr_gray)

            # 返回平均差异
            return np.mean(diff)
        except Exception as e:
            if self.debug:
                print(f"帧差计算错误: {e}")
            return 0.0

    def _extract_frame_features(self, frame: np.ndarray, frame_idx: int) -> Optional[FrameFeatures]:
        """提取帧特征"""
        try:
            # 降采样处理
            if self.resize_factor < 1.0:
                process_frame = cv2.resize(frame, None, fx=self.resize_factor, fy=self.resize_factor,
                                           interpolation=cv2.INTER_LINEAR)
            else:
                process_frame = frame

            # 提取特征
            hash_value = self._compute_fast_hash(process_frame)
            histogram = self._compute_histogram(process_frame)
            brightness = np.mean(process_frame)

            return FrameFeatures(
                frame_idx=frame_idx,
                hash_value=hash_value,
                histogram=histogram,
                brightness=brightness,
                timestamp=frame_idx / self.fps
            )
        except Exception as e:
            if self.debug:
                print(f"特征提取错误 (帧 {frame_idx}): {e}")
            return None

    def _detect_stutter_from_features(self, features: List[FrameFeatures],
                                      recent_frames: List[np.ndarray]) -> Tuple[bool, Dict]:
        """从特征检测卡顿"""
        if len(features) < 2:
            return False, {}

        analysis = {
            'is_stutter': False,
            'confidence': 0.0,
            'type': 'unknown',
            'duplicate_count': 0
        }

        try:
            # 1. 快速检查：基于哈希的重复检测
            hash_distances = []
            for i in range(1, len(features)):
                dist = self._hamming_distance_int(features[i - 1].hash_value, features[i].hash_value)
                hash_distances.append(dist)

            avg_hash_dist = np.mean(hash_distances) if hash_distances else float('inf')

            # 2. 直方图相似度检测
            hist_similarities = []
            for i in range(1, len(features)):
                correlation = cv2.compareHist(features[i - 1].histogram, features[i].histogram,
                                              cv2.HISTCMP_CORREL)
                hist_similarities.append(correlation)

            avg_hist_sim = np.mean(hist_similarities) if hist_similarities else 0

            # 3. 亮度变化检测
            brightness_changes = []
            for i in range(1, len(features)):
                change = abs(features[i].brightness - features[i - 1].brightness)
                brightness_changes.append(change)

            avg_brightness_change = np.mean(brightness_changes) if brightness_changes else float('inf')

            # 4. 如果有最近的帧，计算帧差
            motion_score = 0.0
            if len(recent_frames) >= 2:
                motion_score = self._compute_frame_diff(recent_frames[-2], recent_frames[-1])

            # 5. 综合判断
            is_duplicate = avg_hash_dist <= self.hash_threshold
            is_similar_hist = avg_hist_sim > 0.95
            is_static_brightness = avg_brightness_change < 2.0
            is_low_motion = motion_score < self.motion_threshold

            # 计算置信度
            confidence_scores = []
            if is_duplicate:
                confidence_scores.append(1.0 - (avg_hash_dist / max(self.hash_threshold, 1)))
            if is_similar_hist:
                confidence_scores.append(avg_hist_sim)
            if is_static_brightness:
                confidence_scores.append(1.0 - min(avg_brightness_change / 10.0, 1.0))
            if is_low_motion:
                confidence_scores.append(1.0 - min(motion_score / self.motion_threshold, 1.0))

            if len(confidence_scores) >= 2:  # 至少2个指标符合
                analysis['is_stutter'] = True
                analysis['confidence'] = np.mean(confidence_scores)

                # 判断卡顿类型
                if motion_score < 1.0:
                    analysis['type'] = 'freeze'
                elif motion_score < self.motion_threshold / 2:
                    analysis['type'] = 'partial'
                else:
                    analysis['type'] = 'slight'

                # 统计重复帧数
                duplicate_count = sum(1 for d in hash_distances if d <= self.hash_threshold)
                analysis['duplicate_count'] = duplicate_count

            return analysis['is_stutter'], analysis

        except Exception as e:
            if self.debug:
                print(f"卡顿检测错误: {e}")
            return False, analysis

    def detect_stutters(self):
        """主检测函数 - 优化版"""
        print("开始高精度卡顿检测（优化版）...")
        print(f"使用策略: {'录屏优化' if self.is_screen_recording else '通用检测'}")
        print(f"处理参数: 降采样={self.resize_factor:.1f}, 缓冲区={self.buffer_size}, 跳帧={self.skip_frames}")

        # 使用优化的缓冲区
        frame_buffer = OptimizedFrameBuffer(self.buffer_size)
        frame_idx = 0
        skip_counter = 0

        # 卡顿状态跟踪
        in_stutter = False
        stutter_start = None
        stutter_frames_count = 0
        stutter_confidence_sum = 0.0

        # 性能监控
        start_time = time.time()
        frames_processed = 0

        # 使用tqdm显示进度条
        with tqdm(total=self.frame_count, desc="检测进度", unit="帧") as pbar:
            while True:
                ret, frame = self._safe_read_frame()
                if not ret:
                    break

                # 跳帧逻辑
                skip_counter += 1
                if skip_counter < self.skip_frames:
                    frame_idx += 1
                    pbar.update(1)
                    continue
                skip_counter = 0

                # 提取特征
                features = self._extract_frame_features(frame, frame_idx)
                if features is None:
                    frame_idx += 1
                    pbar.update(1)
                    continue

                # 添加到缓冲区
                frame_buffer.append(frame, features)
                frames_processed += 1

                # 当缓冲区满时进行分析
                if len(frame_buffer) >= self.buffer_size:
                    is_stutter, analysis = self._detect_stutter_from_features(
                        frame_buffer.get_features(),
                        frame_buffer.get_recent_frames()
                    )

                    if is_stutter:
                        if not in_stutter:
                            # 新的卡顿开始
                            in_stutter = True
                            stutter_start = frame_idx - self.buffer_size + 1
                            stutter_frames_count = self.buffer_size
                            stutter_confidence_sum = analysis['confidence']
                        else:
                            # 卡顿持续
                            stutter_frames_count += 1
                            stutter_confidence_sum += analysis['confidence']
                    else:
                        if in_stutter:
                            # 卡顿结束，记录事件
                            if stutter_frames_count >= self.min_freeze_frames:
                                self._record_stutter_event(
                                    stutter_start,
                                    frame_idx - 1,
                                    stutter_frames_count,
                                    stutter_confidence_sum / stutter_frames_count,
                                    analysis.get('type', 'unknown')
                                )
                            in_stutter = False
                            stutter_frames_count = 0
                            stutter_confidence_sum = 0.0

                    # 记录帧指标（可选，用于调试）
                    if self.debug:
                        self.frame_metrics.append({
                            'frame': frame_idx,
                            'is_stutter': is_stutter,
                            'confidence': analysis.get('confidence', 0.0)
                        })

                frame_idx += 1
                pbar.update(1)

                # 定期清理内存
                if frame_idx % 1000 == 0:
                    frame_buffer.clear()

        # 处理最后可能未结束的卡顿
        if in_stutter and stutter_frames_count >= self.min_freeze_frames:
            self._record_stutter_event(
                stutter_start,
                frame_idx - 1,
                stutter_frames_count,
                stutter_confidence_sum / stutter_frames_count,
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

        # 后处理：合并相邻的短卡顿
        self._post_process_stutters()

        print(f"检测到卡顿: {len(self.stutter_events)} 处")

        return self.stutter_events

    def _safe_read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """安全读取帧"""
        try:
            ret, frame = self.cap.read()
            if not ret:
                return False, None

            # 验证帧的有效性
            if frame is None or frame.size == 0:
                if self.debug:
                    print("警告: 读取到空帧")
                return False, None

            # 检查帧的维度
            if len(frame.shape) != 3 or frame.shape[2] != 3:
                if self.debug:
                    print(f"警告: 无效帧格式 {frame.shape}")
                return False, None

            return True, frame

        except Exception as e:
            if self.debug:
                print(f"读取帧错误: {e}")
            return False, None

    def _record_stutter_event(self, start_frame: int, end_frame: int,
                              frame_count: int, confidence: float, stutter_type: str):
        """记录卡顿事件"""
        duration = (end_frame - start_frame + 1) / self.fps

        # 只记录超过最小时长的卡顿
        if duration >= 0.05:  # 50ms以上
            self.stutter_events.append({
                'start_frame': start_frame,
                'end_frame': end_frame,
                'frame_count': frame_count,
                'duration': duration,
                'start_time': start_frame / self.fps,
                'end_time': end_frame / self.fps,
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

        # 合并相邻的卡顿（间隔小于0.5秒的）
        merged_events = []
        current_event = self.stutter_events[0]

        for event in self.stutter_events[1:]:
            gap = (event['start_frame'] - current_event['end_frame']) / self.fps

            if gap < 0.5:  # 间隔小于0.5秒，合并
                # 合并事件
                current_event['end_frame'] = event['end_frame']
                current_event['end_time'] = event['end_time']
                current_event['frame_count'] += event['frame_count']
                current_event['duration'] = (current_event['end_frame'] - current_event['start_frame'] + 1) / self.fps
                current_event['severity'] = self._calculate_severity(current_event['duration'])
                current_event['confidence'] = max(current_event['confidence'], event['confidence'])

                # 更新类型（取更严重的）
                if event['type'] == 'freeze' or current_event['type'] == 'freeze':
                    current_event['type'] = 'freeze'
            else:
                # 保存当前事件，开始新事件
                merged_events.append(current_event)
                current_event = event

        merged_events.append(current_event)

        # 过滤低置信度的事件
        confidence_threshold = 0.7 if self.is_screen_recording else 0.6
        self.stutter_events = [e for e in merged_events if e['confidence'] > confidence_threshold]

        # 按严重程度和置信度二次过滤
        if len(self.stutter_events) > 100:  # 如果检测到太多卡顿，提高阈值
            self.stutter_events = sorted(self.stutter_events,
                                         key=lambda x: (x['confidence'], x['duration']),
                                         reverse=True)[:100]

    def _calculate_severity(self, duration: float) -> str:
        """计算卡顿严重程度"""
        if duration < 0.1:
            return "轻微"
        elif duration < 0.3:
            return "中等"
        elif duration < 1.0:
            return "严重"
        else:
            return "非常严重"

    def generate_report(self):
        """生成检测报告"""
        print("\n" + "=" * 60)
        print("视频卡顿检测报告（优化版 v3.0）")
        print("=" * 60)

        video_duration = self.frame_count / self.fps
        total_stutter_time = sum(e['duration'] for e in self.stutter_events)

        print(f"视频文件: {os.path.basename(self.video_path)}")
        print(f"视频时长: {self._format_time(video_duration)}")
        print(f"检测到卡顿: {len(self.stutter_events)} 处")

        if self.stutter_events:
            print(f"总卡顿时长: {self._format_time(total_stutter_time)}")
            print(f"卡顿占比: {(total_stutter_time / video_duration) * 100:.2f}%")

            # 统计不同严重程度
            severity_count = {'轻微': 0, '中等': 0, '严重': 0, '非常严重': 0}
            type_count = {'freeze': 0, 'partial': 0, 'slight': 0, 'unknown': 0}

            for event in self.stutter_events:
                severity_count[event['severity']] = severity_count.get(event['severity'], 0) + 1
                type_count[event['type']] = type_count.get(event['type'], 0) + 1

            print("\n卡顿严重程度分布:")
            for severity, count in severity_count.items():
                if count > 0:
                    print(f"  - {severity}: {count} 次")

            print("\n卡顿类型分布:")
            print(f"  - 完全冻结: {type_count.get('freeze', 0)} 次")
            print(f"  - 部分卡顿: {type_count.get('partial', 0)} 次")
            print(f"  - 轻微卡顿: {type_count.get('slight', 0)} 次")

            # 计算平均置信度
            avg_confidence = np.mean([e['confidence'] for e in self.stutter_events])
            print(f"\n检测置信度: {avg_confidence:.1%}")

            print("\n详细卡顿列表（前10个最严重的）:")

            # 按持续时间排序，显示最严重的
            sorted_events = sorted(self.stutter_events, key=lambda x: x['duration'], reverse=True)

            for i, event in enumerate(sorted_events[:10], 1):
                print(f"\n#{i} [{event['severity']}] {event['start_time']:.2f}s - {event['end_time']:.2f}s")
                print(f"   持续: {event['duration']:.3f}秒")
                print(f"   类型: {event['type']}, 置信度: {event['confidence']:.1%}")
                print(f"   影响帧数: {event['frame_count']} 帧")

            if len(self.stutter_events) > 10:
                print(f"\n... 还有 {len(self.stutter_events) - 10} 处卡顿")

            # 输出卡顿时间分布
            print("\n卡顿时间分布:")
            time_segments = [0, 0, 0, 0]  # 0-25%, 25-50%, 50-75%, 75-100%
            for event in self.stutter_events:
                segment = int((event['start_time'] / video_duration) * 4)
                if segment < 4:
                    time_segments[segment] += 1

            segment_names = ["0-25%", "25-50%", "50-75%", "75-100%"]
            for i, count in enumerate(time_segments):
                if count > 0:
                    print(f"  - {segment_names[i]}: {count} 处卡顿")

        else:
            print("\n✅ 视频播放流畅，未检测到明显卡顿")

        print("\n" + "=" * 60)

        # 导出结果到文件（可选）
        self._export_results()

    def _export_results(self):
        """导出检测结果到文件"""
        if not self.stutter_events:
            return

        output_file = os.path.splitext(self.video_path)[0] + "_stutter_report.txt"

        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"视频卡顿检测报告\n")
                f.write(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"视频文件: {os.path.basename(self.video_path)}\n")
                f.write(f"检测到卡顿: {len(self.stutter_events)} 处\n\n")

                f.write("详细卡顿列表:\n")
                for i, event in enumerate(self.stutter_events, 1):
                    f.write(f"{i}. [{event['severity']}] {event['start_time']:.2f}s - {event['end_time']:.2f}s, ")
                    f.write(f"持续{event['duration']:.3f}秒, 置信度{event['confidence']:.1%}\n")

            print(f"\n报告已保存到: {output_file}")

        except Exception as e:
            if self.debug:
                print(f"保存报告失败: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='高精度视频卡顿检测工具 v3.0（优化版）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s video.mp4                    # 检测普通视频
  %(prog)s screen_record.mp4 -s         # 检测手机录屏
  %(prog)s video.mp4 -d                 # 开启调试模式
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
        # 检查必要的依赖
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
