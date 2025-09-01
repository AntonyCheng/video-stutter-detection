"""
高精度视频卡顿检测工具 v2.0
使用多种特征综合判断，大幅提升检测准确率
"""

import argparse
import os
import sys
import warnings
from collections import deque

import cv2
import matplotlib as mpl
import numpy as np
from skimage.metrics import structural_similarity as ssim

warnings.filterwarnings('ignore')

# 解决matplotlib中文显示问题
mpl.rcParams['font.sans-serif'] = ['DejaVu Sans']
mpl.rcParams['axes.unicode_minus'] = False


class AdvancedStutterDetector:
    """高级视频卡顿检测器"""

    def __init__(self, video_path, is_screen_recording=False, debug=False):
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
        self.cap = cv2.VideoCapture(video_path)

        # 获取视频基本信息
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 自适应参数设置
        self._setup_adaptive_parameters()

        # 结果存储
        self.stutter_events = []
        self.frame_metrics = []
        self.duplicate_frames = []
        self.motion_scores = []

        print(f"\n=== 视频信息 ===")
        print(f"文件: {os.path.basename(video_path)}")
        print(f"分辨率: {self.width}x{self.height}")
        print(f"帧率: {self.fps:.2f} FPS")
        print(f"总帧数: {self.frame_count}")
        print(f"时长: {self._format_time(self.frame_count / self.fps)}")
        print(f"模式: {'手机录屏检测' if is_screen_recording else '普通视频检测'}")
        print(f"检测策略: 多特征融合检测")
        print("")

    def _setup_adaptive_parameters(self):
        """根据视频特性自适应设置参数"""
        # 根据分辨率调整处理策略
        total_pixels = self.width * self.height

        # 降采样参数
        if total_pixels > 1920 * 1080:  # 超过1080p
            self.resize_factor = 0.5
            print(f"检测到高分辨率视频，将降采样至 {int(self.width * 0.5)}x{int(self.height * 0.5)}")
        elif total_pixels > 1280 * 720:  # 超过720p
            self.resize_factor = 0.75
        else:
            self.resize_factor = 1.0

        # 检测参数
        if self.is_screen_recording:
            # 录屏视频参数
            self.hash_threshold = 0  # 完全相同的帧
            self.ssim_threshold = 0.99  # SSIM阈值
            self.motion_threshold = 0.001  # 运动阈值
            self.min_freeze_frames = max(2, int(self.fps * 0.05))  # 最少卡顿帧数
        else:
            # 普通视频参数
            self.hash_threshold = 5  # 哈希差异容忍度
            self.ssim_threshold = 0.98
            self.motion_threshold = 0.01
            self.min_freeze_frames = max(3, int(self.fps * 0.1))

        # 缓冲区大小
        self.buffer_size = min(10, max(3, int(self.fps * 0.2)))

    def _format_time(self, seconds):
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

    def _compute_frame_hash(self, frame):
        """计算帧的感知哈希"""
        # 缩小图像以提高计算速度
        small = cv2.resize(frame, (32, 32))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # 计算DCT
        dct = cv2.dct(np.float32(gray))
        dct_low = dct[:8, :8]  # 只取低频部分

        # 计算平均值
        avg = np.mean(dct_low)

        # 生成哈希
        hash_str = ''
        for i in range(8):
            for j in range(8):
                hash_str += '1' if dct_low[i, j] > avg else '0'

        return hash_str

    def _hamming_distance(self, hash1, hash2):
        """计算汉明距离"""
        return sum(c1 != c2 for c1, c2 in zip(hash1, hash2))

    def _compute_optical_flow_score(self, prev_frame, curr_frame):
        """计算光流运动分数"""
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        # 使用Farneback光流
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        # 计算运动幅度
        magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)

        # 返回平均运动幅度
        return np.mean(magnitude)

    def _detect_duplicate_frames(self, frame_buffer):
        """检测重复帧"""
        if len(frame_buffer) < 2:
            return False, 0

        # 使用哈希比较
        hashes = [self._compute_frame_hash(f) for f in frame_buffer]

        # 检查连续相同帧
        duplicate_count = 1
        for i in range(1, len(hashes)):
            distance = self._hamming_distance(hashes[i - 1], hashes[i])
            if distance <= self.hash_threshold:
                duplicate_count += 1
            else:
                break

        is_duplicate = duplicate_count >= self.min_freeze_frames
        return is_duplicate, duplicate_count

    def _detect_network_artifacts(self, frame):
        """检测网络卡顿特有的artifacts（马赛克、块状失真）"""
        if not self.is_screen_recording:
            return False, 0

        # 边缘检测找块状边界
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        # 检测水平和垂直线（块状失真的特征）
        lines = cv2.HoughLinesP(edges, 1, np.pi / 2, threshold=50, minLineLength=30, maxLineGap=10)

        if lines is not None:
            # 统计水平和垂直线的数量
            horizontal_lines = 0
            vertical_lines = 0

            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)

                if angle < 10 or angle > 170:  # 水平线
                    horizontal_lines += 1
                elif 80 < angle < 100:  # 垂直线
                    vertical_lines += 1

            # 如果有大量规则的水平和垂直线，可能是块状失真
            block_score = (horizontal_lines + vertical_lines) / 100.0
            is_blocky = block_score > 0.3

            return is_blocky, block_score

        return False, 0

    def _analyze_frame_sequence(self, frames, start_idx):
        """综合分析一段帧序列"""
        if len(frames) < 2:
            return None

        analysis = {
            'start_frame': start_idx,
            'frame_count': len(frames),
            'is_stutter': False,
            'stutter_type': None,
            'confidence': 0.0
        }

        # 1. 检测重复帧
        is_duplicate, dup_count = self._detect_duplicate_frames(frames)

        # 2. 计算SSIM相似度
        ssim_scores = []
        for i in range(1, len(frames)):
            score = ssim(cv2.cvtColor(frames[i - 1], cv2.COLOR_BGR2GRAY),
                         cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY))
            ssim_scores.append(score)

        avg_ssim = np.mean(ssim_scores) if ssim_scores else 0

        # 3. 计算运动分数
        motion_scores = []
        for i in range(1, min(len(frames), 5)):  # 只检查前几帧以节省计算
            motion = self._compute_optical_flow_score(frames[i - 1], frames[i])
            motion_scores.append(motion)

        avg_motion = np.mean(motion_scores) if motion_scores else 0

        # 4. 检测网络artifacts（仅录屏视频）
        has_artifacts = False
        if self.is_screen_recording and len(frames) > 0:
            has_artifacts, _ = self._detect_network_artifacts(frames[-1])

        # 5. 综合判断
        if is_duplicate and avg_ssim > self.ssim_threshold:
            # 确认是卡顿
            analysis['is_stutter'] = True
            analysis['confidence'] = min(1.0, avg_ssim)

            if avg_motion < self.motion_threshold:
                analysis['stutter_type'] = 'freeze'  # 完全冻结
            else:
                analysis['stutter_type'] = 'partial'  # 部分卡顿

            if has_artifacts:
                analysis['stutter_type'] = 'network'  # 网络卡顿

        # 存储详细指标
        analysis['metrics'] = {
            'duplicate_count': dup_count,
            'avg_ssim': avg_ssim,
            'avg_motion': avg_motion,
            'has_artifacts': has_artifacts
        }

        return analysis

    def detect_stutters(self):
        """主检测函数 - 使用多特征融合检测"""
        print("开始高精度卡顿检测...")
        print(f"使用策略: {'录屏优化' if self.is_screen_recording else '通用检测'}")

        frame_buffer = deque(maxlen=self.buffer_size)
        frame_idx = 0
        last_progress = 0

        # 卡顿状态跟踪
        in_stutter = False
        stutter_start = None
        stutter_frames = []

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            # 降采样处理
            if self.resize_factor < 1.0:
                process_frame = cv2.resize(frame, None, fx=self.resize_factor, fy=self.resize_factor)
            else:
                process_frame = frame

            frame_buffer.append(process_frame)

            # 当缓冲区满时进行分析
            if len(frame_buffer) >= self.buffer_size:
                analysis = self._analyze_frame_sequence(
                    list(frame_buffer),
                    frame_idx - len(frame_buffer) + 1
                )

                if analysis and analysis['is_stutter']:
                    if not in_stutter:
                        # 新的卡顿开始
                        in_stutter = True
                        stutter_start = frame_idx - self.buffer_size + 1
                        stutter_frames = [analysis]
                    else:
                        # 卡顿持续
                        stutter_frames.append(analysis)
                else:
                    if in_stutter:
                        # 卡顿结束，记录事件
                        self._record_stutter_event(stutter_start, frame_idx - 1, stutter_frames)
                        in_stutter = False
                        stutter_frames = []

                # 记录帧指标
                if analysis:
                    self.frame_metrics.append({
                        'frame': frame_idx,
                        'ssim': analysis['metrics']['avg_ssim'],
                        'motion': analysis['metrics']['avg_motion'],
                        'is_stutter': analysis['is_stutter']
                    })

            frame_idx += 1

            # 显示进度
            progress = int((frame_idx / self.frame_count) * 100)
            if progress > last_progress and progress % 5 == 0:
                print(f"进度: {progress}% ({frame_idx}/{self.frame_count})")
                last_progress = progress

        # 处理最后可能未结束的卡顿
        if in_stutter:
            self._record_stutter_event(stutter_start, frame_idx - 1, stutter_frames)

        self.cap.release()

        # 后处理：合并相邻的短卡顿
        self._post_process_stutters()

        print(f"\n检测完成！发现 {len(self.stutter_events)} 处卡顿")
        return self.stutter_events

    def _record_stutter_event(self, start_frame, end_frame, stutter_analyses):
        """记录卡顿事件"""
        duration = (end_frame - start_frame + 1) / self.fps

        # 只记录超过最小时长的卡顿
        if duration >= 0.05:  # 50ms以上
            # 计算平均置信度
            avg_confidence = np.mean([a['confidence'] for a in stutter_analyses])

            # 判断卡顿类型
            stutter_types = [a['stutter_type'] for a in stutter_analyses]
            if 'network' in stutter_types:
                stutter_type = 'network'
            elif 'freeze' in stutter_types:
                stutter_type = 'freeze'
            else:
                stutter_type = 'partial'

            self.stutter_events.append({
                'start_frame': start_frame,
                'end_frame': end_frame,
                'duration': duration,
                'start_time': start_frame / self.fps,
                'end_time': end_frame / self.fps,
                'severity': self._calculate_severity(duration),
                'type': stutter_type,
                'confidence': avg_confidence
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
                current_event['duration'] = (current_event['end_frame'] - current_event['start_frame'] + 1) / self.fps
                current_event['severity'] = self._calculate_severity(current_event['duration'])
                current_event['confidence'] = max(current_event['confidence'], event['confidence'])
            else:
                # 保存当前事件，开始新事件
                merged_events.append(current_event)
                current_event = event

        merged_events.append(current_event)

        # 过滤低置信度的事件
        self.stutter_events = [e for e in merged_events if e['confidence'] > 0.8]

    def _calculate_severity(self, duration):
        """计算卡顿严重程度"""
        if duration < 0.1:
            return "轻微"
        elif duration < 0.3:
            return "中等"
        else:
            return "严重"

    def generate_report(self):
        """生成检测报告"""
        print("\n" + "=" * 50)
        print("视频卡顿检测报告（高精度版）")
        print("=" * 50)

        video_duration = self.frame_count / self.fps
        total_stutter_time = sum(e['duration'] for e in self.stutter_events)

        print(f"视频文件: {os.path.basename(self.video_path)}")
        print(f"视频时长: {self._format_time(video_duration)}")
        print(f"检测到卡顿: {len(self.stutter_events)} 处")

        if self.stutter_events:
            print(f"总卡顿时长: {self._format_time(total_stutter_time)}")
            print(f"卡顿占比: {(total_stutter_time / video_duration) * 100:.2f}%")

            # 按类型统计
            type_count = {'freeze': 0, 'partial': 0, 'network': 0}
            for event in self.stutter_events:
                type_count[event['type']] += 1

            print("\n卡顿类型分布:")
            print(f"  - 完全冻结: {type_count['freeze']} 次")
            print(f"  - 部分卡顿: {type_count['partial']} 次")
            if self.is_screen_recording:
                print(f"  - 网络卡顿: {type_count['network']} 次")

            print("\n详细卡顿列表:")
            for i, event in enumerate(self.stutter_events[:10], 1):  # 只显示前10个
                print(f"\n#{i} [{event['severity']}] {event['start_time']:.2f}s - {event['end_time']:.2f}s")
                print(f"   持续: {event['duration']:.3f}秒, 类型: {event['type']}, 置信度: {event['confidence']:.2%}")

            if len(self.stutter_events) > 10:
                print(f"\n... 还有 {len(self.stutter_events) - 10} 处卡顿")
        else:
            print("\n✅ 视频播放流畅，未检测到明显卡顿")

        print("\n" + "=" * 50)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='高精度视频卡顿检测工具 v2.0',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('video_file', help='视频文件路径')
    parser.add_argument('--screen-recording', '-s', action='store_true',
                        help='指定视频为手机录屏')
    parser.add_argument('--debug', '-d', action='store_true',
                        help='输出调试信息')

    args = parser.parse_args()

    if not os.path.exists(args.video_file):
        print(f"错误: 文件不存在 - {args.video_file}")
        sys.exit(1)

    try:
        detector = AdvancedStutterDetector(
            args.video_file,
            is_screen_recording=args.screen_recording,
            debug=args.debug
        )

        detector.detect_stutters()
        detector.generate_report()

    except Exception as e:
        print(f"\n错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
