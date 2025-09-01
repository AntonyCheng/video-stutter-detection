import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Callable
import time
import sys


@dataclass
class FreezeEvent:
    """卡顿事件数据类"""
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    duration: float
    severity: str  # 轻度、中度、重度


class VideoFreezeDetector:
    """视频卡顿检测器"""

    def __init__(self, video_path: str, similarity_threshold: float = 0.98):
        """
        初始化检测器

        Args:
            video_path: 视频文件路径
            similarity_threshold: 帧相似度阈值，超过此值认为是同一帧
        """
        self.video_path = video_path
        self.similarity_threshold = similarity_threshold
        self.cap = None
        self.fps = 0
        self.total_frames = 0
        self.freeze_events = []
        self._initialize_video()

    def _initialize_video(self):
        """初始化视频捕获对象"""
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"无法打开视频文件: {self.video_path}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if self.fps <= 0 or self.total_frames <= 0:
            raise ValueError("无法获取视频信息")

        print(f"视频信息: FPS={self.fps:.2f}, 总帧数={self.total_frames}")

    def calculate_frame_similarity(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """
        计算两帧之间的相似度
        使用均方误差(MSE)和结构相似性的组合
        """
        # 转换为灰度图
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # 方法1：计算MSE（更快）
        mse = np.mean((gray1 - gray2) ** 2)
        # 将MSE转换为相似度分数（0-1）
        similarity = 1 - (mse / (255.0 ** 2))

        return similarity

    def _compute_ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """计算SSIM (结构相似性指数) - 备用的更精确方法"""
        C1 = 6.5025
        C2 = 58.5225

        img1 = img1.astype(np.float64)
        img2 = img2.astype(np.float64)

        kernel = cv2.getGaussianKernel(11, 1.5)
        window = np.outer(kernel, kernel.transpose())

        mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
        mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
        sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
        sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        return ssim_map.mean()

    def classify_freeze_severity(self, duration: float) -> str:
        """
        根据卡顿时长分类严重程度
        """
        if duration < 0.1:
            return "正常"
        elif 0.1 <= duration < 0.25:
            return "轻度卡顿"
        elif 0.25 <= duration < 0.5:
            return "中度卡顿"
        else:
            return "重度卡顿"

    def print_progress_bar(self, current: int, total: int, prefix: str = '', suffix: str = '', length: int = 50):
        """打印进度条"""
        percent = 100 * (current / float(total))
        filled_length = int(length * current // total)
        bar = '█' * filled_length + '-' * (length - filled_length)

        # 使用\r实现覆盖打印
        sys.stdout.write(f'\r{prefix} |{bar}| {percent:.1f}% {suffix}')
        sys.stdout.flush()

        # 完成时换行
        if current == total:
            print()

    def detect_freezes(self, progress_callback: Optional[Callable] = None,
                       use_progress_bar: bool = True) -> List[FreezeEvent]:
        """
        检测视频中的所有卡顿

        Args:
            progress_callback: 自定义进度回调函数
            use_progress_bar: 是否使用内置进度条

        Returns:
            卡顿事件列表
        """
        self.freeze_events = []
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        ret, prev_frame = self.cap.read()
        if not ret:
            print("无法读取视频")
            return []

        # 调整帧大小以提高处理速度
        scale_factor = 0.5
        height, width = prev_frame.shape[:2]
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        prev_frame = cv2.resize(prev_frame, (new_width, new_height))

        frame_count = 1
        freeze_start_frame = None
        freeze_start_time = None

        print(f"开始检测，共 {self.total_frames} 帧...")
        start_detection_time = time.time()

        while True:
            ret, curr_frame = self.cap.read()
            if not ret:
                break

            # 调整当前帧大小
            curr_frame = cv2.resize(curr_frame, (new_width, new_height))

            # 计算帧相似度
            similarity = self.calculate_frame_similarity(prev_frame, curr_frame)

            # 检测卡顿开始
            if similarity >= self.similarity_threshold and freeze_start_frame is None:
                freeze_start_frame = frame_count - 1
                freeze_start_time = (frame_count - 1) / self.fps

            # 检测卡顿结束
            elif similarity < self.similarity_threshold and freeze_start_frame is not None:
                freeze_end_frame = frame_count - 1
                freeze_end_time = (frame_count - 1) / self.fps
                duration = freeze_end_time - freeze_start_time

                # 只记录超过0.1秒的卡顿
                if duration >= 0.1:
                    severity = self.classify_freeze_severity(duration)
                    freeze_event = FreezeEvent(
                        start_frame=freeze_start_frame,
                        end_frame=freeze_end_frame,
                        start_time=freeze_start_time,
                        end_time=freeze_end_time,
                        duration=duration,
                        severity=severity
                    )
                    self.freeze_events.append(freeze_event)

                    # 实时显示检测到的卡顿
                    if not use_progress_bar:
                        print(
                            f"\n检测到{severity}: {freeze_start_time:.2f}s - {freeze_end_time:.2f}s (持续{duration:.3f}秒)")

                freeze_start_frame = None
                freeze_start_time = None

            prev_frame = curr_frame
            frame_count += 1

            # 更新进度
            if use_progress_bar:
                # 计算预计剩余时间
                elapsed_time = time.time() - start_detection_time
                if frame_count > 1:
                    avg_time_per_frame = elapsed_time / frame_count
                    remaining_frames = self.total_frames - frame_count
                    eta = avg_time_per_frame * remaining_frames
                    suffix = f'已检测到 {len(self.freeze_events)} 个卡顿 | ETA: {eta:.1f}s'
                else:
                    suffix = f'已检测到 {len(self.freeze_events)} 个卡顿'

                self.print_progress_bar(frame_count, self.total_frames,
                                        prefix='进度:', suffix=suffix)

            # 自定义进度回调
            if progress_callback:
                progress = (frame_count / self.total_frames) * 100
                progress_callback(frame_count, self.total_frames, progress)

        # 处理视频结束时仍在卡顿的情况
        if freeze_start_frame is not None:
            freeze_end_frame = frame_count - 1
            freeze_end_time = (frame_count - 1) / self.fps
            duration = freeze_end_time - freeze_start_time

            if duration >= 0.1:
                severity = self.classify_freeze_severity(duration)
                freeze_event = FreezeEvent(
                    start_frame=freeze_start_frame,
                    end_frame=freeze_end_frame,
                    start_time=freeze_start_time,
                    end_time=freeze_end_time,
                    duration=duration,
                    severity=severity
                )
                self.freeze_events.append(freeze_event)

        # 最终进度条更新到100%
        if use_progress_bar:
            self.print_progress_bar(self.total_frames, self.total_frames,
                                    prefix='进度:',
                                    suffix=f'完成! 共检测到 {len(self.freeze_events)} 个卡顿')

        self.cap.release()

        total_time = time.time() - start_detection_time
        print(f"\n检测完成，用时: {total_time:.2f}秒")

        return self.freeze_events

    def generate_report(self) -> str:
        """生成检测报告"""
        if not self.freeze_events:
            return "未检测到卡顿"

        report = []
        report.append(f"{'=' * 50}")
        report.append(f"        视频卡顿检测报告")
        report.append(f"{'=' * 50}")
        report.append(f"视频路径: {self.video_path}")
        report.append(f"视频FPS: {self.fps:.2f}")
        report.append(f"总帧数: {self.total_frames}")
        report.append(f"视频时长: {self.total_frames / self.fps:.2f}秒")
        report.append(f"检测阈值: {self.similarity_threshold}")
        report.append(f"检测到卡顿次数: {len(self.freeze_events)}")
        report.append("")

        # 统计各级别卡顿
        severity_count = {"轻度卡顿": 0, "中度卡顿": 0, "重度卡顿": 0}
        total_freeze_time = 0

        for event in self.freeze_events:
            severity_count[event.severity] = severity_count.get(event.severity, 0) + 1
            total_freeze_time += event.duration

        report.append(f"{'=' * 20} 卡顿统计 {'=' * 20}")
        for severity, count in severity_count.items():
            if count > 0:
                report.append(f"  {severity}: {count}次")
        report.append(f"  总卡顿时长: {total_freeze_time:.2f}秒")
        report.append(f"  卡顿占比: {(total_freeze_time / (self.total_frames / self.fps)) * 100:.2f}%")
        report.append("")

        # 详细卡顿列表
        report.append(f"{'=' * 20} 卡顿详情 {'=' * 20}")
        for i, event in enumerate(self.freeze_events, 1):
            report.append(f"{i:3d}. {event.severity}")
            report.append(f"     时间段: {event.start_time:.2f}s - {event.end_time:.2f}s")
            report.append(f"     持续时间: {event.duration:.3f}秒")
            report.append(f"     帧范围: 第{event.start_frame}帧 - 第{event.end_frame}帧")
            report.append("")

        report.append(f"{'=' * 50}")

        return "\n".join(report)


def main():
    """主函数示例"""
    import os

    # 获取视频路径
    video_path = "../test.mp4"

    # 检查文件是否存在
    if not os.path.exists(video_path):
        print(f"错误: 文件 '{video_path}' 不存在")
        return

    try:
        # 创建检测器
        print("\n初始化检测器...")
        detector = VideoFreezeDetector(video_path, similarity_threshold=0.98)

        print("\n开始检测视频卡顿...")
        print("-" * 60)

        # 执行检测（使用内置进度条）
        freeze_events = detector.detect_freezes(use_progress_bar=True)

        # 生成并打印报告
        report = detector.generate_report()
        print("\n" + report)

        # 保存报告到文件
        report_filename = f"freeze_report_{os.path.basename(video_path)}.txt"
        with open(report_filename, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n报告已保存到: {report_filename}")

    except Exception as e:
        print(f"错误: {e}")


if __name__ == "__main__":
    main()
