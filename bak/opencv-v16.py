import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple
import time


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
        self.cap = cv2.VideoCapture(video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.freeze_events = []

    def calculate_frame_similarity(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """
        计算两帧之间的相似度

        使用结构相似性指数(SSIM)来比较两帧
        """
        # 转换为灰度图
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # 计算SSIM
        score = self._compute_ssim(gray1, gray2)
        return score

    def _compute_ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """计算SSIM (结构相似性指数)"""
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

        Args:
            duration: 卡顿时长（秒）

        Returns:
            严重程度：轻度、中度、重度
        """
        if duration < 0.1:
            return "正常"
        elif 0.1 <= duration < 0.25:
            return "轻度卡顿"
        elif 0.25 <= duration < 0.5:
            return "中度卡顿"
        else:
            return "重度卡顿"

    def detect_freezes(self, progress_callback=None) -> List[FreezeEvent]:
        """
        检测视频中的所有卡顿

        Args:
            progress_callback: 进度回调函数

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
        prev_frame = cv2.resize(prev_frame, None, fx=scale_factor, fy=scale_factor)

        frame_count = 1
        freeze_start_frame = None
        freeze_start_time = None

        while True:
            ret, curr_frame = self.cap.read()
            if not ret:
                break

            # 调整当前帧大小
            curr_frame = cv2.resize(curr_frame, None, fx=scale_factor, fy=scale_factor)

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

                freeze_start_frame = None
                freeze_start_time = None

            prev_frame = curr_frame
            frame_count += 1

            # 进度回调
            if progress_callback and frame_count % 30 == 0:
                progress = (frame_count / self.total_frames) * 100
                progress_callback(progress)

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

        self.cap.release()
        return self.freeze_events

    def generate_report(self) -> str:
        """生成检测报告"""
        if not self.freeze_events:
            return "未检测到卡顿"

        report = []
        report.append(f"=== 视频卡顿检测报告 ===")
        report.append(f"视频路径: {self.video_path}")
        report.append(f"视频FPS: {self.fps:.2f}")
        report.append(f"总帧数: {self.total_frames}")
        report.append(f"检测到卡顿次数: {len(self.freeze_events)}")
        report.append("")

        # 统计各级别卡顿
        severity_count = {"轻度卡顿": 0, "中度卡顿": 0, "重度卡顿": 0}
        total_freeze_time = 0

        for event in self.freeze_events:
            severity_count[event.severity] = severity_count.get(event.severity, 0) + 1
            total_freeze_time += event.duration

        report.append("=== 卡顿统计 ===")
        for severity, count in severity_count.items():
            if count > 0:
                report.append(f"{severity}: {count}次")
        report.append(f"总卡顿时长: {total_freeze_time:.2f}秒")
        report.append("")

        # 详细卡顿列表
        report.append("=== 卡顿详情 ===")
        for i, event in enumerate(self.freeze_events, 1):
            report.append(f"{i}. {event.severity}")
            report.append(f"   时间: {event.start_time:.2f}s - {event.end_time:.2f}s")
            report.append(f"   持续: {event.duration:.3f}秒")
            report.append(f"   帧范围: {event.start_frame} - {event.end_frame}")
            report.append("")

        return "\n".join(report)


def main():
    """主函数示例"""
    # 使用示例
    video_path = "../test.mp4"  # 替换为你的视频路径

    def progress_callback(progress):
        print(f"检测进度: {progress:.1f}%", end='\r')

    # 创建检测器
    detector = VideoFreezeDetector(video_path, similarity_threshold=0.98)

    print("开始检测视频卡顿...")
    start_time = time.time()

    # 执行检测
    freeze_events = detector.detect_freezes(progress_callback)

    end_time = time.time()
    print(f"\n检测完成，用时: {end_time - start_time:.2f}秒")

    # 生成并打印报告
    report = detector.generate_report()
    print("\n" + report)

    # 可选：保存报告到文件
    with open("freeze_detection_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print("\n报告已保存到: freeze_detection_report.txt")


if __name__ == "__main__":
    main()
