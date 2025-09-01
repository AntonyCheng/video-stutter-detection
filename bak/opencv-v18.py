import cv2
import numpy as np
from dataclasses import dataclass
from typing import List
import time
import sys
import os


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

    def __init__(self, video_path: str):
        """初始化检测器"""
        self.video_path = video_path
        self.cap = None
        self.fps = 0
        self.total_frames = 0
        self.freeze_events = []
        self._initialize_video()

    def _initialize_video(self):
        """初始化视频"""
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"无法打开视频文件: {self.video_path}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if self.fps <= 0 or self.total_frames <= 0:
            raise ValueError("无法获取视频信息")

        print(f"\n视频信息:")
        print(f"  - FPS: {self.fps:.2f}")
        print(f"  - 总帧数: {self.total_frames}")
        print(f"  - 时长: {self.total_frames / self.fps:.2f}秒")

    def are_frames_identical(self, frame1: np.ndarray, frame2: np.ndarray) -> bool:
        """
        判断两帧是否完全相同（真正的卡顿）
        只有当两帧几乎完全一样时才返回True
        """
        # 转换为灰度图进行比较
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # 计算两帧的差异
        diff = cv2.absdiff(gray1, gray2)

        # 统计有多少像素发生了变化（阈值设为10，过滤轻微噪声）
        changed_pixels = np.sum(diff > 10)
        total_pixels = diff.shape[0] * diff.shape[1]
        change_ratio = changed_pixels / total_pixels

        # 如果变化的像素少于0.1%（千分之一），认为是同一帧
        # 这个阈值非常严格，只有真正的卡顿才会被检测到
        return change_ratio < 0.001

    def classify_freeze_severity(self, duration: float) -> str:
        """根据卡顿时长分类严重程度"""
        if duration < 0.1:
            return "正常"
        elif 0.1 <= duration < 0.25:
            return "轻度卡顿"
        elif 0.25 <= duration < 0.5:
            return "中度卡顿"
        else:
            return "重度卡顿"

    def print_progress_bar(self, current: int, total: int, freeze_count: int):
        """打印进度条"""
        bar_length = 50
        percent = current / total
        filled_length = int(bar_length * percent)

        bar = '█' * filled_length + '░' * (bar_length - filled_length)

        sys.stdout.write(f'\r进度: |{bar}| {percent * 100:.1f}% | 已检测到 {freeze_count} 个卡顿')
        sys.stdout.flush()

        if current == total:
            print()  # 完成时换行

    def detect_freezes(self) -> List[FreezeEvent]:
        """检测视频中的所有卡顿"""
        print("\n开始检测卡顿...")
        print("-" * 60)

        self.freeze_events = []
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        ret, prev_frame = self.cap.read()
        if not ret:
            print("无法读取视频")
            return []

        # 缩小图像以提高处理速度（缩小到原来的一半）
        height, width = prev_frame.shape[:2]
        new_width = width // 2
        new_height = height // 2
        prev_frame = cv2.resize(prev_frame, (new_width, new_height))

        frame_count = 1
        freeze_start_frame = None
        freeze_start_time = None
        identical_frame_count = 0

        start_time = time.time()

        while True:
            ret, curr_frame = self.cap.read()
            if not ret:
                break

            # 缩小当前帧
            curr_frame = cv2.resize(curr_frame, (new_width, new_height))

            # 检查两帧是否相同
            frames_identical = self.are_frames_identical(prev_frame, curr_frame)

            if frames_identical:
                # 发现相同帧
                identical_frame_count += 1
                if freeze_start_frame is None:
                    freeze_start_frame = frame_count - 1
                    freeze_start_time = (frame_count - 1) / self.fps
            else:
                # 帧不同，检查是否刚结束一段卡顿
                if freeze_start_frame is not None:
                    # 至少要有3帧相同才认为是卡顿（避免误判）
                    if identical_frame_count >= 3:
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

                    # 重置
                    freeze_start_frame = None
                    freeze_start_time = None
                    identical_frame_count = 0

            # 更新前一帧
            prev_frame = curr_frame.copy()
            frame_count += 1

            # 每30帧更新一次进度条
            if frame_count % 30 == 0 or frame_count == self.total_frames:
                self.print_progress_bar(frame_count, self.total_frames, len(self.freeze_events))

        # 处理视频结束时的卡顿
        if freeze_start_frame is not None and identical_frame_count >= 3:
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

        # 确保进度条显示100%
        self.print_progress_bar(self.total_frames, self.total_frames, len(self.freeze_events))

        self.cap.release()

        elapsed_time = time.time() - start_time
        print(f"\n检测完成！用时: {elapsed_time:.1f}秒")

        return self.freeze_events

    def generate_report(self) -> str:
        """生成检测报告"""
        lines = []
        lines.append("\n" + "=" * 60)
        lines.append("            视频卡顿检测报告")
        lines.append("=" * 60)
        lines.append(f"视频文件: {os.path.basename(self.video_path)}")
        lines.append(f"视频时长: {self.total_frames / self.fps:.2f}秒")
        lines.append(f"视频帧率: {self.fps:.2f} FPS")
        lines.append("")

        if not self.freeze_events:
            lines.append("✅ 好消息！视频播放流畅，未检测到卡顿。")
            lines.append("=" * 60)
            return "\n".join(lines)

        lines.append(f"⚠️ 检测到 {len(self.freeze_events)} 处卡顿")
        lines.append("")

        # 统计
        severity_count = {"轻度卡顿": 0, "中度卡顿": 0, "重度卡顿": 0}
        total_freeze_duration = 0

        for event in self.freeze_events:
            if event.severity in severity_count:
                severity_count[event.severity] += 1
            total_freeze_duration += event.duration

        lines.append("【卡顿统计】")
        for severity, count in severity_count.items():
            if count > 0:
                lines.append(f"  • {severity}: {count}次")

        video_duration = self.total_frames / self.fps
        freeze_percentage = (total_freeze_duration / video_duration) * 100
        lines.append(f"  • 总卡顿时长: {total_freeze_duration:.2f}秒")
        lines.append(f"  • 卡顿占比: {freeze_percentage:.1f}%")
        lines.append("")

        # 详细列表
        lines.append("【卡顿详情】")
        for i, event in enumerate(self.freeze_events, 1):
            lines.append(f"\n  {i}. {event.severity}")
            lines.append(f"     发生时间: {event.start_time:.2f}秒")
            lines.append(f"     持续时长: {event.duration:.2f}秒")
            lines.append(f"     影响帧数: {event.end_frame - event.start_frame + 1}帧")

        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)


def main():
    """主程序"""
    print("=" * 60)
    print("          视频卡顿检测工具 v1.0")
    print("=" * 60)

    # 获取视频文件路径
    video_path = input("\n请输入视频文件路径（可以直接拖拽文件到这里）: ").strip()

    # 去除可能的引号
    video_path = video_path.strip('"').strip("'")

    # 检查文件是否存在
    if not os.path.exists(video_path):
        print(f"\n❌ 错误: 找不到文件 '{video_path}'")
        print("请检查文件路径是否正确")
        input("\n按回车键退出...")
        return

    # 检查是否是视频文件
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']
    if not any(video_path.lower().endswith(ext) for ext in video_extensions):
        print(f"\n⚠️ 警告: 文件可能不是视频文件")
        continue_check = input("是否继续检测？(y/n): ").strip().lower()
        if continue_check != 'y':
            return

    try:
        # 创建检测器并执行检测
        detector = VideoFreezeDetector(video_path)
        detector.detect_freezes()

        # 生成报告
        report = detector.generate_report()
        print(report)

        # 保存报告
        report_filename = f"卡顿检测报告_{os.path.splitext(os.path.basename(video_path))[0]}.txt"
        with open(report_filename, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n📄 报告已保存到: {report_filename}")

    except Exception as e:
        print(f"\n❌ 检测过程中出错: {e}")

    input("\n按回车键退出...")


if __name__ == "__main__":
    main()
