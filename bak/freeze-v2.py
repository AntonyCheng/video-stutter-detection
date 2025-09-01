import cv2
import numpy as np
from typing import List, Tuple
import argparse
from dataclasses import dataclass
import json


@dataclass
class FreezeSegment:
    """冻结片段的数据结构"""
    start_time: float  # 开始时间（秒）
    end_time: float  # 结束时间（秒）
    start_frame: int  # 开始帧
    end_frame: int  # 结束帧

    def to_dict(self):
        return {
            'start_time': round(self.start_time, 3),
            'end_time': round(self.end_time, 3),
            'duration': round(self.end_time - self.start_time, 3),
            'start_frame': self.start_frame,
            'end_frame': self.end_frame
        }


class VideoFreezeDetector:
    def __init__(self, video_path: str, freeze_duration: float = 1.0,
                 similarity_threshold: float = 0.98, frame_skip: int = 1):
        """
        初始化视频冻结检测器

        Args:
            video_path: 视频文件路径
            freeze_duration: 判定为冻结的最小持续时间（秒）
            similarity_threshold: 相似度阈值（0-1），越接近1表示越相似
            frame_skip: 跳帧数，用于加速处理（1表示不跳帧）
        """
        self.video_path = video_path
        self.freeze_duration = freeze_duration
        self.similarity_threshold = similarity_threshold
        self.frame_skip = frame_skip

        # 打开视频
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")

        # 获取视频信息
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.freeze_frame_threshold = int(self.freeze_duration * self.fps / self.frame_skip)

        print(f"视频信息:")
        print(f"  - FPS: {self.fps}")
        print(f"  - 总帧数: {self.total_frames}")
        print(f"  - 冻结判定阈值: {self.freeze_duration}秒 ({self.freeze_frame_threshold}个检测帧)")

    def calculate_frame_similarity(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """
        计算两帧之间的相似度
        使用结构相似性指数（SSIM）
        """
        # 转换为灰度图
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # 计算SSIM
        from skimage.metrics import structural_similarity as ssim
        similarity = ssim(gray1, gray2)

        return similarity

    def calculate_frame_difference(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """
        计算两帧之间的差异（替代方案，更快但可能不够精确）
        """
        # 转换为灰度图
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # 计算差异
        diff = cv2.absdiff(gray1, gray2)

        # 归一化差异值
        mean_diff = np.mean(diff) / 255.0

        # 转换为相似度（0-1）
        similarity = 1.0 - mean_diff

        return similarity

    def detect_freezes(self, use_ssim: bool = False) -> List[FreezeSegment]:
        """
        检测视频中的冻结片段

        Args:
            use_ssim: 是否使用SSIM算法（更准确但更慢）

        Returns:
            冻结片段列表
        """
        freeze_segments = []

        # 读取第一帧
        ret, prev_frame = self.cap.read()
        if not ret:
            return freeze_segments

        # 缩小图像以加速处理
        scale_factor = 0.5
        prev_frame = cv2.resize(prev_frame, None, fx=scale_factor, fy=scale_factor)

        freeze_start_frame = None
        freeze_count = 0
        frame_idx = 0

        print("\n开始检测...")

        while True:
            # 跳帧
            for _ in range(self.frame_skip):
                ret, current_frame = self.cap.read()
                frame_idx += 1

            if not ret:
                # 检查是否有未结束的冻结片段
                if freeze_start_frame is not None and freeze_count >= self.freeze_frame_threshold:
                    end_frame = frame_idx - 1
                    segment = FreezeSegment(
                        start_time=freeze_start_frame / self.fps,
                        end_time=end_frame / self.fps,
                        start_frame=freeze_start_frame,
                        end_frame=end_frame
                    )
                    freeze_segments.append(segment)
                break

            # 缩小当前帧
            current_frame = cv2.resize(current_frame, None, fx=scale_factor, fy=scale_factor)

            # 计算相似度
            if use_ssim:
                similarity = self.calculate_frame_similarity(prev_frame, current_frame)
            else:
                similarity = self.calculate_frame_difference(prev_frame, current_frame)

            # 判断是否冻结
            if similarity >= self.similarity_threshold:
                if freeze_start_frame is None:
                    freeze_start_frame = frame_idx - self.frame_skip
                freeze_count += 1
            else:
                # 检查是否需要记录冻结片段
                if freeze_start_frame is not None and freeze_count >= self.freeze_frame_threshold:
                    end_frame = frame_idx - self.frame_skip
                    segment = FreezeSegment(
                        start_time=freeze_start_frame / self.fps,
                        end_time=end_frame / self.fps,
                        start_frame=freeze_start_frame,
                        end_frame=end_frame
                    )
                    freeze_segments.append(segment)
                    print(f"  发现冻结: {segment.start_time:.2f}s - {segment.end_time:.2f}s")

                # 重置
                freeze_start_frame = None
                freeze_count = 0

            # 更新进度
            if frame_idx % 100 == 0:
                progress = (frame_idx / self.total_frames) * 100
                print(f"  进度: {progress:.1f}% ({frame_idx}/{self.total_frames})")

            prev_frame = current_frame

        self.cap.release()
        return freeze_segments

    def save_results(self, freeze_segments: List[FreezeSegment], output_file: str = None):
        """保存检测结果"""
        if output_file is None:
            output_file = self.video_path.rsplit('.', 1)[0] + '_freeze_detection.json'

        results = {
            'video_path': self.video_path,
            'settings': {
                'freeze_duration_threshold': self.freeze_duration,
                'similarity_threshold': self.similarity_threshold,
                'frame_skip': self.frame_skip
            },
            'freeze_segments': [seg.to_dict() for seg in freeze_segments],
            'total_freeze_segments': len(freeze_segments),
            'total_freeze_duration': sum(seg.end_time - seg.start_time for seg in freeze_segments)
        }

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"\n结果已保存到: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='检测视频中的画面冻结')
    parser.add_argument('video_path', help='视频文件路径')
    parser.add_argument('-d', '--duration', type=float, default=1.0,
                        help='判定为冻结的最小持续时间（秒），默认1秒')
    parser.add_argument('-t', '--threshold', type=float, default=0.98,
                        help='相似度阈值（0-1），默认0.98')
    parser.add_argument('-s', '--skip', type=int, default=1,
                        help='跳帧数，用于加速处理，默认1（不跳帧）')
    parser.add_argument('--ssim', action='store_true',
                        help='使用SSIM算法（更准确但更慢）')
    parser.add_argument('-o', '--output', type=str, default=None,
                        help='输出结果文件路径')

    args = parser.parse_args()

    try:
        # 创建检测器
        detector = VideoFreezeDetector(
            video_path=args.video_path,
            freeze_duration=args.duration,
            similarity_threshold=args.threshold,
            frame_skip=args.skip
        )

        # 执行检测
        freeze_segments = detector.detect_freezes(use_ssim=args.ssim)

        # 输出结果
        print(f"\n检测完成！")
        print(f"发现 {len(freeze_segments)} 个冻结片段:")
        for i, segment in enumerate(freeze_segments, 1):
            duration = segment.end_time - segment.start_time
            print(f"  {i}. {segment.start_time:.3f}s - {segment.end_time:.3f}s (持续{duration:.3f}秒)")

        # 保存结果
        detector.save_results(freeze_segments, args.output)

    except Exception as e:
        print(f"错误: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
