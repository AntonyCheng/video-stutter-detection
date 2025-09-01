import cv2
import numpy as np
import os
import subprocess
from typing import List, Tuple
import math


class VideoStutterDetector:
    """基于视频帧差异的视频卡顿检测器"""

    def __init__(self,
                 threshold: int = 30,
                 scene_cut_ratio: float = 0.02,
                 a: float = 2.5,
                 b: float = 1.25,
                 c: float = 0.1,
                 mdrop: float = 0.015,
                 target_width: int = 640,
                 target_height: int = 360):
        """
        初始化检测器参数

        Args:
            threshold: 运动像素阈值
            scene_cut_ratio: 场景切换比例
            a, b, c: 动态因子计算参数
            mdrop: 固定运动能量阈值
            target_width: 目标图像宽度
            target_height: 目标图像高度
        """
        self.threshold = threshold
        self.scene_cut_ratio = scene_cut_ratio
        self.a = a
        self.b = b
        self.c = c
        self.mdrop = mdrop
        self.target_width = target_width
        self.target_height = target_height

    def extract_frames_from_video(self, video_path: str, output_dir: str) -> List[str]:
        """
        使用ffmpeg从视频中提取帧序列

        Args:
            video_path: 视频文件路径
            output_dir: 输出目录

        Returns:
            帧图片路径列表
        """
        os.makedirs(output_dir, exist_ok=True)

        # 使用ffmpeg提取帧
        output_pattern = os.path.join(output_dir, "frame_%06d.jpg")
        cmd = [
            'ffmpeg',
            '-i', video_path,
            '-vf', f'scale={self.target_width}:{self.target_height}',
            output_pattern,
            '-y'
        ]

        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            print(f"FFmpeg error: {e}")
            return []

        # 获取所有帧文件路径
        frame_files = sorted([
            os.path.join(output_dir, f)
            for f in os.listdir(output_dir)
            if f.startswith('frame_') and f.endswith('.jpg')
        ])

        return frame_files

    def process_frames(self, frame_paths: List[str]) -> List[np.ndarray]:
        """
        处理图片序列，转换为灰度图并调整大小

        Args:
            frame_paths: 帧图片路径列表

        Returns:
            处理后的帧数组列表
        """
        processed_frames = []

        for frame_path in frame_paths:
            # 读取图片
            frame = cv2.imread(frame_path)
            if frame is None:
                continue

            # 转换为灰度图
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # 调整大小（如果需要）
            if gray_frame.shape != (self.target_height, self.target_width):
                gray_frame = cv2.resize(gray_frame, (self.target_width, self.target_height))

            processed_frames.append(gray_frame)

        return processed_frames

    def calculate_frame_differences(self, frames: List[np.ndarray]) -> List[float]:
        """
        计算相邻帧之间的差异并计算运动能量

        Args:
            frames: 帧数组列表

        Returns:
            每帧的运动能量值列表(TI2)
        """
        ti2_values = []

        for i in range(len(frames) - 1):
            # 计算相邻帧差异
            diff = np.abs(frames[i + 1].astype(np.float32) - frames[i].astype(np.float32))

            # 应用阈值
            motion_pixels = np.where(diff > self.threshold, diff, 0)

            # 计算运动能量（平方并求平均）
            motion_energy = np.mean(motion_pixels ** 2)
            ti2_values.append(motion_energy)

        # 最后一帧使用前一帧的值
        if ti2_values:
            ti2_values.append(ti2_values[-1])

        return ti2_values

    def calculate_average_motion(self, ti2_values: List[float]) -> float:
        """
        消除场景切换影响并计算平均运动水平

        Args:
            ti2_values: 运动能量值列表

        Returns:
            平均运动能量(TI2_AVG)
        """
        if not ti2_values:
            return 0.0

        # 排序TI2值
        sorted_ti2 = sorted(ti2_values)

        # 计算要消除的帧数
        cut_count = int(len(sorted_ti2) * self.scene_cut_ratio)

        # 消除最高和最低的噪声值
        if cut_count > 0 and len(sorted_ti2) > 2 * cut_count:
            filtered_ti2 = sorted_ti2[cut_count:-cut_count]
        else:
            filtered_ti2 = sorted_ti2

        # 计算平均值
        ti2_avg = np.mean(filtered_ti2) if filtered_ti2 else 0.0

        return ti2_avg

    def calculate_dynamic_factor(self, ti2_avg: float) -> float:
        """
        计算动态因子

        Args:
            ti2_avg: 平均运动能量

        Returns:
            动态因子(Dfact)
        """
        if ti2_avg <= 0:
            dfact = self.c
        else:
            dfact = self.a + self.b * math.log(ti2_avg)
            dfact = min(dfact, self.c)  # 限制在[0, c]范围内

        return dfact

    def detect_stutter(self, ti2_values: List[float], dfact: float) -> List[int]:
        """
        检测每帧是否存在卡顿

        Args:
            ti2_values: 运动能量值列表
            dfact: 动态因子

        Returns:
            卡顿检测结果列表（0: 无卡顿, 1: 存在卡顿）
        """
        stutter_results = []
        threshold = dfact * self.mdrop

        for ti2 in ti2_values:
            if ti2 <= threshold:
                stutter_results.append(1)  # 存在卡顿
            else:
                stutter_results.append(0)  # 无卡顿

        return stutter_results

    def detect_video_stutter(self, video_path: str, temp_dir: str = "./temp_frames") -> int:
        """
        主函数：检测视频是否存在卡顿

        Args:
            video_path: 视频文件路径
            temp_dir: 临时目录用于存储帧

        Returns:
            0: 无卡顿现象, 1: 存在卡顿现象
        """
        try:
            # 1. 提取视频帧
            print("正在提取视频帧...")
            frame_paths = self.extract_frames_from_video(video_path, temp_dir)
            if not frame_paths:
                print("无法提取视频帧")
                return 0

            # 2. 处理图片
            print("正在处理图片...")
            frames = self.process_frames(frame_paths)
            if len(frames) < 2:
                print("帧数不足，无法检测")
                return 0

            # 3. 计算帧差异和运动能量
            print("正在计算帧差异...")
            ti2_values = self.calculate_frame_differences(frames)

            # 4. 计算平均运动水平
            print("正在计算平均运动水平...")
            ti2_avg = self.calculate_average_motion(ti2_values)

            # 5. 计算动态因子
            print("正在计算动态因子...")
            dfact = self.calculate_dynamic_factor(ti2_avg)

            # 6. 检测卡顿
            print("正在检测卡顿...")
            stutter_results = self.detect_stutter(ti2_values, dfact)

            # 返回结果：如果有任何一帧存在卡顿，则返回1
            result = 1 if any(stutter_results) else 0

            # 输出详细信息
            print(f"\n检测结果:")
            print(f"总帧数: {len(frames)}")
            print(f"平均运动能量: {ti2_avg:.4f}")
            print(f"动态因子: {dfact:.4f}")
            print(f"卡顿帧数: {sum(stutter_results)}")
            print(f"卡顿比例: {sum(stutter_results) / len(stutter_results) * 100:.2f}%")
            print(f"最终结果: {'存在卡顿' if result == 1 else '无卡顿'}")

            # 清理临时文件
            self._cleanup_temp_files(temp_dir)

            return result

        except Exception as e:
            print(f"检测过程中出错: {e}")
            return 0

    def _cleanup_temp_files(self, temp_dir: str):
        """清理临时文件"""
        try:
            import shutil
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
        except:
            pass


# 使用示例
if __name__ == "__main__":
    # 创建检测器实例
    detector = VideoStutterDetector()

    # 检测视频
    video_path = "../test.mp4"  # 替换为您的视频路径
    result = detector.detect_video_stutter(video_path)

    # 输出结果
    if result == 0:
        print("\n✅ 视频无卡顿现象")
    else:
        print("\n⚠️ 视频存在卡顿现象")
