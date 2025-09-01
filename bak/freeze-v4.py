import time

import cv2
from skimage.metrics import structural_similarity as ssim


class VideoFreezeDetector:
    def __init__(self, similarity_threshold=0.95, min_freeze_duration=1.0):
        """
        视频冻结检测器

        Args:
            similarity_threshold: 相似度阈值，超过此值认为画面相似（默认0.95）
            min_freeze_duration: 最小冻结时长（秒），低于此时长不认为是冻结（默认1.0秒）
        """
        self.similarity_threshold = similarity_threshold
        self.min_freeze_duration = min_freeze_duration
        self.freeze_segments = []

    def calculate_frame_similarity(self, frame1, frame2):
        """
        计算两帧之间的相似度
        """
        # 转换为灰度图
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY) if len(frame1.shape) == 3 else frame1
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY) if len(frame2.shape) == 3 else frame2

        # 调整尺寸以提高计算速度（可选）
        height, width = gray1.shape
        if height > 480:  # 如果分辨率太高，缩小以提高速度
            scale = 480 / height
            new_width = int(width * scale)
            gray1 = cv2.resize(gray1, (new_width, 480))
            gray2 = cv2.resize(gray2, (new_width, 480))

        # 使用SSIM计算相似度
        similarity, _ = ssim(gray1, gray2, full=True)
        return similarity

    def detect_freeze(self, video_path, output_file=None):
        """
        检测视频中的冻结片段

        Args:
            video_path: 视频文件路径
            output_file: 输出结果文件路径（可选）

        Returns:
            freeze_segments: 冻结片段列表，每个元素包含 (start_time, end_time, duration)
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")

        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps

        print(f"视频信息: {total_frames} 帧, {fps:.2f} FPS, 时长 {duration:.2f} 秒")
        print(f"相似度阈值: {self.similarity_threshold}")
        print(f"最小冻结时长: {self.min_freeze_duration} 秒")
        print("开始检测...")

        # 读取第一帧
        ret, prev_frame = cap.read()
        if not ret:
            raise ValueError("无法读取视频帧")

        frame_count = 1
        current_freeze_start = None
        high_similarity_start = None

        while True:
            ret, current_frame = cap.read()
            if not ret:
                break

            # 计算当前帧与前一帧的相似度
            similarity = self.calculate_frame_similarity(prev_frame, current_frame)
            current_time = frame_count / fps

            # 检测冻结开始
            if similarity > self.similarity_threshold:
                if high_similarity_start is None:
                    high_similarity_start = current_time
            else:
                # 相似度降低，检查是否需要记录冻结片段
                if high_similarity_start is not None:
                    freeze_duration = current_time - high_similarity_start
                    if freeze_duration >= self.min_freeze_duration:
                        self.freeze_segments.append({
                            'start_time': high_similarity_start,
                            'end_time': current_time,
                            'duration': freeze_duration
                        })
                        print(
                            f"检测到冻结: {high_similarity_start:.2f}s - {current_time:.2f}s (时长: {freeze_duration:.2f}s)")

                high_similarity_start = None

            # 显示进度
            # if frame_count % 100 == 0:
            #     progress = (frame_count / total_frames) * 100
            #     print(f"处理进度: {progress:.1f}% ({frame_count}/{total_frames})")

            prev_frame = current_frame.copy()
            frame_count += 1

        # 处理视频结束时仍在冻结状态的情况
        if high_similarity_start is not None:
            freeze_duration = duration - high_similarity_start
            if freeze_duration >= self.min_freeze_duration:
                self.freeze_segments.append({
                    'start_time': high_similarity_start,
                    'end_time': duration,
                    'duration': freeze_duration
                })
                print(f"检测到冻结: {high_similarity_start:.2f}s - {duration:.2f}s (时长: {freeze_duration:.2f}s)")

        cap.release()

        # 输出结果
        self.print_results()

        # 保存结果到文件
        if output_file:
            self.save_results(output_file, video_path)

        return self.freeze_segments

    def print_results(self):
        """打印检测结果"""
        print("\n" + "=" * 50)
        print("冻结检测结果:")
        print("=" * 50)

        if not self.freeze_segments:
            print("未检测到画面冻结")
        else:
            print(f"共检测到 {len(self.freeze_segments)} 个冻结片段:")
            total_freeze_time = 0

            for i, segment in enumerate(self.freeze_segments, 1):
                start_min = int(segment['start_time'] // 60)
                start_sec = segment['start_time'] % 60
                end_min = int(segment['end_time'] // 60)
                end_sec = segment['end_time'] % 60

                print(f"{i}. {start_min:02d}:{start_sec:05.2f} - {end_min:02d}:{end_sec:05.2f} "
                      f"(时长: {segment['duration']:.2f}s)")

                total_freeze_time += segment['duration']

            print(f"\n总冻结时长: {total_freeze_time:.2f} 秒")

    def save_results(self, output_file, video_path):
        """保存结果到文件"""
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"视频文件: {video_path}\n")
            f.write(f"检测参数: 相似度阈值={self.similarity_threshold}, 最小冻结时长={self.min_freeze_duration}s\n")
            f.write(f"检测时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            if not self.freeze_segments:
                f.write("未检测到画面冻结\n")
            else:
                f.write(f"共检测到 {len(self.freeze_segments)} 个冻结片段:\n\n")
                total_freeze_time = 0

                for i, segment in enumerate(self.freeze_segments, 1):
                    start_min = int(segment['start_time'] // 60)
                    start_sec = segment['start_time'] % 60
                    end_min = int(segment['end_time'] // 60)
                    end_sec = segment['end_time'] % 60

                    f.write(f"{i}. {start_min:02d}:{start_sec:05.2f} - {end_min:02d}:{end_sec:05.2f} "
                            f"(时长: {segment['duration']:.2f}s)\n")

                    total_freeze_time += segment['duration']

                f.write(f"\n总冻结时长: {total_freeze_time:.2f} 秒\n")


def main():
    """主函数示例"""
    # 配置检测参数
    detector = VideoFreezeDetector(
        similarity_threshold=0.99,  # 相似度阈值，可以调整
        min_freeze_duration=0.5  # 最小冻结时长，可以调整
    )

    # 视频文件路径（请修改为你的视频路径）
    video_path = "2-10.mp4"

    try:
        # 开始检测
        freeze_segments = detector.detect_freeze(
            video_path=video_path,
            output_file="freeze_detection_result.txt"  # 可选：保存结果到文件
        )

        # 可以进一步处理检测结果
        if freeze_segments:
            print(f"\n检测完成！发现 {len(freeze_segments)} 个冻结片段")
        else:
            print("\n检测完成！未发现画面冻结")

    except Exception as e:
        print(f"检测过程中出现错误: {e}")


if __name__ == "__main__":
    main()