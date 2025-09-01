"""
OpenCV视频卡顿检测器
只依赖OpenCV，避免版本兼容性问题
适用场景：播放卡顿、画面停滞、重复帧
"""

import sys

import cv2


class SimpleStutterDetector:
    def __init__(self):
        self.similarity_threshold = 0.98
        self.min_stutter_duration = 0.5

    def detect_stutters(self, video_path):
        """检测视频卡顿"""
        print(f"正在分析视频: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"错误: 无法打开视频文件 {video_path}")
            return []

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps

        print(f"视频信息:")
        print(f"  总帧数: {frame_count}")
        print(f"  帧率: {fps:.2f} FPS")
        print(f"  时长: {duration:.2f}秒")
        print("-" * 40)

        stutter_segments = []
        prev_frame = None
        frame_idx = 0

        # 卡顿检测状态
        in_stutter = False
        stutter_start_time = 0
        stutter_start_frame = 0

        print("开始逐帧分析...")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            current_time = frame_idx / fps

            if prev_frame is not None:
                # 计算帧相似度
                similarity = self.calculate_similarity(prev_frame, frame)

                if similarity > self.similarity_threshold:
                    # 检测到相似帧（可能卡顿）
                    if not in_stutter:
                        in_stutter = True
                        stutter_start_time = (frame_idx - 1) / fps
                        stutter_start_frame = frame_idx - 1
                else:
                    # 帧变化正常
                    if in_stutter:
                        # 卡顿结束，检查持续时间
                        stutter_duration = current_time - stutter_start_time
                        if stutter_duration >= self.min_stutter_duration:
                            stutter_segments.append({
                                'start_time': stutter_start_time,
                                'end_time': current_time,
                                'duration': stutter_duration,
                                'start_frame': stutter_start_frame,
                                'end_frame': frame_idx
                            })
                        in_stutter = False

            prev_frame = frame.copy()
            frame_idx += 1

            # 显示进度
            if frame_idx % 300 == 0:  # 每300帧显示一次进度
                progress = (frame_idx / frame_count) * 100
                print(f"分析进度: {progress:.1f}% ({frame_idx}/{frame_count})")

        # 处理视频结束时仍在卡顿的情况
        if in_stutter:
            stutter_duration = (frame_count - stutter_start_frame) / fps
            if stutter_duration >= self.min_stutter_duration:
                stutter_segments.append({
                    'start_time': stutter_start_time,
                    'end_time': frame_count / fps,
                    'duration': stutter_duration,
                    'start_frame': stutter_start_frame,
                    'end_frame': frame_count
                })

        cap.release()
        return stutter_segments

    def calculate_similarity(self, frame1, frame2):
        """计算两帧的相似度"""
        # 转换为灰度图
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # 计算平均绝对差值
        diff = cv2.absdiff(gray1, gray2)
        mean_diff = diff.mean()

        # 转换为相似度 (0-1)
        similarity = 1.0 - (mean_diff / 255.0)
        return similarity

    def format_time(self, seconds):
        """格式化时间为 时:分:秒.毫秒"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"

    def print_results(self, stutter_segments, video_path):
        """打印检测结果"""
        print("\n" + "="*50)
        print("视频卡顿检测结果")
        print("="*50)
        print(f"文件: {video_path}")

        if not stutter_segments:
            print("✅未检测到明显卡顿现象")
            return

        print(f"⚠️检测到 {len(stutter_segments)} 个卡顿片段:")
        print("-" * 50)

        total_stutter_time = 0
        for i, segment in enumerate(stutter_segments, 1):
            start_str = self.format_time(segment['start_time'])
            end_str = self.format_time(segment['end_time'])
            duration = segment['duration']
            total_stutter_time += duration

            print(f"卡顿片段 #{i}:")
            print(f"  ⏰时间: {start_str} → {end_str}")
            print(f"  ⏱️持续: {duration:.3f}秒")
            print(f"  🎞️帧数: {segment['start_frame']} → {segment['end_frame']}")
            print(f"  📍精确时间: {segment['start_time']:.3f}s - {segment['end_time']:.3f}s")
            print()

        print(f"📊总结:")
        print(f"  总卡顿时间: {total_stutter_time:.3f}秒")
        print(f"  卡顿片段数: {len(stutter_segments)}个")

        # 保存结果到文件
        self.save_to_file(stutter_segments, video_path, total_stutter_time)

    def save_to_file(self, stutter_segments, video_path, total_time):
        """保存结果到文件"""
        import os
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        output_file = f"{base_name}_卡顿检测报告.txt"

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("视频卡顿检测报告\n")
            f.write("=" * 30 + "\n")
            f.write(f"视频文件: {video_path}\n")
            f.write(f"检测时间: {self.get_current_time()}\n\n")

            if not stutter_segments:
                f.write("检测结果: 未发现明显卡顿现象\n")
            else:
                f.write(f"检测结果: 发现 {len(stutter_segments)} 个卡顿片段\n")
                f.write(f"总卡顿时间: {total_time:.3f}秒\n\n")
                f.write("详细信息:\n")
                f.write("-" * 30 + "\n")

                for i, segment in enumerate(stutter_segments, 1):
                    f.write(f"卡顿片段 #{i}:\n")
                    f.write(f"  开始时间: {self.format_time(segment['start_time'])}\n")
                    f.write(f"  结束时间: {self.format_time(segment['end_time'])}\n")
                    f.write(f"  持续时长: {segment['duration']:.3f}秒\n")
                    f.write(f"  精确时间: {segment['start_time']:.3f}s - {segment['end_time']:.3f}s\n")
                    f.write("\n")

        print(f"📁检测报告已保存到: {output_file}")

    def get_current_time(self):
        """获取当前时间字符串"""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def main():
    if len(sys.argv) != 2:
        print("使用方法:")
        print(f"  python {sys.argv[0]} <视频文件路径>")
        print("\n示例:")
        print(f"  python {sys.argv[0]} test.mp4")
        sys.exit(1)

    video_path = sys.argv[1]

    # 检查文件是否存在
    import os
    if not os.path.exists(video_path):
        print(f"错误: 文件不存在 - {video_path}")
        sys.exit(1)

    # 创建检测器并开始检测
    detector = SimpleStutterDetector()
    stutter_segments = detector.detect_stutters(video_path)
    detector.print_results(stutter_segments, video_path)

if __name__ == "__main__":
    main()