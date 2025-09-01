import cv2
import numpy as np
import argparse
import json
from typing import List, Dict


def detect_video_freeze(video_path: str,
                        freeze_duration: float = 1.0,
                        similarity_threshold: float = 0.98) -> List[Dict]:
    """
    检测视频冻结的简化版本
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    freeze_frame_threshold = int(freeze_duration * fps)

    print(f"视频FPS: {fps}, 总帧数: {total_frames}")
    print(f"冻结阈值: {freeze_duration}秒 = {freeze_frame_threshold}帧")

    freeze_segments = []
    ret, prev_frame = cap.read()
    if not ret:
        return freeze_segments

    # 缩小图像加速处理
    prev_frame = cv2.resize(prev_frame, (320, 240))
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    freeze_start = None
    freeze_count = 0
    frame_idx = 1

    while True:
        ret, curr_frame = cap.read()
        if not ret:
            # 处理最后的冻结片段
            if freeze_start is not None and freeze_count >= freeze_frame_threshold:
                freeze_segments.append({
                    'start_time': round(freeze_start / fps, 3),
                    'end_time': round((frame_idx - 1) / fps, 3),
                    'start_frame': freeze_start,
                    'end_frame': frame_idx - 1
                })
            break

        # 缩小并转灰度
        curr_frame = cv2.resize(curr_frame, (320, 240))
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        # 计算差异
        diff = cv2.absdiff(prev_gray, curr_gray)
        mean_diff = np.mean(diff) / 255.0
        similarity = 1.0 - mean_diff

        # 判断冻结
        if similarity >= similarity_threshold:
            if freeze_start is None:
                freeze_start = frame_idx
            freeze_count += 1
        else:
            if freeze_start is not None and freeze_count >= freeze_frame_threshold:
                freeze_segments.append({
                    'start_time': round(freeze_start / fps, 3),
                    'end_time': round(frame_idx / fps, 3),
                    'start_frame': freeze_start,
                    'end_frame': frame_idx
                })
                print(f"发现冻结: {freeze_start / fps:.2f}s - {frame_idx / fps:.2f}s")

            freeze_start = None
            freeze_count = 0

        # 显示进度
        # if frame_idx % 100 == 0:
        #     print(f"进度: {frame_idx}/{total_frames} ({frame_idx / total_frames * 100:.1f}%)")

        prev_gray = curr_gray
        frame_idx += 1

    cap.release()
    return freeze_segments


def format_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = seconds % 60
    if minutes > 0:
        return f"{minutes}分{secs:.3f}秒"
    else:
        return f"{secs:.3f}秒"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('video', help='视频文件路径')
    parser.add_argument('-d', '--duration', type=float, default=1.0,
                        help='冻结持续时间阈值（秒）')
    parser.add_argument('-t', '--threshold', type=float, default=0.98,
                        help='相似度阈值')

    args = parser.parse_args()

    results = detect_video_freeze(args.video, args.duration, args.threshold)

    print(f"\n找到 {len(results)} 个冻结片段:")
    for i, seg in enumerate(results, 1):
        duration = seg['end_time'] - seg['start_time']
        print(f"{i}. {format_time(seg['start_time'])} - {format_time(seg['end_time'])} "
              f"(持续{format_time(duration)})")

    # 保存结果
    output_file = args.video.rsplit('.', 1)[0] + '_freezes.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n结果已保存到: {output_file}")
