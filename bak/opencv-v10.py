import csv

import cv2
from tqdm import tqdm


def resize_frame(frame, width=320):
    """等比例缩放帧"""
    h, w = frame.shape[:2]
    new_h = int(h * (width / w))
    return cv2.resize(frame, (width, new_h))


def is_similar(frame1, frame2, threshold=30):
    """
    判断两帧是否相似，使用缩放+灰度+均值绝对差
    threshold 越小越严格
    """
    gray1 = cv2.cvtColor(resize_frame(frame1), cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(resize_frame(frame2), cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray1, gray2)
    mean_diff = diff.mean()
    return mean_diff < threshold


def detect_freeze_fast(video_path, min_freeze_duration=0.5, similarity_threshold=12, skip_frames=1,
                             csv_output="freeze_segments_fast_fixed.csv"):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    min_frames = int(min_freeze_duration * fps)

    ret, prev_frame = cap.read()
    if not ret:
        print("无法读取视频")
        return []

    freeze_start = None
    freeze_segments = []

    frame_index = 1
    consecutive_similar = 0

    print(f"开始检测视频卡顿（快速版修正版），共 {frame_count} 帧，FPS={fps:.2f}")

    for _ in tqdm(range(1, frame_count)):
        ret, frame = cap.read()
        if not ret:
            break

        # 跳帧处理
        if frame_index % skip_frames != 0:
            prev_frame = frame
            frame_index += 1
            continue

        if is_similar(prev_frame, frame, similarity_threshold):
            consecutive_similar += skip_frames  # 修正连续帧计数
            if freeze_start is None:
                freeze_start = frame_index / fps
        else:
            if consecutive_similar >= min_frames:
                freeze_segments.append((freeze_start, frame_index / fps))
            freeze_start = None
            consecutive_similar = 0

        prev_frame = frame
        frame_index += 1

    if freeze_start is not None and consecutive_similar >= min_frames:
        freeze_segments.append((freeze_start, frame_index / fps))

    cap.release()

    # 导出CSV
    if freeze_segments:
        with open(csv_output, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["start_time_s", "end_time_s"])
            for start, end in freeze_segments:
                writer.writerow([f"{start:.2f}", f"{end:.2f}"])
        print(f"检测完成（快速版修正版），结果已导出到 {csv_output}")
    else:
        print("未检测到卡顿片段")

    return freeze_segments


if __name__ == "__main__":
    video_file = "../test.mp4"  # 替换为你的视频路径
    detect_freeze_fast(video_file)
