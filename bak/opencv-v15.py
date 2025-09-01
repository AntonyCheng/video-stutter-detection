import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
import csv
from tqdm import tqdm

def resize_frame(frame, width=320):
    h, w = frame.shape[:2]
    new_h = int(h * (width / w))
    return cv2.resize(frame, (width, new_h))

def is_similar(frame1, frame2, threshold=0.98):
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    score, _ = ssim(gray1, gray2, full=True)
    return score >= threshold

def detect_freeze_exact_optimized(video_path, min_freeze_duration=0.5,
                                  similarity_threshold=0.98, skip_frames=2,
                                  resize_width=320,
                                  csv_output="freeze_segments_optimized.csv"):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    min_frames = int(min_freeze_duration * fps)

    ret, first_frame = cap.read()
    if not ret:
        print("无法读取视频")
        return []

    reference_frame = resize_frame(first_frame, resize_width)
    freeze_segments = []
    frame_index = 1
    freeze_start_index = None
    consecutive_similar = 0

    print(f"开始检测视频卡顿（优化精确版），共 {frame_count} 帧，FPS={fps:.2f}")

    for _ in tqdm(range(1, frame_count)):
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index % skip_frames != 0:
            frame_index += 1
            continue

        frame_small = resize_frame(frame, resize_width)
        if is_similar(reference_frame, frame_small, similarity_threshold):
            if freeze_start_index is None:
                freeze_start_index = frame_index
            consecutive_similar += skip_frames
        else:
            if freeze_start_index is not None and consecutive_similar >= min_frames:
                start_time = freeze_start_index / fps
                end_time = frame_index / fps
                freeze_segments.append((start_time, end_time))
            freeze_start_index = None
            consecutive_similar = 0
            reference_frame = frame_small.copy()  # 更新参考帧

        frame_index += 1

    # 视频结束时检查最后一段
    if freeze_start_index is not None and consecutive_similar >= min_frames:
        start_time = freeze_start_index / fps
        end_time = frame_index / fps
        freeze_segments.append((start_time, end_time))

    cap.release()

    # 导出 CSV
    if freeze_segments:
        with open(csv_output, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["start_time_s", "end_time_s"])
            for start, end in freeze_segments:
                writer.writerow([f"{start:.2f}", f"{end:.2f}"])
        print(f"检测完成（优化精确版），结果已导出到 {csv_output}")
    else:
        print("未检测到卡顿片段")

    return freeze_segments

if __name__ == "__main__":
    video_file = "../test.mp4"  # 替换为你的视频路径
    detect_freeze_exact_optimized(video_file)
