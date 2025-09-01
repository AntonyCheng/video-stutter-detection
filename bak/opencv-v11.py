import cv2
import numpy as np
import csv
from tqdm import tqdm

def detect_freeze_optical_flow(video_path, min_freeze_duration=0.5, flow_threshold=1.0, csv_output="freeze_segments_optical_flow.csv"):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    min_frames = int(min_freeze_duration * fps)

    ret, prev_frame = cap.read()
    if not ret:
        print("无法读取视频")
        return []

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    freeze_start = None
    freeze_segments = []
    consecutive_low_flow = 0
    frame_index = 1

    print(f"开始检测视频卡顿（光流法），共 {frame_count} 帧，FPS={fps:.2f}")

    for _ in tqdm(range(1, frame_count)):
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray,
                                            None,
                                            0.5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
        mean_mag = np.mean(mag)

        if mean_mag < flow_threshold:
            consecutive_low_flow += 1
            if freeze_start is None:
                freeze_start = frame_index / fps
        else:
            if consecutive_low_flow >= min_frames:
                freeze_segments.append((freeze_start, frame_index / fps))
            freeze_start = None
            consecutive_low_flow = 0

        prev_gray = gray
        frame_index += 1

    # 视频结束时处理
    if freeze_start is not None and consecutive_low_flow >= min_frames:
        freeze_segments.append((freeze_start, frame_index / fps))

    cap.release()

    # 导出 CSV
    if freeze_segments:
        with open(csv_output, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["start_time_s", "end_time_s"])
            for start, end in freeze_segments:
                writer.writerow([f"{start:.2f}", f"{end:.2f}"])
        print(f"检测完成（光流法），结果已导出到 {csv_output}")
    else:
        print("未检测到卡顿片段")

    return freeze_segments

if __name__ == "__main__":
    video_file = "../test.mp4"  # 替换为你的视频路径
    detect_freeze_optical_flow(video_file)
