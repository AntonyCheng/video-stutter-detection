import cv2
import csv
from tqdm import tqdm
from PIL import Image
import imagehash
import numpy as np

def frame_to_phash(frame, resize_width=256):
    """将 OpenCV BGR 帧转换为 PIL Image 并生成感知哈希"""
    h, w = frame.shape[:2]
    new_h = int(h * (resize_width / w))
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (resize_width, new_h))
    pil_img = Image.fromarray(img)
    return imagehash.phash(pil_img)

def hamming_distance(hash1, hash2):
    return (hash1 - hash2)

def detect_freeze_phash(video_path, min_freeze_duration=0.5, hash_threshold=5, csv_output="freeze_segments_phash.csv"):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    min_frames = int(min_freeze_duration * fps)

    ret, prev_frame = cap.read()
    if not ret:
        print("无法读取视频")
        return []

    prev_hash = frame_to_phash(prev_frame)
    freeze_start = None
    freeze_segments = []
    consecutive_similar = 0
    frame_index = 1

    print(f"开始检测视频卡顿（pHash版），共 {frame_count} 帧，FPS={fps:.2f}")

    for _ in tqdm(range(1, frame_count)):
        ret, frame = cap.read()
        if not ret:
            break

        curr_hash = frame_to_phash(frame)
        dist = hamming_distance(prev_hash, curr_hash)

        if dist <= hash_threshold:
            consecutive_similar += 1
            if freeze_start is None:
                freeze_start = frame_index / fps
        else:
            if consecutive_similar >= min_frames:
                freeze_segments.append((freeze_start, frame_index / fps))
            freeze_start = None
            consecutive_similar = 0

        prev_hash = curr_hash
        frame_index += 1

    # 视频结束时检查最后一段
    if freeze_start is not None and consecutive_similar >= min_frames:
        freeze_segments.append((freeze_start, frame_index / fps))

    cap.release()

    # 导出 CSV
    if freeze_segments:
        with open(csv_output, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["start_time_s", "end_time_s"])
            for start, end in freeze_segments:
                writer.writerow([f"{start:.2f}", f"{end:.2f}"])
        print(f"检测完成（pHash版），结果已导出到 {csv_output}")
    else:
        print("未检测到卡顿片段")

    return freeze_segments

if __name__ == "__main__":
    video_file = "../test.mp4"  # 替换为你的视频路径
    detect_freeze_phash(video_file)
