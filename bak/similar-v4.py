import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import imagehash
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm   # ✅ 新增进度条


# 单帧相似度计算（pHash + SSIM）
def compare_frames(frame1, frame2):
    img1_pil = Image.fromarray(cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB))
    img2_pil = Image.fromarray(cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB))

    hash1 = imagehash.phash(img1_pil)
    hash2 = imagehash.phash(img2_pil)
    phash_similarity = 1 - (hash1 - hash2) / len(hash1.hash)**2

    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    ssim_similarity, _ = ssim(gray1, gray2, full=True)

    return (phash_similarity + ssim_similarity) / 2


# 视频冻结检测 + 进度条
def video_similarity_analysis(video_path, max_frames=None, show_plot=True, save_plot=None,
                              freeze_threshold=0.001, freeze_sim_threshold=0.99, min_freeze_len=10):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError("无法打开视频: " + video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total_frames = min(total_frames, max_frames)

    similarities = []

    ret, prev_frame = cap.read()
    if not ret:
        raise IOError("无法读取视频首帧")

    frame_count = 1

    # ✅ 加入 tqdm 进度条
    with tqdm(total=total_frames, desc="分析视频进度", unit="帧") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            sim = compare_frames(prev_frame, frame)
            similarities.append(sim)

            prev_frame = frame
            frame_count += 1
            pbar.update(1)

            if max_frames and frame_count > max_frames:
                break

    cap.release()

    if len(similarities) < 2:
        return {"variance": 0.0, "similarities": similarities, "frozen": True, "freeze_intervals": []}

    variance = np.var(similarities)
    frozen = variance < freeze_threshold

    # ---------- 冻结区间检测 ----------
    freeze_intervals = []
    start = None
    for i, sim in enumerate(similarities):
        if sim > freeze_sim_threshold:
            if start is None:
                start = i
        else:
            if start is not None and (i - start) >= min_freeze_len:
                freeze_intervals.append((start / fps, i / fps))
            start = None
    if start is not None and (len(similarities) - start) >= min_freeze_len:
        freeze_intervals.append((start / fps, len(similarities) / fps))

    # ---------- 绘制相似度曲线 ----------
    if show_plot or save_plot:
        plt.figure(figsize=(10, 5))
        plt.plot(similarities, marker='o', markersize=2, linewidth=1, label="Similarity")
        plt.axhline(y=freeze_sim_threshold, color='r', linestyle='--', label="Freeze Threshold")

        for (s, e) in freeze_intervals:
            plt.axvspan(s * fps, e * fps, color='yellow', alpha=0.3, label="Freeze Interval")

        plt.title(f"Frame-to-Frame Similarity (Var={variance:.6f}, Frozen={frozen})")
        plt.xlabel("Frame Index")
        plt.ylabel("Similarity (0-1)")
        plt.ylim([0, 1])
        plt.grid(alpha=0.3)
        plt.legend()

        if save_plot:
            plt.savefig(save_plot, dpi=150)
        if show_plot:
            plt.show()
        plt.close()

    return {
        "variance": variance,
        "similarities": similarities,
        "frozen": frozen,
        "freeze_intervals": freeze_intervals
    }


# 示例使用
if __name__ == "__main__":
    video_path = "../test.mp4"
    result = video_similarity_analysis(
        video_path,
        max_frames=500,
        show_plot=True,
        save_plot="similarity_curve.png",
        freeze_threshold=0.001,
        freeze_sim_threshold=0.99,
        min_freeze_len=10
    )

    print("相似度变化方差:", result["variance"])
    print("是否整体冻结:", result["frozen"])
    print("冻结区间（秒）:", result["freeze_intervals"])
