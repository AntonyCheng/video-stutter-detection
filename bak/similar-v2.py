import cv2
import numpy as np
from PIL import Image
import imagehash
from skimage.metrics import structural_similarity as ssim

# 单帧相似度计算（pHash + SSIM）
def compare_frames(frame1, frame2):
    # 转成 PIL 格式用于 pHash
    img1_pil = Image.fromarray(cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB))
    img2_pil = Image.fromarray(cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB))

    hash1 = imagehash.phash(img1_pil)
    hash2 = imagehash.phash(img2_pil)
    phash_similarity = 1 - (hash1 - hash2) / len(hash1.hash)**2

    # 转灰度用于 SSIM
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    ssim_similarity, _ = ssim(gray1, gray2, full=True)

    # 综合相似度
    return (phash_similarity + ssim_similarity) / 2


# 视频相似度变化方差计算
def video_similarity_variance(video_path, max_frames=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError("无法打开视频: " + video_path)

    similarities = []
    ret, prev_frame = cap.read()
    if not ret:
        raise IOError("无法读取视频首帧")

    frame_count = 1
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        sim = compare_frames(prev_frame, frame)
        similarities.append(sim)

        prev_frame = frame
        frame_count += 1
        if max_frames and frame_count > max_frames:
            break

    cap.release()

    if len(similarities) < 2:
        return 0.0, similarities

    variance = np.var(similarities)
    return variance, similarities


# 示例使用
if __name__ == "__main__":
    video_path = "test_video.mp4"
    variance, sims = video_similarity_variance(video_path, max_frames=200)

    print("帧间相似度序列:", sims[:20], "...")
    print("相似度变化方差:", variance)
