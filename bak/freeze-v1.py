import cv2
import numpy as np

def mse(imageA, imageB):
    # 计算均方误差
    err = np.sum((imageA.astype("float") - imageB.astype("float")) ** 2)
    err /= float(imageA.shape[0] * imageA.shape[1])
    return err

def detect_freeze(video_path, freeze_threshold=1.0, freeze_time=2.0):
    """
    video_path: 视频路径
    freeze_threshold: 冻结判定的像素均方误差阈值，越小越严格
    freeze_time: 判定冻结的时间(秒)
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    freeze_frame_count_threshold = int(freeze_time * fps)

    prev_frame_gray = None
    freeze_start_frame = None
    frame_index = 0
    results = []

    while True:
        ret, frame = cap.read()
        if not ret:
            # 处理结束条件
            if freeze_start_frame is not None:
                duration_frames = frame_index - freeze_start_frame
                if duration_frames >= freeze_frame_count_threshold:
                    start_time = freeze_start_frame / fps
                    results.append(start_time)
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_frame_gray is not None:
            diff = mse(gray, prev_frame_gray)
            if diff < freeze_threshold:
                # 图像基本没变化
                if freeze_start_frame is None:
                    freeze_start_frame = frame_index
            else:
                # 如果之前已经在冻结状态，判断冻结时长
                if freeze_start_frame is not None:
                    duration_frames = frame_index - freeze_start_frame
                    if duration_frames >= freeze_frame_count_threshold:
                        start_time = freeze_start_frame / fps
                        results.append(start_time)
                    freeze_start_frame = None
        prev_frame_gray = gray
        frame_index += 1

    cap.release()
    return results

if __name__ == "__main__":
    video_file = "../test.mp4"
    freeze_threshold = 1.0  # 均方误差阈值
    freeze_time = 1.0       # 判定冻结需要的时间(秒)
    freeze_segments = detect_freeze(video_file, freeze_threshold, freeze_time)
    print("冻结段起始时间点(秒):")
    for start in freeze_segments:
        print(start)
