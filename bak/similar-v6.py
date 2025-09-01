import cv2
import numpy as np
import argparse
import subprocess
import tempfile
import os
from typing import Tuple, List, Optional


def calculate_frame_diff(
        frame1: np.ndarray,
        frame2: np.ndarray,
        gray: bool = True
) -> float:
    """计算两帧图像的平均像素差异"""
    if frame1.shape != frame2.shape:
        frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))

    if gray:
        frame1_gray = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        frame2_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    else:
        frame1_gray = frame1
        frame2_gray = frame2

    frame_diff = cv2.absdiff(frame1_gray, frame2_gray)
    return np.mean(frame_diff)


def extract_audio_features(video_path: str, temp_dir: str) -> Tuple[np.ndarray, float]:
    """
    提取视频中的音频特征

    Returns:
        音频能量数组和采样率
    """
    audio_path = os.path.join(temp_dir, "temp_audio.wav")

    # 使用ffmpeg提取音频
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le",
        "-ar", "44100", "-ac", "1",
        audio_path
    ]

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"提取音频失败: {e.stderr.decode()}")

    # 使用ffmpeg获取音频信息
    cmd = ["ffmpeg", "-i", audio_path, "-hide_banner"]
    result = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE)
    output = result.stderr.decode()

    # 解析采样率
    sample_rate = 44100  # 默认值
    for line in output.split('\n'):
        if 'Sample Rate' in line:
            sample_rate = int(line.split(':')[1].strip())
            break

    # 读取音频数据并计算能量
    cmd = ["ffmpeg", "-i", audio_path, "-f", "s16le", "-"]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    audio_data = np.frombuffer(result.stdout, dtype=np.int16)

    # 计算音频能量 (每帧对应音频的能量)
    samples_per_frame = sample_rate / 30  # 假设30FPS视频
    frame_energy = []

    for i in range(0, len(audio_data), int(samples_per_frame)):
        frame_samples = audio_data[i:int(i + samples_per_frame)]
        energy = np.sum(np.square(frame_samples)) / len(frame_samples) if len(frame_samples) > 0 else 0
        frame_energy.append(energy)

    return np.array(frame_energy), sample_rate


def is_audio_silent(energy: float, energy_threshold: float = 1e4) -> bool:
    """判断音频是否为静音"""
    return energy < energy_threshold


def is_audio_repeating(energy_sequence: np.ndarray, window_size: int = 5) -> bool:
    """判断音频是否在重复（简单的相似度检测）"""
    if len(energy_sequence) < 2 * window_size:
        return False

    # 比较前半段和后半段的相似度
    first_half = energy_sequence[:window_size]
    second_half = energy_sequence[window_size:]

    # 归一化能量
    first_norm = first_half / np.max(first_half) if np.max(first_half) > 0 else first_half
    second_norm = second_half / np.max(second_half) if np.max(second_half) > 0 else second_half

    # 计算差异
    diff = np.mean(np.abs(first_norm - second_norm))
    return diff < 0.1  # 差异小于阈值认为是重复


def detect_video_freezing(
        video_path: str,
        diff_threshold: float = 5.0,
        freeze_frame_count: int = 5,
        audio_energy_threshold: float = 1e4,
        show_process: bool = False
) -> List[Tuple[float, float, int, str]]:
    """
    检测视频中的卡顿片段（结合音视频分析）

    Returns:
        卡顿片段列表，每个元素格式为：
        (卡顿开始时间(s), 卡顿结束时间(s), 卡顿持续帧数, 卡顿类型)
    """
    # 创建临时目录存储音频文件
    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            # 提取音频特征
            audio_energy, sample_rate = extract_audio_features(video_path, temp_dir)
        except Exception as e:
            print(f"音频处理警告: {str(e)}, 将仅使用视频检测")
            audio_energy = None

        # 初始化视频读取器
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件：{video_path}")

        # 获取视频基础信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"视频信息：FPS={fps:.1f}, 总帧数={total_frames}, 分辨率={frame_width}x{frame_height}")
        print(f"检测参数：差异阈值={diff_threshold}, 连续相似帧判定数={freeze_frame_count}")

        # 初始化变量
        ret, prev_frame = cap.read()
        if not ret:
            raise RuntimeError("视频第一帧读取失败")

        freeze_records = []
        current_freeze_frames = 0
        freeze_start_frame = 0
        frame_idx = 1

        # 逐帧处理视频
        while cap.isOpened():
            ret, curr_frame = cap.read()
            if not ret:
                break

            # 计算帧差异
            frame_diff = calculate_frame_diff(prev_frame, curr_frame, gray=True)

            # 判断音频状态
            audio_status = "unknown"
            if audio_energy is not None and frame_idx < len(audio_energy):
                energy = audio_energy[frame_idx]
                is_silent = is_audio_silent(energy, audio_energy_threshold)

                # 检查是否有足够的音频帧来检测重复
                if frame_idx > 10:
                    window_start = max(0, frame_idx - 10)
                    is_repeat = is_audio_repeating(audio_energy[window_start:frame_idx])
                    audio_status = "silent" if is_silent else "repeating" if is_repeat else "normal"
                else:
                    audio_status = "silent" if is_silent else "normal"

            # 判断是否为卡顿帧
            is_video_freeze = frame_diff < diff_threshold
            is_audio_abnormal = audio_status in ["silent", "repeating"]

            # 结合音视频判断
            if is_video_freeze and (is_audio_abnormal or audio_energy is None):
                current_freeze_frames += 1
                if current_freeze_frames == 1:
                    freeze_start_frame = frame_idx - 1
            else:
                if current_freeze_frames >= freeze_frame_count:
                    freeze_start_time = freeze_start_frame / fps
                    freeze_end_time = (frame_idx - 1) / fps
                    freeze_duration_frames = current_freeze_frames

                    # 确定卡顿类型
                    freeze_type = "video_only"
                    if audio_energy is not None:
                        start_idx = max(0, int(freeze_start_frame))
                        end_idx = min(len(audio_energy) - 1, int(frame_idx - 1))
                        if np.all(is_audio_silent(audio_energy[start_idx:end_idx + 1])):
                            freeze_type = "video+silent_audio"
                        elif is_audio_repeating(audio_energy[start_idx:end_idx + 1]):
                            freeze_type = "video+repeating_audio"

                    freeze_records.append((
                        freeze_start_time,
                        freeze_end_time,
                        freeze_duration_frames,
                        freeze_type
                    ))
                    print(
                        f"检测到卡顿：{freeze_start_time:.2f}s ~ {freeze_end_time:.2f}s（持续{freeze_duration_frames}帧，类型：{freeze_type}）")

                current_freeze_frames = 0

            # 实时显示
            if show_process:
                display_frame = curr_frame.copy()
                color = (0, 255, 0) if frame_diff >= diff_threshold else (0, 0, 255)

                cv2.putText(
                    display_frame,
                    f"Frame Diff: {frame_diff:.1f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    color,
                    2
                )

                cv2.putText(
                    display_frame,
                    f"Audio: {audio_status}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255) if audio_status == "normal" else (0, 0, 255),
                    2
                )

                cv2.putText(
                    display_frame,
                    f"Frame: {frame_idx}/{total_frames} | Freeze: {current_freeze_frames}",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 0, 0),
                    2
                )

                cv2.imshow("Freeze Detection (with Audio)", display_frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

            prev_frame = curr_frame
            frame_idx += 1

        # 处理视频结束时的卡顿
        if current_freeze_frames >= freeze_frame_count:
            freeze_start_time = freeze_start_frame / fps
            freeze_end_time = (frame_idx - 1) / fps
            freeze_duration_frames = current_freeze_frames
            freeze_records.append((
                freeze_start_time,
                freeze_end_time,
                freeze_duration_frames,
                "video_only" if audio_energy is None else "video+audio"
            ))
            print(f"检测到卡顿：{freeze_start_time:.2f}s ~ {freeze_end_time:.2f}s（持续{freeze_duration_frames}帧）")

        # 释放资源
        cap.release()
        if show_process:
            cv2.destroyAllWindows()

        # 输出结果
        print(f"\n检测完成！共发现{len(freeze_records)}处卡顿")
        for i, (start, end, duration, freeze_type) in enumerate(freeze_records, 1):
            print(f"  卡顿{i}：{start:.2f}s - {end:.2f}s（持续{duration}帧/{duration / fps:.2f}s，类型：{freeze_type}）")

        return freeze_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="结合音视频的卡顿检测工具")
    parser.add_argument(
        "--video",
        required=True,
        help="视频文件路径"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=5.0,
        help="帧差异阈值（默认5.0）"
    )
    parser.add_argument(
        "--freeze-frames",
        type=int,
        default=5,
        help="连续相似帧判定数（默认5）"
    )
    parser.add_argument(
        "--audio-threshold",
        type=float,
        default=1e4,
        help="音频能量阈值（默认1e4）"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="是否实时显示检测过程"
    )

    args = parser.parse_args()

    try:
        detect_video_freezing(
            video_path=args.video,
            diff_threshold=args.threshold,
            freeze_frame_count=args.freeze_frames,
            audio_energy_threshold=args.audio_threshold,
            show_process=args.show
        )
    except Exception as e:
        print(f"检测过程出错：{str(e)}")