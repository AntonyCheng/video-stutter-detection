import cv2
import numpy as np
import argparse
from typing import Tuple, List


def calculate_frame_diff(
        frame1: np.ndarray,
        frame2: np.ndarray,
        gray: bool = True
) -> float:
    """
    计算两帧图像的平均像素差异（差异越小，帧内容越相似）

    Args:
        frame1: 前一帧图像（BGR格式，cv2默认读取格式）
        frame2: 后一帧图像（BGR格式）
        gray: 是否转为灰度图计算（减少计算量，提升效率）

    Returns:
        两帧的平均像素差异值（0~255，值越小越相似）
    """
    # 统一两帧尺寸（避免视频编码异常导致的帧尺寸不一致）
    if frame1.shape != frame2.shape:
        frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))

    # 转为灰度图（可选，降低维度减少计算）
    if gray:
        frame1_gray = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        frame2_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    else:
        frame1_gray = frame1
        frame2_gray = frame2

    # 计算两帧的绝对差异
    frame_diff = cv2.absdiff(frame1_gray, frame2_gray)
    # 返回平均差异值（全局像素差异的平均值）
    return np.mean(frame_diff)


def detect_video_freezing(
        video_path: str,
        diff_threshold: float = 5.0,
        freeze_frame_count: int = 5,
        show_process: bool = False
) -> List[Tuple[float, float, int]]:
    """
    检测视频中的卡顿片段

    Args:
        video_path: 视频文件路径（支持本地文件、RTSP流等cv2支持的格式）
        diff_threshold: 帧差异阈值（低于此值判定为"相似帧"，需根据视频类型调整）
        freeze_frame_count: 卡顿判定帧数（连续N帧相似则判定为卡顿）
        show_process: 是否实时显示视频播放和检测结果

    Returns:
        卡顿片段列表，每个元素格式为：(卡顿开始时间(s), 卡顿结束时间(s), 卡顿持续帧数)
    """
    # 初始化视频读取器
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件：{video_path}")

    # 获取视频基础信息
    fps = cap.get(cv2.CAP_PROP_FPS)  # 视频帧率（每秒帧数）
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 总帧数
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"视频信息：FPS={fps:.1f}, 总帧数={total_frames}, 分辨率={frame_width}x{frame_height}")
    print(f"检测参数：差异阈值={diff_threshold}, 连续相似帧判定数={freeze_frame_count}")

    # 初始化变量
    ret, prev_frame = cap.read()  # 读取第一帧作为初始帧
    if not ret:
        raise RuntimeError("视频第一帧读取失败")

    freeze_records = []  # 存储卡顿记录
    current_freeze_frames = 0  # 当前连续相似帧数
    freeze_start_frame = 0  # 卡顿开始的帧号
    frame_idx = 1  # 当前帧号（从1开始，因为prev_frame是第0帧）

    # 逐帧处理视频
    while cap.isOpened():
        ret, curr_frame = cap.read()
        if not ret:
            break  # 视频读取完毕

        # 1. 计算当前帧与前一帧的差异
        frame_diff = calculate_frame_diff(prev_frame, curr_frame, gray=True)

        # 2. 判断是否为相似帧，更新连续相似帧计数
        if frame_diff < diff_threshold:
            # 连续相似帧计数+1
            current_freeze_frames += 1
            # 记录卡顿开始帧号（首次满足相似帧时）
            if current_freeze_frames == 1:
                freeze_start_frame = frame_idx - 1  # 卡顿从"前一帧"开始
        else:
            # 连续相似帧中断，判断是否达到卡顿判定条件
            if current_freeze_frames >= freeze_frame_count:
                # 计算卡顿时间（秒）
                freeze_start_time = freeze_start_frame / fps
                freeze_end_time = (frame_idx - 1) / fps
                freeze_duration_frames = current_freeze_frames
                # 记录卡顿信息
                freeze_records.append((freeze_start_time, freeze_end_time, freeze_duration_frames))
                print(f"检测到卡顿：{freeze_start_time:.2f}s ~ {freeze_end_time:.2f}s（持续{freeze_duration_frames}帧）")
            # 重置连续相似帧计数
            current_freeze_frames = 0

        # 3. 实时显示处理结果（可选）
        if show_process:
            # 在帧上绘制差异值和卡顿状态
            display_frame = curr_frame.copy()
            # 绘制差异值（绿色：正常，红色：相似帧）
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
            # 绘制当前帧号和卡顿计数
            cv2.putText(
                display_frame,
                f"Frame: {frame_idx}/{total_frames} | Freeze Frames: {current_freeze_frames}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2
            )
            # 显示窗口
            cv2.imshow("Freeze Detection", display_frame)
            # 按ESC键退出实时显示
            if cv2.waitKey(1) & 0xFF == 27:
                break

        # 4. 更新前一帧和帧号
        prev_frame = curr_frame
        frame_idx += 1

    # 处理视频结束时仍处于卡顿的情况
    if current_freeze_frames >= freeze_frame_count:
        freeze_start_time = freeze_start_frame / fps
        freeze_end_time = (frame_idx - 1) / fps
        freeze_duration_frames = current_freeze_frames
        freeze_records.append((freeze_start_time, freeze_end_time, freeze_duration_frames))
        print(f"检测到卡顿：{freeze_start_time:.2f}s ~ {freeze_end_time:.2f}s（持续{freeze_duration_frames}帧）")

    # 释放资源
    cap.release()
    if show_process:
        cv2.destroyAllWindows()

    # 输出最终统计结果
    print(f"\n检测完成！共发现{len(freeze_records)}处卡顿")
    for i, (start, end, duration) in enumerate(freeze_records, 1):
        print(f"  卡顿{i}：{start:.2f}s - {end:.2f}s（持续{duration}帧/{duration / fps:.2f}s）")

    return freeze_records


if __name__ == "__main__":
    # 解析命令行参数（支持终端传入视频路径等参数）
    parser = argparse.ArgumentParser(description="基于帧差异的视频卡顿检测工具")
    parser.add_argument(
        "--video",
        required=True,
        help="视频文件路径（如：./test_video.mp4）"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=5.0,
        help="帧差异阈值（默认5.0，值越小越灵敏）"
    )
    parser.add_argument(
        "--freeze-frames",
        type=int,
        default=5,
        help="连续相似帧判定数（默认5，即连续5帧相似判定为卡顿）"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="是否实时显示检测过程（默认不显示）"
    )

    args = parser.parse_args()

    # 执行卡顿检测
    try:
        detect_video_freezing(
            video_path=args.video,
            diff_threshold=args.threshold,
            freeze_frame_count=args.freeze_frames,
            show_process=args.show
        )
    except Exception as e:
        print(f"检测过程出错：{str(e)}")