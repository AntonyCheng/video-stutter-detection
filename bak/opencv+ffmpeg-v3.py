import subprocess
import json
import cv2
import numpy as np
from collections import Counter
import os
import csv
from tqdm import tqdm


class VideoStallDetector:
    def __init__(self, video_path, fps=None, time_threshold=2.0, freeze_threshold=0.99):
        self.video_path = video_path
        self.fps = fps
        self.time_threshold = time_threshold
        self.freeze_threshold = freeze_threshold

    def get_frame_info(self):
        cmd = [
            "ffprobe", "-select_streams", "v:0", "-show_frames",
            "-print_format", "json", "-v", "quiet", self.video_path
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        frames = json.loads(result.stdout)["frames"]
        return frames

    def detect_time_stalls(self):
        frames = self.get_frame_info()
        if not self.fps:
            for f in frames:
                if "pkt_duration_time" in f:
                    try:
                        self.fps = round(1 / float(f["pkt_duration_time"]))
                        break
                    except:
                        pass
        frame_interval = 1 / self.fps if self.fps else 1 / 25

        stalls = []
        last_pts = None
        print("开始检测时间戳卡顿...")
        for i, frame in enumerate(tqdm(frames, desc="时间戳卡顿进度")):
            if "pkt_pts_time" not in frame:
                continue
            pts = float(frame["pkt_pts_time"])
            if last_pts is not None:
                gap = pts - last_pts
                if gap > frame_interval * self.time_threshold:
                    stalls.append({
                        "frame_index": i,
                        "gap_time": gap,
                        "type": "time_stall",
                        "time_sec": round(pts, 3)
                    })
            last_pts = pts
        return stalls

    def detect_freeze(self):
        cap = cv2.VideoCapture(self.video_path)
        ret, prev = cap.read()
        stalls = []
        i = 0
        frame_time = 0.0
        frame_interval = 1 / (self.fps if self.fps else 25)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print("开始检测画面冻结...")
        pbar = tqdm(total=total_frames, desc="画面冻结进度")

        freeze_start = None
        freeze_frames = 0

        while ret:
            ret, frame = cap.read()
            if not ret:
                break
            similarity = np.mean(prev == frame)
            if similarity > self.freeze_threshold:
                if freeze_start is None:
                    freeze_start = frame_time
                    freeze_start_frame = i
                freeze_frames += 1
            else:
                if freeze_start is not None:
                    freeze_duration = freeze_frames * frame_interval
                    if freeze_duration > 0.5:
                        stalls.append({
                            "start_time_sec": round(freeze_start, 3),
                            "end_time_sec": round(frame_time - frame_interval, 3),
                            "start_frame": freeze_start_frame,
                            "end_frame": i - 1,
                            "gap_time": round(freeze_duration, 3),
                            "type": "freeze"
                        })
                    freeze_start = None
                    freeze_frames = 0
            prev = frame
            i += 1
            frame_time += frame_interval
            pbar.update(1)

        # 处理视频结尾冻结
        if freeze_start is not None:
            freeze_duration = freeze_frames * frame_interval
            if freeze_duration > 0.5:
                stalls.append({
                    "start_time_sec": round(freeze_start, 3),
                    "end_time_sec": round(frame_time - frame_interval, 3),
                    "start_frame": freeze_start_frame,
                    "end_frame": i - 1,
                    "gap_time": round(freeze_duration, 3),
                    "type": "freeze"
                })
        pbar.close()
        cap.release()
        return stalls

    def detect_all(self):
        return self.detect_time_stalls(), self.detect_freeze()

    def summarize_text(self, time_stalls, freezes):
        total_stall_count = len(time_stalls) + len(freezes)
        max_gap_time_stall = max([r["gap_time"] for r in time_stalls], default=0)
        avg_gap_time_stall = np.mean([r["gap_time"] for r in time_stalls]) if time_stalls else 0
        max_gap_freeze = max([r["gap_time"] for r in freezes], default=0)
        avg_gap_freeze = np.mean([r["gap_time"] for r in freezes]) if freezes else 0

        max_gap = max(max_gap_time_stall, max_gap_freeze)
        avg_gap = np.mean([r["gap_time"] for r in time_stalls + freezes]) if total_stall_count > 0 else 0

        # 严重程度
        if total_stall_count <= 2 and max_gap <= 0.2:
            severity = "轻微"
        elif total_stall_count <= 5 and max_gap <= 0.5:
            severity = "中等"
        else:
            severity = "严重"

        report = []
        report.append("视频卡顿检测报告")
        report.append("=" * 50)
        report.append(f"检测视频：{os.path.basename(self.video_path)}")
        report.append(f"- 总卡顿次数: {total_stall_count} 次（时间卡顿 {len(time_stalls)} 次，严重冻结 {len(freezes)} 次）")
        report.append(f"- 平均卡顿时长: {avg_gap:.3f} 秒，最大卡顿时长: {max_gap:.3f} 秒")
        report.append(f"- 综合评估：卡顿严重程度为【{severity}】")

        if time_stalls:
            report.append("\n【严重时间卡顿详情】")
            for r in time_stalls:
                if r["gap_time"] > 0.5:
                    report.append(f"- 时间 {r['time_sec']}s（帧 {r['frame_index']}）卡顿 {r['gap_time']:.3f} 秒")

        if freezes:
            report.append("\n【严重冻结详情】")
            for r in freezes:
                report.append(f"- 起始时间 {r['start_time_sec']}s, 结束时间 {r['end_time_sec']}s, "
                              f"帧号 {r['start_frame']}-{r['end_frame']}, 冻结时长 {r['gap_time']:.3f} 秒")

        report.append("=" * 50)
        return "\n".join(report)

    def save_report(self, summary):
        path = os.path.splitext(self.video_path)[0] + "_检测报告.txt"
        with open(path, "w", encoding="utf-8") as f:
            f.write(summary)
        return path

    def export_time_stalls_csv(self, time_stalls):
        csv_path = os.path.splitext(self.video_path)[0] + "_严重时间卡顿.csv"
        if time_stalls:
            with open(csv_path, "w", newline='', encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["时间(s)", "帧号", "卡顿时长(s)"])
                for r in time_stalls:
                    if r["gap_time"] > 0.5:
                        writer.writerow([r['time_sec'], r['frame_index'], round(r['gap_time'], 3)])
        return csv_path if time_stalls else None

    def export_freezes_csv(self, freezes):
        csv_path = os.path.splitext(self.video_path)[0] + "_严重冻结.csv"
        if freezes:
            with open(csv_path, "w", newline='', encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["起始时间(s)", "结束时间(s)", "起始帧", "结束帧", "冻结时长(s)"])
                for r in freezes:
                    writer.writerow([r['start_time_sec'], r['end_time_sec'],
                                     r['start_frame'], r['end_frame'], r['gap_time']])
        return csv_path if freezes else None


if __name__ == "__main__":
    video = "test.mp4"  # 替换成你的视频路径
    detector = VideoStallDetector(video, fps=None)

    time_stalls, freezes = detector.detect_all()
    summary = detector.summarize_text(time_stalls, freezes)
    print(summary)

    txt_file = detector.save_report(summary)
    print(f"\n报告已保存到：{txt_file}")

    time_csv = detector.export_time_stalls_csv(time_stalls)
    freeze_csv = detector.export_freezes_csv(freezes)

    if time_csv:
        print(f"严重时间卡顿已导出 CSV：{time_csv}")
    else:
        print("未发现严重时间卡顿，无需导出 CSV。")

    if freeze_csv:
        print(f"严重冻结已导出 CSV：{freeze_csv}")
    else:
        print("未发现严重冻结，无需导出 CSV。")
