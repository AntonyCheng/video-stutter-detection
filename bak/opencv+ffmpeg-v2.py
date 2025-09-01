import subprocess
import json
import cv2
import numpy as np
from collections import Counter
import os
import csv
from tqdm import tqdm  # 进度条显示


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

        while ret:
            ret, frame = cap.read()
            if not ret:
                break
            similarity = np.mean(prev == frame)
            if similarity > self.freeze_threshold:
                stalls.append({
                    "frame_index": i,
                    "similarity": similarity,
                    "type": "freeze",
                    "time_sec": round(frame_time, 3),
                    "gap_time": frame_interval  # 冻结也算作卡顿时长，至少1帧间隔
                })
            prev = frame
            i += 1
            frame_time += frame_interval
            pbar.update(1)
        pbar.close()
        cap.release()
        return stalls

    def detect_all(self):
        return self.detect_time_stalls() + self.detect_freeze()

    def summarize_text(self, results):
        """大白话总结，冻结也计入卡顿"""
        if not results:
            return "检测完成：视频播放流畅，没有明显卡顿或冻结现象。"

        # 总体统计
        counter = Counter([r["type"] for r in results])
        time_stall_count = counter.get("time_stall", 0)
        freeze_count = counter.get("freeze", 0)
        total_stall_count = time_stall_count + freeze_count

        max_gap = max((r.get("gap_time", 0) for r in results), default=0)
        avg_gap = np.mean([r["gap_time"] for r in results]) if results else 0

        # 严重程度
        if total_stall_count <= 2 and max_gap <= 0.2:
            severity = "轻微"
        elif total_stall_count <= 5 and max_gap <= 0.5:
            severity = "中等"
        else:
            severity = "严重"

        report = []
        report.append("视频卡顿检测报告")
        report.append("=" * 40)
        report.append(f"检测视频：{os.path.basename(self.video_path)}")
        report.append(f"- 总卡顿次数（含冻结）: {total_stall_count} 次，其中时间卡顿 {time_stall_count} 次，冻结 {freeze_count} 次")
        report.append(f"- 平均卡顿时长: {avg_gap:.3f} 秒，最大卡顿时长: {max_gap:.3f} 秒")
        report.append(f"- 综合评估：卡顿严重程度为【{severity}】")

        # 严重卡顿 (>0.5s)
        serious_stalls = [r for r in results if r["gap_time"] > 0.5]
        if serious_stalls:
            report.append("\n【严重卡顿详情】")
            for r in serious_stalls:
                typ = "冻结" if r["type"] == "freeze" else "时间卡顿"
                report.append(f"- 时间 {r['time_sec']}s（帧 {r['frame_index']}）类型: {typ}, 卡顿 {r['gap_time']:.3f} 秒")

        report.append("=" * 40)
        return "\n".join(report)

    def save_report(self, summary):
        report_path = os.path.splitext(self.video_path)[0] + "_检测报告.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(summary)
        return report_path

    def export_serious_stalls_csv(self, results):
        csv_path = os.path.splitext(self.video_path)[0] + "_严重卡顿.csv"
        serious_stalls = [r for r in results if r["gap_time"] > 0.5]
        if serious_stalls:
            with open(csv_path, "w", newline='', encoding="utf-8") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(["时间(s)", "帧号", "类型", "卡顿时长(s)"])
                for r in serious_stalls:
                    typ = "冻结" if r["type"] == "freeze" else "时间卡顿"
                    writer.writerow([r['time_sec'], r['frame_index'], typ, round(r['gap_time'], 3)])
        return csv_path if serious_stalls else None


if __name__ == "__main__":
    video = "test.mp4"  # 替换成你的视频路径
    detector = VideoStallDetector(video, fps=None)

    results = detector.detect_all()
    summary = detector.summarize_text(results)

    print(summary)

    # 保存 TXT 报告
    report_file = detector.save_report(summary)
    print(f"\n报告已保存到：{report_file}")

    # 导出 CSV
    csv_file = detector.export_serious_stalls_csv(results)
    if csv_file:
        print(f"严重卡顿已导出到 CSV 文件：{csv_file}")
    else:
        print("未发现严重卡顿，无需导出 CSV 文件。")
