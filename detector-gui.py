"""
视频冻结检测GUI程序
支持文件上传、参数设置和结果输出
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

import cv2
from skimage.metrics import structural_similarity as ssim


class VideoFreezeDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("视频冻结检测工具")
        self.root.geometry("800x700")
        self.root.resizable(True, True)

        # 处理器实例
        self.processor = None
        self.processing = False

        # 创建界面
        self.create_widgets()

    def create_widgets(self):
        """创建GUI组件"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)

        row = 0

        # 标题
        title_label = ttk.Label(main_frame, text="视频冻结检测工具", font=("Arial", 16, "bold"))
        title_label.grid(row=row, column=0, columnspan=3, pady=(0, 20))
        row += 1

        # 文件选择
        ttk.Label(main_frame, text="视频文件:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.video_path_var = tk.StringVar()
        self.video_path_entry = ttk.Entry(main_frame, textvariable=self.video_path_var, width=50)
        self.video_path_entry.grid(row=row, column=1, sticky=(tk.W, tk.E), padx=(10, 5), pady=5)
        ttk.Button(main_frame, text="浏览", command=self.browse_video_file).grid(row=row, column=2, pady=5)
        row += 1

        # 参数设置框架
        params_frame = ttk.LabelFrame(main_frame, text="检测参数", padding="10")
        params_frame.grid(row=row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=10)
        params_frame.columnconfigure(1, weight=1)
        row += 1

        # 目标帧率
        ttk.Label(params_frame, text="目标帧率:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.target_fps_var = tk.StringVar(value="10")
        fps_frame = ttk.Frame(params_frame)
        fps_frame.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(10, 0), pady=5)

        self.fps_10 = ttk.Radiobutton(fps_frame, text="10fps", variable=self.target_fps_var, value="10")
        self.fps_20 = ttk.Radiobutton(fps_frame, text="20fps", variable=self.target_fps_var, value="20")
        self.fps_30 = ttk.Radiobutton(fps_frame, text="30fps", variable=self.target_fps_var, value="30")

        self.fps_10.pack(side=tk.LEFT, padx=(0, 10))
        self.fps_20.pack(side=tk.LEFT, padx=(0, 10))
        self.fps_30.pack(side=tk.LEFT)

        # 相似度阈值
        ttk.Label(params_frame, text="相似度阈值:").grid(row=1, column=0, sticky=tk.W, pady=5)
        threshold_frame = ttk.Frame(params_frame)
        threshold_frame.grid(row=1, column=1, sticky=(tk.W, tk.E), padx=(10, 0), pady=5)

        self.threshold_var = tk.DoubleVar(value=0.98)
        self.threshold_scale = ttk.Scale(threshold_frame, from_=0.8, to=0.999, variable=self.threshold_var,
                                         orient=tk.HORIZONTAL, length=200)
        self.threshold_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.threshold_label = ttk.Label(threshold_frame, text="0.98")
        self.threshold_label.pack(side=tk.LEFT, padx=(10, 0))

        # 绑定阈值变化事件
        self.threshold_var.trace('w', self.update_threshold_label)

        # 最小冻结时长
        ttk.Label(params_frame, text="最小冻结时长(秒):").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.duration_var = tk.DoubleVar(value=1.0)
        duration_spinbox = ttk.Spinbox(params_frame, from_=0.1, to=10.0, increment=0.1,
                                       textvariable=self.duration_var, width=10)
        duration_spinbox.grid(row=2, column=1, sticky=tk.W, padx=(10, 0), pady=5)

        # 输出文件
        ttk.Label(main_frame, text="输出结果文件:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.output_path_var = tk.StringVar()
        self.output_path_entry = ttk.Entry(main_frame, textvariable=self.output_path_var, width=50)
        self.output_path_entry.grid(row=row, column=1, sticky=(tk.W, tk.E), padx=(10, 5), pady=5)
        ttk.Button(main_frame, text="浏览", command=self.browse_output_file).grid(row=row, column=2, pady=5)
        row += 1

        # 控制按钮
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=row, column=0, columnspan=3, pady=20)

        self.start_button = ttk.Button(button_frame, text="开始检测", command=self.start_detection)
        self.start_button.pack(side=tk.LEFT, padx=(0, 10))

        self.stop_button = ttk.Button(button_frame, text="停止检测", command=self.stop_detection, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT)
        row += 1

        # 进度条
        self.progress_var = tk.StringVar(value="准备就绪")
        ttk.Label(main_frame, text="状态:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.status_label = ttk.Label(main_frame, textvariable=self.progress_var)
        self.status_label.grid(row=row, column=1, sticky=tk.W, padx=(10, 0), pady=5)
        row += 1

        self.progress_bar = ttk.Progressbar(main_frame, mode='indeterminate')
        self.progress_bar.grid(row=row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        row += 1

        # 结果显示区域
        result_frame = ttk.LabelFrame(main_frame, text="检测结果", padding="10")
        result_frame.grid(row=row, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(0, weight=1)

        self.result_text = scrolledtext.ScrolledText(result_frame, height=15, width=80)
        self.result_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # 配置主框架的网格权重
        main_frame.rowconfigure(row, weight=1)

    def update_threshold_label(self, *args):
        """更新阈值标签"""
        value = self.threshold_var.get()
        self.threshold_label.config(text=f"{value:.3f}")

    def browse_video_file(self):
        """浏览视频文件"""
        file_path = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[
                ("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv"),
                ("MP4文件", "*.mp4"),
                ("所有文件", "*.*")
            ]
        )
        if file_path:
            self.video_path_var.set(file_path)

    def browse_output_file(self):
        """浏览输出文件"""
        file_path = filedialog.asksaveasfilename(
            title="保存结果文件",
            defaultextension=".txt",
            filetypes=[
                ("文本文件", "*.txt"),
                ("所有文件", "*.*")
            ]
        )
        if file_path:
            self.output_path_var.set(file_path)

    def log_message(self, message):
        """在结果区域添加日志消息"""
        self.result_text.insert(tk.END, message + "\n")
        self.result_text.see(tk.END)
        self.root.update_idletasks()

    def clear_log(self):
        """清空日志"""
        self.result_text.delete(1.0, tk.END)

    def validate_inputs(self):
        """验证输入参数"""
        if not self.video_path_var.get():
            messagebox.showerror("错误", "请选择视频文件")
            return False

        if not os.path.exists(self.video_path_var.get()):
            messagebox.showerror("错误", "视频文件不存在")
            return False

        return True

    def start_detection(self):
        """开始检测"""
        if not self.validate_inputs():
            return

        if self.processing:
            return

        # 启动检测线程
        self.processing = True
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.progress_bar.start()
        self.clear_log()

        # 在新线程中运行检测
        self.detection_thread = threading.Thread(target=self.run_detection)
        self.detection_thread.daemon = True
        self.detection_thread.start()

    def stop_detection(self):
        """停止检测"""
        self.processing = False
        self.progress_var.set("正在停止...")

    def run_detection(self):
        """运行检测（在单独线程中）"""
        try:
            # 获取参数
            video_path = self.video_path_var.get()
            target_fps = int(self.target_fps_var.get())
            threshold = self.threshold_var.get()
            min_duration = self.duration_var.get()
            output_file = self.output_path_var.get() if self.output_path_var.get() else None

            # 创建处理器
            self.processor = IntegratedVideoProcessor(
                similarity_threshold=threshold,
                min_freeze_duration=min_duration,
                target_fps=target_fps
            )

            # 重定向日志输出
            self.processor.log_callback = self.log_message

            self.log_message("=" * 60)
            self.log_message("视频处理开始")
            self.log_message("=" * 60)
            self.log_message(f"视频文件: {video_path}")
            self.log_message(f"目标帧率: {target_fps}fps")
            self.log_message(f"相似度阈值: {threshold}")
            self.log_message(f"最小冻结时长: {min_duration}秒")

            self.progress_var.set("正在处理...")

            # 开始处理
            start_time = time.time()
            freeze_segments = self.processor.process_video(video_path, output_file)
            end_time = time.time()

            # 显示结果
            processing_time = end_time - start_time
            self.log_message("\n" + "=" * 60)
            self.log_message("处理完成摘要:")
            self.log_message("=" * 60)
            self.log_message(f"处理耗时: {processing_time:.2f} 秒")

            if freeze_segments:
                total_freeze_time = sum(segment['duration'] for segment in freeze_segments)
                self.log_message(f"✓ 发现 {len(freeze_segments)} 个冻结片段")
                self.log_message(f"✓ 总冻结时长: {self.processor.format_time(total_freeze_time)}")
                if output_file:
                    self.log_message(f"✓ 结果已保存到: {output_file}")
            else:
                self.log_message("✓ 未发现画面冻结")

            self.progress_var.set("检测完成")
            messagebox.showinfo("完成", "视频冻结检测完成！")

        except Exception as e:
            self.log_message(f"\n错误: {str(e)}")
            self.progress_var.set("检测失败")
            messagebox.showerror("错误", f"检测过程中出现错误:\n{str(e)}")

        finally:
            # 重置界面状态
            self.processing = False
            self.start_button.config(state=tk.NORMAL)
            self.stop_button.config(state=tk.DISABLED)
            self.progress_bar.stop()


class IntegratedVideoProcessor:
    def __init__(self, similarity_threshold=0.98, min_freeze_duration=1.0, target_fps=20):
        """
        整合的视频处理器

        Args:
            similarity_threshold: 相似度阈值，超过此值认为画面相似（默认0.95）
            min_freeze_duration: 最小冻结时长（秒），低于此时长不认为是冻结（默认1.0秒）
            target_fps: 目标帧率，必须是10、20或30之一（默认10）
        """
        self.similarity_threshold = similarity_threshold
        self.min_freeze_duration = min_freeze_duration
        self.target_fps = target_fps
        self.freeze_segments = []
        self.log_callback = None  # 日志回调函数

        # 验证目标帧率
        if target_fps not in [10, 20, 30]:
            raise ValueError("目标帧率必须是10、20或30之一")
        # 获取 ffmpeg 路径
        self.ffmpeg_path = self.get_ffmpeg_path()
        self.ffprobe_path = self.get_ffprobe_path()

    def get_ffmpeg_path(self):
        """获取 ffmpeg 可执行文件路径"""
        if getattr(sys, 'frozen', False):
            # 如果是打包后的程序
            base_path = sys._MEIPASS
        else:
            # 如果是开发环境
            base_path = os.path.dirname(os.path.abspath(__file__))

        # Windows
        if sys.platform == 'win32':
            ffmpeg_name = 'ffmpeg.exe'
        else:
            ffmpeg_name = 'ffmpeg'

        return os.path.join(base_path, ffmpeg_name)

    def get_ffprobe_path(self):
        """获取 ffprobe 可执行文件路径"""
        if getattr(sys, 'frozen', False):
            base_path = sys._MEIPASS
        else:
            base_path = os.path.dirname(os.path.abspath(__file__))

        if sys.platform == 'win32':
            ffprobe_name = 'ffprobe.exe'
        else:
            ffprobe_name = 'ffprobe'

        return os.path.join(base_path, ffprobe_name)

    def log(self, message):
        """输出日志消息"""
        if self.log_callback:
            self.log_callback(message)
        else:
            print(message)

    def check_ffmpeg(self):
        """检查 ffmpeg 是否可用"""
        try:
            # 先尝试使用打包的 ffmpeg
            subprocess.run([self.ffmpeg_path, '-version'],
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL,
                           check=True)
            return True
        except:
            try:
                # 如果失败，尝试系统 ffmpeg
                subprocess.run(['ffmpeg', '-version'],
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL,
                               check=True)
                self.ffmpeg_path = 'ffmpeg'
                self.ffprobe_path = 'ffprobe'
                return True
            except:
                return False

    def get_video_info(self, video_path):
        """获取视频基本信息"""
        try:
            cmd = [
                self.ffprobe_path, '-v', 'quiet', '-print_format', 'json',
                '-show_format', '-show_streams', video_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            info = json.loads(result.stdout)

            # 查找视频流
            video_stream = None
            for stream in info['streams']:
                if stream['codec_type'] == 'video':
                    video_stream = stream
                    break

            if video_stream:
                fps = eval(video_stream.get('r_frame_rate', '0/1'))
                duration = float(info['format'].get('duration', 0))
                width = video_stream.get('width', 0)
                height = video_stream.get('height', 0)

                return {
                    'fps': fps,
                    'duration': duration,
                    'width': width,
                    'height': height,
                    'total_frames': int(fps * duration) if fps > 0 else 0
                }
        except Exception as e:
            self.log(f"获取视频信息失败: {e}")
            return None

    def needs_conversion(self, current_fps):
        """判断是否需要转换帧率"""
        # 直接数字比较，完全精确匹配
        if current_fps != self.target_fps:
            return True, self.target_fps

        # 完全相等才不转换
        return False, current_fps

    def convert_fps(self, input_file, output_file, target_fps, quality='medium'):
        """转换视频帧率"""
        quality_settings = {
            'low': {'crf': '28', 'preset': 'fast'},
            'medium': {'crf': '23', 'preset': 'medium'},
            'high': {'crf': '18', 'preset': 'slow'}
        }

        settings = quality_settings.get(quality, quality_settings['medium'])

        cmd = [
            self.ffmpeg_path,
            '-i', input_file,
            '-r', str(target_fps),
            '-c:v', 'libx264',
            '-crf', settings['crf'],
            '-preset', settings['preset'],
            '-c:a', 'aac',
            '-b:a', '128k',
            '-movflags', '+faststart',
            '-y',
            output_file
        ]

        try:
            self.log("正在转换视频帧率...")
            process = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            self.log("帧率转换完成！")
            return True

        except subprocess.CalledProcessError as e:
            self.log(f"转换失败: {e}")
            return False

    def format_time(self, seconds):
        """
        将秒数转换为时:分:秒格式

        Args:
            seconds: 时间（秒）

        Returns:
            格式化的时间字符串 (HH:MM:SS.SS)
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"

    def calculate_frame_similarity(self, frame1, frame2):
        """
        计算两帧之间的相似度
        """
        # 转换为灰度图
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY) if len(frame1.shape) == 3 else frame1
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY) if len(frame2.shape) == 3 else frame2

        # 调整尺寸以提高计算速度（可选）
        height, width = gray1.shape
        if height > 480:  # 如果分辨率太高，缩小以提高速度
            scale = 480 / height
            new_width = int(width * scale)
            gray1 = cv2.resize(gray1, (new_width, 480))
            gray2 = cv2.resize(gray2, (new_width, 480))

        # 使用SSIM计算相似度
        similarity, _ = ssim(gray1, gray2, full=True)
        return similarity

    def detect_freeze(self, video_path):
        """检测视频中的冻结片段"""
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")

        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps

        self.log(f"\n冻结检测视频信息: {total_frames} 帧, {fps:.2f} FPS, 时长 {self.format_time(duration)}")

        # 读取第一帧
        ret, prev_frame = cap.read()
        if not ret:
            raise ValueError("无法读取视频帧")

        frame_count = 1
        high_similarity_start = None
        self.freeze_segments = []

        while True:
            ret, current_frame = cap.read()
            if not ret:
                break

            # 计算当前帧与前一帧的相似度
            similarity = self.calculate_frame_similarity(prev_frame, current_frame)
            current_time = frame_count / fps

            # 检测冻结开始
            if similarity > self.similarity_threshold:
                if high_similarity_start is None:
                    high_similarity_start = current_time
            else:
                # 相似度降低，检查是否需要记录冻结片段
                if high_similarity_start is not None:
                    freeze_duration = current_time - high_similarity_start
                    if freeze_duration >= self.min_freeze_duration:
                        self.freeze_segments.append({
                            'start_time': high_similarity_start,
                            'end_time': current_time,
                            'duration': freeze_duration
                        })
                        self.log(
                            f"检测到冻结: {self.format_time(high_similarity_start)} - {self.format_time(current_time)} (时长: {freeze_duration:.2f}s)")

                high_similarity_start = None

            # 显示进度
            if frame_count % 100 == 0:
                progress = (frame_count / total_frames) * 100
                self.log(f"处理进度: {progress:.1f}% ({frame_count}/{total_frames})")

            prev_frame = current_frame.copy()
            frame_count += 1

        # 处理视频结束时仍在冻结状态的情况
        if high_similarity_start is not None:
            freeze_duration = duration - high_similarity_start
            if freeze_duration >= self.min_freeze_duration:
                self.freeze_segments.append({
                    'start_time': high_similarity_start,
                    'end_time': duration,
                    'duration': freeze_duration
                })
                self.log(
                    f"检测到冻结: {self.format_time(high_similarity_start)} - {self.format_time(duration)} (时长: {freeze_duration:.2f}s)")

        cap.release()
        return self.freeze_segments

    def print_results(self):
        """打印检测结果"""
        self.log("\n" + "=" * 60)
        self.log("冻结检测结果:")
        self.log("=" * 60)

        if not self.freeze_segments:
            self.log("未检测到画面冻结")
        else:
            self.log(f"共检测到 {len(self.freeze_segments)} 个冻结片段:")
            total_freeze_time = 0

            for i, segment in enumerate(self.freeze_segments, 1):
                start_time_str = self.format_time(segment['start_time'])
                end_time_str = self.format_time(segment['end_time'])

                self.log(f"{i}. {start_time_str} - {end_time_str} "
                         f"(时长: {segment['duration']:.2f}s)")

                total_freeze_time += segment['duration']

            total_freeze_str = self.format_time(total_freeze_time)
            self.log(f"\n总冻结时长: {total_freeze_str}")

    def save_results(self, output_file, original_video_path):
        """保存结果到文件"""
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"原始视频文件: {original_video_path}\n")
            f.write(f"目标帧率: {self.target_fps}fps\n")
            f.write(f"检测参数: 相似度阈值={self.similarity_threshold}, 最小冻结时长={self.min_freeze_duration}s\n")
            f.write(f"检测时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            if not self.freeze_segments:
                f.write("未检测到画面冻结\n")
            else:
                f.write(f"共检测到 {len(self.freeze_segments)} 个冻结片段:\n\n")
                total_freeze_time = 0

                for i, segment in enumerate(self.freeze_segments, 1):
                    start_time_str = self.format_time(segment['start_time'])
                    end_time_str = self.format_time(segment['end_time'])

                    f.write(f"{i}. {start_time_str} - {end_time_str} "
                            f"(时长: {segment['duration']:.2f}s)\n")

                    total_freeze_time += segment['duration']

                total_freeze_str = self.format_time(total_freeze_time)
                f.write(f"\n总冻结时长: {total_freeze_str}\n")

    def process_video(self, video_path, output_file=None):
        """
        完整的视频处理流程：检测帧率 -> 转换帧率（如需要）-> 检测冻结

        Args:
            video_path: 输入视频文件路径
            output_file: 输出结果文件路径（可选）

        Returns:
            freeze_segments: 冻结片段列表
        """
        # 检查ffmpeg是否可用
        if not self.check_ffmpeg():
            raise RuntimeError("未找到ffmpeg。请先安装ffmpeg。")

        # 获取原始视频信息
        self.log(f"分析视频文件: {video_path}")
        video_info = self.get_video_info(video_path)

        if not video_info:
            raise ValueError("无法获取视频信息")

        current_fps = video_info['fps']
        self.log(f"原始视频信息:")
        self.log(f"  分辨率: {video_info['width']}x{video_info['height']}")
        self.log(f"  当前帧率: {current_fps:.2f}fps")
        self.log(f"  时长: {video_info['duration']:.2f}秒")
        self.log(f"  总帧数: {video_info['total_frames']}")

        # 检查是否需要转换帧率
        needs_convert, final_fps = self.needs_conversion(current_fps)

        if needs_convert:
            self.log(f"\n当前帧率 {current_fps:.2f}fps 不等于目标帧率 {self.target_fps}fps，需要转换")

            # 创建临时文件用于转换后的视频
            with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_file:
                temp_video_path = temp_file.name

            try:
                # 转换帧率
                if not self.convert_fps(video_path, temp_video_path, self.target_fps):
                    raise RuntimeError("视频帧率转换失败")

                # 使用转换后的视频进行冻结检测
                video_for_detection = temp_video_path
                self.log(f"使用转换后的视频进行冻结检测（{self.target_fps}fps）")

            except Exception as e:
                # 清理临时文件
                if os.path.exists(temp_video_path):
                    os.unlink(temp_video_path)
                raise e
        else:
            self.log(f"\n当前帧率 {current_fps:.2f}fps 完全等于目标帧率 {self.target_fps}fps，直接进行冻结检测")
            video_for_detection = video_path
            temp_video_path = None

        try:
            # 进行冻结检测
            freeze_segments = self.detect_freeze(video_for_detection)

            # 输出结果
            self.print_results()

            # 保存结果到文件
            if output_file:
                self.save_results(output_file, video_path)
                self.log(f"\n结果已保存到: {output_file}")

            return freeze_segments

        finally:
            # 清理临时文件
            if temp_video_path and os.path.exists(temp_video_path):
                os.unlink(temp_video_path)
                self.log(f"已清理临时文件")


def main():
    """主函数"""
    root = tk.Tk()
    app = VideoFreezeDetectorGUI(root)

    # 设置窗口图标（如果有的话）
    try:
        # root.iconbitmap('icon.ico')  # 如果有图标文件可以取消注释
        pass
    except:
        pass

    # 居中显示窗口
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')

    # 启动GUI
    root.mainloop()


if __name__ == "__main__":
    main()
