"""Local desktop launcher for bounded CHAAL analyses."""

import json
import queue
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from datetime import UTC, datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4

import cv2
from PIL import Image, ImageTk

from src.branding import PLATFORM_NAME
from src.calibration.camera_calibrator import CameraCalibrator
from src.calibration.playing_area import make_playing_area
from src.pipeline import video_metadata, write_json
from src.visualization.analysis_exports import write_report
from src.visualization.review_dashboard import render, review_output_path

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "exports" / "analyses"
REQUESTS = PROJECT / "data" / "processed" / "analysis_requests"


def analysis_config(video, sport, dimensions, first, last, device, *, ball=True, reference=None,
                    role_detector=False, hybrid_ball=False):
    """Build a launch config with the repository's existing model defaults."""
    if not 0 <= first <= last:
        raise ValueError("Enter an ordered, zero-based frame interval.")
    make_playing_area(sport, dimensions)
    if role_detector and sport != "football":
        raise ValueError("The experimental role detector has not been validated for futsal.")
    if hybrid_ball and (sport != "football" or not ball):
        raise ValueError("Experimental football ball fallback requires football and enabled ball detection.")
    config = {
        "video": str(Path(video).resolve()), "sport": sport, "dimensions_metres": dimensions,
        "first_frame": first, "last_frame": last, "guard_shots": True,
        "players": {"weights": "models/yolo11n.pt", "tracker": "experiments/botsort_custom.yaml"},
    }
    if device != "Auto":
        config["device"] = device
    if role_detector:
        config["roles"] = {"weights": "models/football_roles_yolov8x.pt", "interval": 10,
                           "cache": "exports/role_cache"}
        config["experimental_roles"] = True
    if reference is not None:
        config["reference"] = str(reference)
    if ball:
        config["ball"] = {
            "weights": "models/ball_tracker_200_epoch_92L_25M.pt",
            "image_size": 1280, "confidence": 0.15, "max_jump_per_frame": 50,
        }
        if hybrid_ball:
            config["ball"].update(fallback_weights="models/football_roles_yolov8x.pt",
                                  fallback_confidence=.15, confirm_temporally=True)
    return config


class AnnotationWindow:
    """Capture named reference points without modifying source footage."""

    def __init__(self, parent, video, frame_number, area, saved, on_save):
        self.area = area
        self.saved = dict(saved)
        self.on_save = on_save
        capture = cv2.VideoCapture(video)
        try:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number):
                raise ValueError(f"Cannot seek to frame {frame_number}.")
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot read frame {frame_number}.")
        finally:
            capture.release()
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        width, height = rgb.size
        rgb.thumbnail((1020, 615))
        self.scale_x = width / rgb.width
        self.scale_y = height / rgb.height
        self.window = tk.Toplevel(parent)
        self.window.title(f"Reference points · frame {frame_number}")
        self.name = tk.StringVar(value=next(iter(area.point_dict)))
        self.message = tk.StringVar()
        ttk.Label(self.window, text="Choose a visible marking, then click its centre on the video.").pack(
            anchor="w", padx=12, pady=(10, 4)
        )
        controls = ttk.Frame(self.window, padding=8)
        controls.pack(fill="x")
        ttk.Combobox(controls, textvariable=self.name, values=list(area.point_dict),
                     state="readonly", width=34).pack(side="left")
        ttk.Button(controls, text="Clear selected point", command=self.clear).pack(side="left", padx=8)
        ttk.Button(controls, text="Use reference", command=self.save).pack(side="right")
        self.photo = ImageTk.PhotoImage(rgb)
        self.canvas = tk.Canvas(self.window, width=rgb.width, height=rgb.height, highlightthickness=0)
        self.canvas.pack(padx=12)
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.canvas.bind("<Button-1>", self.click)
        ttk.Label(self.window, textvariable=self.message).pack(anchor="w", padx=12, pady=8)
        self.redraw()

    def click(self, event):
        self.saved[self.name.get()] = [round(event.x * self.scale_x, 2),
                                       round(event.y * self.scale_y, 2)]
        self.redraw()

    def clear(self):
        self.saved.pop(self.name.get(), None)
        self.redraw()

    def redraw(self):
        self.canvas.delete("label")
        for name, (x, y) in self.saved.items():
            a, b = x / self.scale_x, y / self.scale_y
            self.canvas.create_oval(a-4, b-4, a+4, b+4, fill="#c6ff7b", tags="label")
            self.canvas.create_text(a+8, b-5, text=name, fill="white", anchor="sw", tags="label")
        self.message.set(f"{len(self.saved)} landmarks selected. Use at least four spread across the view.")

    def save(self):
        try:
            CameraCalibrator(self.area).calibrate(list(self.saved.values()), list(self.saved))
        except ValueError as error:
            messagebox.showerror("Reference could not be fitted", str(error), parent=self.window)
            return
        self.on_save(dict(self.saved))
        self.window.destroy()


class Application:
    """Keep UI work on the main thread and inference in a cancellable process."""

    def __init__(self, root):
        self.root = root
        self.root.title(f"{PLATFORM_NAME} · Local analysis")
        self.root.minsize(740, 630)
        self.video = tk.StringVar()
        self.sport = tk.StringVar(value="football")
        self.length = tk.StringVar(value="105")
        self.width = tk.StringVar(value="68")
        self.first = tk.StringVar(value="0")
        self.last = tk.StringVar(value="0")
        self.anchor_frame = tk.StringVar(value="0")
        self.device = tk.StringVar(value="Auto")
        self.ball = tk.BooleanVar(value=True)
        self.automatic = tk.BooleanVar(value=False)
        self.role_detector = tk.BooleanVar(value=False)
        self.hybrid_ball = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Select a video to inspect it.")
        self.references = {}
        self.events = queue.Queue()
        self.process = None
        self.busy = False
        self.cancel_requested = threading.Event()
        self.runs = []
        self.build()
        self.refresh_history()
        self.root.after(125, self.poll)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def build(self):
        body = ttk.Frame(self.root, padding=24)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=PLATFORM_NAME, font=("Segoe UI", 27, "bold")).pack(anchor="w")
        ttk.Label(body, text="Analyze a local clip and review its observations.").pack(anchor="w")
        form = ttk.Frame(body, padding=(0, 14))
        form.pack(fill="x")
        form.columnconfigure(1, weight=1)
        ttk.Button(form, text="Choose video", command=self.choose).grid(row=0, column=0, sticky="w")
        ttk.Label(form, textvariable=self.video, wraplength=540).grid(row=0, column=1, columnspan=3)
        fields = [
            ("Sport", self.sport, ("football", "futsal")), ("Compute", self.device, ("Auto", "cpu", "0")),
            ("Length (m)", self.length, None), ("Width (m)", self.width, None),
            ("First frame", self.first, None), ("Last frame", self.last, None),
            ("Reference frame", self.anchor_frame, None),
        ]
        for index, (label, variable, choices) in enumerate(fields):
            row, col = index // 2 + 1, (index % 2) * 2
            ttk.Label(form, text=label).grid(row=row, column=col, sticky="w", pady=3)
            widget = (
                ttk.Combobox(form, textvariable=variable, values=choices, state="readonly", width=14)
                if choices else ttk.Entry(form, textvariable=variable, width=16)
            )
            widget.grid(row=row, column=col+1, sticky="w", padx=6)
            if variable is self.sport:
                widget.bind("<<ComboboxSelected>>", self.set_sport_defaults)
        ttk.Button(form, text="Mark reference", command=self.annotate).grid(row=4, column=2, sticky="w")
        ttk.Checkbutton(body, text="Detect ball candidates", variable=self.ball).pack(anchor="w")
        ttk.Checkbutton(
            body, text="Experimental automatic football calibration", variable=self.automatic
        ).pack(anchor="w")
        ttk.Checkbutton(body, text="Experimental semantic roles on existing person tracks",
                        variable=self.role_detector).pack(anchor="w")
        ttk.Checkbutton(body, text="Experimental ball fallback + temporal confirmation",
                        variable=self.hybrid_ball).pack(anchor="w")
        actions = ttk.Frame(body)
        actions.pack(fill="x", pady=10)
        self.start_button = ttk.Button(actions, text="Run analysis", command=self.start)
        self.start_button.pack(side="left")
        self.cancel_button = ttk.Button(actions, text="Cancel current run", command=self.cancel,
                                        state="disabled")
        self.cancel_button.pack(side="left", padx=8)
        ttk.Label(body, textvariable=self.status, wraplength=680).pack(anchor="w", pady=(4, 12))
        ttk.Label(body, text="Saved analyses", font=("Segoe UI", 14, "bold")).pack(anchor="w")
        self.history = tk.Listbox(body, height=7, exportselection=False)
        self.history.pack(fill="both", expand=True, pady=5)
        saved = ttk.Frame(body)
        saved.pack(fill="x")
        ttk.Button(saved, text="Open review", command=self.open_review).pack(side="left")
        ttk.Button(saved, text="Export annotated video", command=self.export_video).pack(
            side="left", padx=8
        )
        ttk.Button(saved, text="Recalculate mapping", command=self.remap_saved).pack(side="left")
        ttk.Button(saved, text="Apply role corrections", command=self.correct_roles).pack(side="left")

    def choose(self):
        path = filedialog.askopenfilename(filetypes=[("Match video", "*.mp4 *.mkv *.mov *.avi *.webm")])
        if path:
            try:
                metadata = video_metadata(path)
            except ValueError as error:
                messagebox.showerror("Unsupported video", str(error))
                return
            self.video.set(path)
            self.last.set(str(max(0, min(metadata["frame_count"] - 1, round(metadata["fps"] * 3) - 1))))
            self.status.set(
                f"{metadata['width']} × {metadata['height']} · {metadata['fps']:.2f} fps · "
                "Three seconds selected for an initial run. Add a reference only for metre positions."
            )

    def set_sport_defaults(self, _event):
        area = make_playing_area(self.sport.get())
        self.length.set(f"{area.LENGTH:g}")
        self.width.set(f"{area.WIDTH:g}")
        if self.sport.get() == "futsal":
            self.status.set("Futsal geometry is available. Indoor detection and tracking are experimental.")

    def current_key(self):
        if not self.video.get():
            raise ValueError("Choose a match video first.")
        return self.video.get(), self.sport.get(), (float(self.length.get()), float(self.width.get()))

    def annotate(self):
        try:
            video, sport, dimensions = key = self.current_key()
            frame = int(self.anchor_frame.get())
            if frame < 0:
                raise ValueError("Reference frame must be nonnegative.")
            area = make_playing_area(sport, dimensions)
            anchors = self.references.setdefault(key, {})
            AnnotationWindow(self.root, video, frame, area, anchors.get(frame, {}),
                             lambda points: anchors.update({frame: points}))
        except (ValueError, OSError) as error:
            messagebox.showerror("Cannot open reference", str(error))

    def start(self):
        try:
            video, sport, dimensions = key = self.current_key()
            first, last = int(self.first.get()), int(self.last.get())
            config = analysis_config(video, sport, dimensions, first, last, self.device.get(),
                                     ball=self.ball.get(), role_detector=self.role_detector.get(),
                                     hybrid_ball=self.hybrid_ball.get())
            run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
            REQUESTS.mkdir(parents=True, exist_ok=True)
            anchors = sorted(self.references.get(key, {}).items())
            if self.automatic.get():
                if sport != "football" or anchors:
                    raise ValueError("Automatic mode requires football and no manual references.")
                config["automatic_calibration"] = True
            if not anchors and not self.automatic.get():
                proceed = messagebox.askyesno(
                    "Pitch mapping needs a reference",
                    "This run will detect players and the ball, with pitch positions unavailable. "
                    "Choose No to mark at least four reference landmarks first. "
                    "Continue with image observations only?"
                )
                if not proceed:
                    return
            if anchors:
                frame, points = anchors[0]
                reference = REQUESTS / f"{run_id}_reference.json"
                write_json(reference, {
                    "video": config["video"], "sport": sport, "reference_frame": frame,
                    "image_landmarks": points,
                    "anchors": [{"frame": n, "image_landmarks": p} for n, p in anchors[1:]],
                })
                config["reference"] = str(reference)
            request = REQUESTS / f"{run_id}.json"
            write_json(request, config)
            self.worker(["-m", "src.pipeline", str(request), str(RUNS / run_id)])
        except (ValueError, OSError) as error:
            messagebox.showerror("Cannot launch analysis", str(error))

    def worker(self, args):
        if self.busy:
            return
        self.busy = True
        self.cancel_requested.clear()
        self.start_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.status.set("Starting local processing…")

        def run_process():
            try:
                self.process = subprocess.Popen(
                    [sys.executable, "-u", *args], cwd=PROJECT,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                )
                if self.cancel_requested.is_set():
                    self.process.terminate()
                last_line = ""
                for line in self.process.stdout:
                    if line.strip():
                        last_line = line.strip()
                    if line.startswith(("INFO", "ERROR")):
                        self.events.put(("progress", line.strip()))
                code = self.process.wait()
                self.events.put(("done", "Processing cancelled." if self.cancel_requested.is_set()
                                 else "Completed." if code == 0
                                 else f"Processing failed (exit {code}). {last_line}"))
            except OSError as error:
                self.events.put(("done", str(error)))
            finally:
                self.process = None

        threading.Thread(target=run_process, daemon=True).start()

    def cancel(self):
        self.cancel_requested.set()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()

    def close(self):
        self.cancel()
        self.root.destroy()

    def poll(self):
        while not self.events.empty():
            kind, message = self.events.get_nowait()
            self.status.set(message)
            if kind == "done":
                self.busy = False
                self.start_button.configure(state="normal")
                self.cancel_button.configure(state="disabled")
                self.refresh_history()
        self.root.after(125, self.poll)

    def refresh_history(self):
        self.runs = sorted(RUNS.glob("*/summary.json"), reverse=True)
        self.history.delete(0, "end")
        for item in self.runs:
            try:
                summary = json.loads(item.read_text(encoding="utf-8"))
                label = f"{item.parent.name} · {Path(summary['source_video']).name}"
                self.history.insert("end", label)
            except (OSError, ValueError, KeyError):
                self.history.insert("end", f"{item.parent.name} · unreadable summary")

    def selected(self):
        choice = self.history.curselection()
        if not choice:
            raise ValueError("Select a completed analysis first.")
        return self.runs[choice[0]].parent

    def open_review(self):
        try:
            run = self.selected()
            report, review = run / "report.md", review_output_path(run)
            if not report.exists():
                write_report(run)
            if not review.exists():
                render(run, review)
            webbrowser.open(review.as_uri())
        except (ValueError, OSError) as error:
            messagebox.showerror("Cannot open review", str(error))

    def export_video(self):
        try:
            run = self.selected()
            target = run / "annotated.mp4"
            if target.exists():
                self.status.set(f"Annotated video already exists at {target}.")
                return
            self.worker(["-m", "src.visualization.analysis_exports", str(run), "--video", str(target)])
        except ValueError as error:
            messagebox.showerror("Cannot export", str(error))

    def remap_saved(self):
        """Choose a saved reference and reuse a completed run's cached observations."""
        try:
            run = self.selected()
            reference = filedialog.askopenfilename(
                title="Choose a reference for this analysis video",
                initialdir=REQUESTS, filetypes=[("Saved reference", "*.json")],
            )
            if not reference:
                return
            output = RUNS / (run.name + "-remap-" + uuid4().hex[:8])
            self.worker(["-m", "src.calibration.remap_analysis", str(run), reference, str(output)])
        except ValueError as error:
            messagebox.showerror("Cannot recalculate mapping", str(error))

    def correct_roles(self):
        """Import exact-cache, frame-scoped review labels without model inference."""
        try:
            run = self.selected()
            manifest = filedialog.askopenfilename(title="Choose exported reviewed roles",
                                                 filetypes=[("Role corrections", "*.json")])
            if not manifest:
                return
            output = RUNS / (run.name + "-roles-" + uuid4().hex[:8])
            self.worker(["-m", "src.teams.role_corrections", str(run), manifest, str(output)])
        except ValueError as error:
            messagebox.showerror("Cannot apply role corrections", str(error))


def main():
    root = tk.Tk()
    Application(root)
    root.mainloop()


if __name__ == "__main__":
    main()
