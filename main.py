import os
import re
import sqlite3
import threading
import time
import traceback
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import customtkinter as ctk
import cv2
import pyautogui
import tkinter as tk
from PIL import ImageGrab
from tkinter import filedialog, messagebox

try:
    import tkinterdnd2
except ImportError:
    tkinterdnd2 = None

try:
    import keyboard
except ImportError:
    keyboard = None


def extract_ocr_result(results):
    """Normalize legacy and newer PaddleOCR result shapes."""
    lines = []
    confidences = []

    def add_line(text, confidence=0.0):
        if isinstance(text, str) and text.strip():
            lines.append(text.strip())
            try:
                confidence = float(confidence)
            except (TypeError, ValueError):
                confidence = 0.0
            confidences.append(confidence)

    def visit(obj):
        if isinstance(obj, dict):
            rec_texts = obj.get("rec_texts")
            rec_scores = obj.get("rec_scores")
            if isinstance(rec_texts, (list, tuple)):
                if not isinstance(rec_scores, (list, tuple)):
                    rec_scores = [0.0] * len(rec_texts)
                for text, confidence in zip(rec_texts, rec_scores):
                    add_line(text, confidence)
                return

            if "text" in obj:
                add_line(obj.get("text"), obj.get("score", obj.get("confidence", 0.0)))

            for key in ("result", "data", "res"):
                if key in obj:
                    visit(obj[key])

        elif isinstance(obj, (list, tuple)):
            if len(obj) >= 2 and isinstance(obj[1], (list, tuple)):
                if obj[1] and isinstance(obj[1][0], str):
                    add_line(obj[1][0], obj[1][1] if len(obj[1]) > 1 else 0.0)
                    return
            for item in obj:
                visit(item)

    visit(results)

    extracted_text = "\n".join(lines)
    average_confidence = (
        sum(confidences) / len(confidences) * 100
        if confidences
        else 0.0
    )
    return extracted_text, average_confidence


def split_typable_text(text):
    """Keep ordinary text separate from newline and tab special keys."""
    return re.split(r"([\n\t])", text)


class OcrTypingAssistant(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("OCR Typing Assistant")
        self.geometry("980x760")
        self.minsize(920, 720)
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.ocr_reader = None
        self.current_image_path = None
        self.stop_event = threading.Event()
        self.typing_pause_event = threading.Event()
        self.typing_pause_event.set()
        self.typing_thread = None
        self.ocr_thread = None
        self.history = []
        self.ocr_cache = {}
        self.history_label_map = {}
        self.ocr_lock = threading.Lock()
        self.ocr_reader_lock = threading.Lock()
        self.ocr_request_id = 0
        self.selection_countdown_cancelled = False
        self.selection_countdown_after_id = None
        self.preprocessing_mode = "Fast"

        self.screenshots_path = Path("screenshots")
        self.screenshots_path.mkdir(parents=True, exist_ok=True)
        self.history_db_path = Path("ocr_history.db")
        self._initialize_history_db()
        self.history = self._load_history()

        self._build_interface()
        self._refresh_history_menu()
        self._setup_hotkey()
        self._setup_drag_and_drop()
        self.after(1000, self._warmup_ocr)

    def _build_interface(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)
        self.grid_rowconfigure(2, weight=1)
        self.grid_rowconfigure(3, weight=0)

        header_frame = ctk.CTkFrame(self, fg_color="#1f2328")
        header_frame.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 8))
        header_frame.grid_columnconfigure((0, 1, 2, 3, 4, 5), weight=1)

        self.upload_button = ctk.CTkButton(header_frame, text="Upload Image (Ctrl+O)", command=self.upload_image)
        self.upload_button.grid(row=0, column=0, padx=6, pady=8, sticky="ew")

        self.capture_button = ctk.CTkButton(header_frame, text="Capture Region (Ctrl+Shift+C)", command=self.start_capture_mode)
        self.capture_button.grid(row=0, column=1, padx=6, pady=8, sticky="ew")

        self.paste_button = ctk.CTkButton(header_frame, text="Paste Text (Ctrl+P)", command=self.paste_text)
        self.paste_button.grid(row=0, column=2, padx=6, pady=8, sticky="ew")

        self.select_button = ctk.CTkButton(header_frame, text="Select Text (Ctrl+S)", command=self.select_text)
        self.select_button.grid(row=0, column=3, padx=6, pady=8, sticky="ew")

        self.clear_button = ctk.CTkButton(header_frame, text="Clear Text (Ctrl+L)", command=self.clear_text)
        self.clear_button.grid(row=0, column=4, padx=6, pady=8, sticky="ew")

        self.exit_button = ctk.CTkButton(header_frame, text="Exit (Ctrl+Q)", fg_color="#c0392b", hover_color="#e74c3c", command=self.on_exit)
        self.exit_button.grid(row=0, column=5, padx=6, pady=8, sticky="ew")

        typing_frame = ctk.CTkFrame(self, fg_color="transparent")
        typing_frame.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 12))
        typing_frame.grid_columnconfigure((0, 1), weight=1)

        self.start_button = ctk.CTkButton(typing_frame, text="Start Typing (Ctrl+T)", command=self.start_typing, fg_color="#1f75fe", hover_color="#4a90e2")
        self.start_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.pause_button = ctk.CTkButton(typing_frame, text="Pause Typing", command=self.toggle_typing_pause, fg_color="#6c757d")
        self.pause_button.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        status_frame = ctk.CTkFrame(self, fg_color="#1f2328")
        status_frame.grid(row=2, column=0, sticky="nsew", padx=12, pady=(0, 12))
        status_frame.grid_columnconfigure(0, weight=3)
        status_frame.grid_columnconfigure(1, weight=1)
        status_frame.grid_rowconfigure(0, weight=1)
        status_frame.grid_rowconfigure(1, weight=1)

        preview_frame = ctk.CTkFrame(status_frame, fg_color="#252a33")
        preview_frame.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 8), pady=8)
        preview_frame.grid_columnconfigure(0, weight=1)
        preview_frame.grid_rowconfigure(1, weight=1)

        controls_frame = ctk.CTkFrame(status_frame, fg_color="#252a33")
        controls_frame.grid(row=0, column=1, sticky="nsew", pady=8)
        controls_frame.grid_columnconfigure(0, weight=1)
        controls_frame.grid_rowconfigure(5, weight=1)

        preview_label = ctk.CTkLabel(preview_frame, text="Text Preview", anchor="w", font=ctk.CTkFont(size=16, weight="bold"))
        preview_label.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 4))

        self.preview_text = ctk.CTkTextbox(preview_frame, width=640, height=420, corner_radius=10)
        self.preview_text.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))

        self.ocr_status_label = ctk.CTkLabel(controls_frame, text="OCR status: Ready", anchor="w")
        self.ocr_status_label.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 4))

        self.countdown_label = ctk.CTkLabel(controls_frame, text="Countdown: Idle", anchor="w")
        self.countdown_label.grid(row=1, column=0, sticky="ew", padx=12, pady=4)

        speed_label = ctk.CTkLabel(controls_frame, text="Typing speed (delay sec)", anchor="w")
        speed_label.grid(row=2, column=0, sticky="ew", padx=12, pady=(16, 4))

        self.speed_slider = ctk.CTkSlider(controls_frame, from_=0.001, to=0.05, number_of_steps=40)
        self.speed_slider.set(0.01)
        self.speed_slider.grid(row=3, column=0, sticky="ew", padx=12, pady=4)

        self.speed_value_label = ctk.CTkLabel(controls_frame, text="0.01 sec / char", anchor="w")
        self.speed_value_label.grid(row=4, column=0, sticky="ew", padx=12, pady=(4, 16))
        self.speed_slider.configure(command=self._update_speed_label)

        preprocessing_label = ctk.CTkLabel(controls_frame, text="OCR preprocessing", anchor="w")
        preprocessing_label.grid(row=5, column=0, sticky="ew", padx=12, pady=(8, 4))

        self.preprocessing_switch = ctk.CTkSegmentedButton(
            controls_frame,
            values=["Fast", "Enhanced"],
            command=self._set_preprocessing_mode,
        )
        self.preprocessing_switch.set("Fast")
        self.preprocessing_switch.grid(row=6, column=0, sticky="ew", padx=12, pady=(4, 8))

        self.cancel_ocr_button = ctk.CTkButton(
            controls_frame,
            text="Cancel OCR",
            command=self.cancel_ocr,
            fg_color="#8b3a3a",
            hover_color="#a64d4d",
            state="disabled",
        )
        self.cancel_ocr_button.grid(row=7, column=0, sticky="ew", padx=12, pady=(4, 12))

        log_frame = ctk.CTkFrame(status_frame, fg_color="#252a33")
        log_frame.grid(row=1, column=1, sticky="nsew", padx=(0, 8), pady=8)
        log_frame.grid_rowconfigure(1, weight=1)
        log_frame.grid_columnconfigure(0, weight=1)

        log_label = ctk.CTkLabel(log_frame, text="Activity Log", anchor="w", font=ctk.CTkFont(size=16, weight="bold"))
        log_label.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 4))

        self.log_text = ctk.CTkTextbox(log_frame, width=280, height=400, corner_radius=10)
        self.log_text.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        self.log_text.configure(state="disabled")

        history_label = ctk.CTkLabel(log_frame, text="Recent text", anchor="w")
        history_label.grid(row=2, column=0, sticky="ew", padx=12, pady=(4, 4))

        self.history_menu = ctk.CTkOptionMenu(
            log_frame,
            values=["No saved text"],
            command=self._load_history_entry,
        )
        self.history_menu.grid(row=3, column=0, sticky="ew", padx=12, pady=(4, 4))

        history_button_frame = ctk.CTkFrame(log_frame, fg_color="transparent")
        history_button_frame.grid(row=4, column=0, sticky="ew", padx=12, pady=(4, 12))
        history_button_frame.grid_columnconfigure((0, 1), weight=1)

        copy_button = ctk.CTkButton(history_button_frame, text="Copy", command=self.copy_preview)
        copy_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        export_button = ctk.CTkButton(history_button_frame, text="Export", command=self.export_preview)
        export_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        hint_label = ctk.CTkLabel(self, text="Type or paste text directly in the preview, or use image upload/capture before clicking Start Typing. Use Pause Typing or ESC to pause/stop. Shortcuts: 0 paste, 1 type, Ctrl+O, Ctrl+Shift+C, Ctrl+P, Ctrl+S, Ctrl+T, Ctrl+L, Ctrl+Q, ESC.", anchor="w", font=ctk.CTkFont(size=12))
        hint_label.grid(row=3, column=0, sticky="ew", padx=12, pady=(0, 10))

    def _update_speed_label(self, value):
        self.speed_value_label.configure(text=f"{float(value):.2f} sec / char")

    def _setup_hotkey(self):
        if keyboard:
            try:
                keyboard.add_hotkey("esc", self.request_stop)
                self.log("Emergency ESC stop enabled.")
            except Exception:
                self.bind("<Escape>", lambda event: self.request_stop())
                self.log("ESC stop available while app is focused.")
        else:
            self.bind("<Escape>", lambda event: self.request_stop())
            self.log("Keyboard library unavailable; ESC works when app is focused.")

        self.bind_all("<Control-o>", lambda event: self.upload_image())
        self.bind_all("<Control-Shift-C>", lambda event: self.start_capture_mode())
        self.bind_all("<Control-p>", lambda event: self.paste_text())
        self.bind_all("<Control-s>", lambda event: self.select_text())
        self.bind_all("<Control-t>", lambda event: self.start_typing())
        self.bind_all("<Control-l>", lambda event: self.clear_text())
        self.bind_all("<Control-q>", lambda event: self.on_exit())
        self.bind_all("<KeyRelease-0>", self._hotkey_zero)
        self.bind_all("<KeyRelease-1>", self._hotkey_one)
        self.log("Shortcut keys enabled: Ctrl+O upload, Ctrl+Shift+C capture, Ctrl+P paste, Ctrl+S select, Ctrl+T type, Ctrl+L clear, Ctrl+Q exit, 0 paste, 1 type.")

    def _setup_drag_and_drop(self):
        if tkinterdnd2 is None:
            self.log("Drag-and-drop disabled: tkinterdnd2 not installed.")
            return

        if not hasattr(self, "drop_target_register") or not hasattr(self, "dnd_bind"):
            self.log("Drag-and-drop unsupported by this Tk root.")
            return

        try:
            self.drop_target_register(tkinterdnd2.DND_FILES)
            self.dnd_bind("<<Drop>>", self._handle_drop)
            self.log("Drag-and-drop enabled for image files.")
        except Exception as exc:
            self.log(f"Drag-and-drop unavailable: {exc}")

    def _hotkey_zero(self, event):
        if self.focus_get() == self.preview_text:
            return
        self.paste_text()

    def _hotkey_one(self, event):
        if self.focus_get() == self.preview_text:
            return
        self.start_typing()

    def _ui_call(self, callback, *args, **kwargs):
        if threading.current_thread() is threading.main_thread():
            callback(*args, **kwargs)
        else:
            self.after(0, lambda: callback(*args, **kwargs))

    def _set_preprocessing_mode(self, value):
        self.preprocessing_mode = value
        self.log(f"OCR preprocessing set to {value}.")

    def _initialize_history_db(self):
        with sqlite3.connect(self.history_db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    text TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def _load_history(self):
        try:
            with sqlite3.connect(self.history_db_path) as connection:
                rows = connection.execute(
                    """
                    SELECT id, created_at, source, text
                    FROM history
                    ORDER BY id DESC
                    LIMIT 20
                    """
                ).fetchall()
            return [
                {"id": row[0], "created_at": row[1], "source": row[2], "text": row[3]}
                for row in rows
            ]
        except sqlite3.Error as exc:
            self.log(f"History load error: {exc}")
            return []

    def _refresh_history_menu(self):
        if not self.history:
            self.history_label_map = {}
            self.history_menu.configure(values=["No saved text"])
            self.history_menu.set("No saved text")
            return

        labels = []
        self.history_label_map = {}
        for entry in self.history:
            preview = re.sub(r"\s+", " ", entry["text"]).strip()
            preview = preview[:35] + ("..." if len(preview) > 35 else "")
            label = f"{entry['created_at']} | {entry['source']} | {preview}"
            labels.append(label)
            self.history_label_map[label] = entry["text"]
        self.history_menu.configure(values=labels)
        self.history_menu.set(labels[0])

    def _load_history_entry(self, label):
        if not label or label == "No saved text":
            return
        text = self.history_label_map.get(label)
        if text is not None:
            self.preview_text.delete("0.0", "end")
            self.preview_text.insert("0.0", text)
            self.ocr_status_label.configure(text="OCR status: Loaded from history.")

    def copy_preview(self):
        text = self.preview_text.get("0.0", "end").rstrip()
        if not text:
            messagebox.showwarning("Copy Text", "The preview is empty.")
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.log("Preview text copied to clipboard.")

    def export_preview(self):
        text = self.preview_text.get("0.0", "end").rstrip()
        if not text:
            messagebox.showwarning("Export Text", "The preview is empty.")
            return
        file_path = filedialog.asksaveasfilename(
            title="Export Text",
            defaultextension=".txt",
            filetypes=[("Text file", "*.txt"), ("All files", "*.*")],
        )
        if not file_path:
            return
        try:
            Path(file_path).write_text(text, encoding="utf-8")
            self.log(f"Preview exported: {os.path.basename(file_path)}")
        except OSError as exc:
            messagebox.showerror("Export Failed", str(exc))

    def _initialize_ocr(self):
        with self.ocr_reader_lock:
            if self.ocr_reader is not None:
                return

            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:
                raise RuntimeError(
                    "PaddleOCR is not installed. Run: python -m pip install paddleocr"
                ) from exc

            try:
                self.ocr_reader = PaddleOCR(use_angle_cls=True, lang="en")
            except Exception:
                try:
                    self.ocr_reader = PaddleOCR(
                        use_textline_orientation=True,
                        lang="en",
                    )
                except Exception:
                    self.ocr_reader = PaddleOCR(lang="en")

    def _warmup_ocr(self):
        def warmup():
            try:
                self._ui_call(
                    self.ocr_status_label.configure,
                    text="OCR status: Loading OCR engine...",
                )
                self._initialize_ocr()
                self._ui_call(
                    self.ocr_status_label.configure,
                    text="OCR status: Ready",
                )
                self._ui_call(
                    self.log,
                    "OCR engine loaded and ready.",
                )
            except Exception as exc:
                self._ui_call(
                    self.ocr_status_label.configure,
                    text="OCR status: OCR engine unavailable",
                )
                self._ui_call(
                    self.log,
                    f"OCR initialization error: {exc}",
                )

        threading.Thread(target=warmup, daemon=True).start()

    def _start_ocr(self, image_path, status):
        self.ocr_request_id += 1
        request_id = self.ocr_request_id
        self.ocr_status_label.configure(text=status)
        self.cancel_ocr_button.configure(state="normal")
        self.upload_button.configure(state="disabled")
        self.capture_button.configure(state="disabled")
        self.ocr_thread = threading.Thread(
            target=self._run_ocr,
            args=(image_path, request_id),
            daemon=True,
        )
        self.ocr_thread.start()

    def cancel_ocr(self):
        self.ocr_request_id += 1
        self.ocr_status_label.configure(text="OCR status: Canceled.")
        self.cancel_ocr_button.configure(state="disabled")
        self.upload_button.configure(state="normal")
        self.capture_button.configure(state="normal")
        self.log("OCR canceled.")

    def _finish_ocr_ui(self):
        self.cancel_ocr_button.configure(state="disabled")
        self.upload_button.configure(state="normal")
        self.capture_button.configure(state="normal")

    def _get_ocr_cache_key(self, image_path):
        try:
            stat = os.stat(image_path)
            identity = f"{os.path.abspath(image_path)}:{stat.st_mtime_ns}:{stat.st_size}:{self.preprocessing_mode}"
        except OSError:
            identity = f"{os.path.abspath(image_path)}:{self.preprocessing_mode}"
        return sha256(identity.encode("utf-8")).hexdigest()

    def _handle_drop(self, event):
        data = event.data
        if not data:
            return

        paths = []
        if data.startswith("{") and data.endswith("}"):
            entries = data[1:-1].split("} {")
            for entry in entries:
                paths.append(entry)
        else:
            paths = data.split()

        image_paths = [p for p in paths if p and os.path.isfile(p) and p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"))]
        if not image_paths:
            self.log("Dropped item is not a supported image file.")
            messagebox.showwarning("Unsupported drop", "Please drop an image file (.png, .jpg, .jpeg, .bmp, .tiff, .webp).")
            return

        self.current_image_path = image_paths[0]
        self.log(f"Dropped image loaded: {os.path.basename(self.current_image_path)}")
        self._start_ocr(self.current_image_path, "OCR status: Processing dropped image...")

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp")],
        )
        if not file_path:
            return

        self.current_image_path = file_path
        self.log(f"Image selected: {os.path.basename(file_path)}")
        self._start_ocr(file_path, "OCR status: Preparing image...")

    def paste_text(self):
        try:
            text = self.clipboard_get()
        except Exception:
            text = None

        if not text:
            self.log("Clipboard does not contain text.")
            messagebox.showwarning("Paste Text", "Clipboard does not contain any text.")
            return

        self.preview_text.delete("0.0", "end")
        self.preview_text.insert("0.0", text)
        self.ocr_status_label.configure(text="OCR status: Text pasted into preview.")
        self.log("Pasted text from clipboard into preview.")
        self._append_history(text, "clipboard")

    def select_text(self):
        self.selection_countdown_cancelled = False
        self.ocr_status_label.configure(text="OCR status: Copying selected text in 5 seconds. Switch to the source app now.")
        self.countdown_label.configure(text="Copying selected text in 5 seconds...")
        self.log("Select Text pressed; waiting 5 seconds to copy external selection.")
        self._copy_selected_text_countdown(5)

    def _copy_selected_text_countdown(self, seconds):
        if self.selection_countdown_cancelled:
            self.countdown_label.configure(text="Countdown: Idle")
            return

        if seconds <= 0:
            try:
                pyautogui.hotkey("ctrl", "c")
                self.log("Sent Ctrl+C to copy external selection.")
                self.selection_countdown_after_id = self.after(300, self._paste_copied_text_into_preview)
            except Exception as exc:
                self.log(f"Failed to send copy hotkey: {exc}")
                messagebox.showwarning("Select Text", "Could not copy selected text from the external app.")
                self.countdown_label.configure(text="Countdown: Idle")
            return

        self.countdown_label.configure(text=f"Copying selected text in {seconds} seconds...")
        self.selection_countdown_after_id = self.after(1000, self._copy_selected_text_countdown, seconds - 1)

    def _paste_copied_text_into_preview(self):
        try:
            text = self.clipboard_get()
        except Exception:
            text = None

        if not text:
            self.log("Clipboard did not contain copied text after timer.")
            messagebox.showwarning("Select Text", "No text was copied from the external selection.")
            self.countdown_label.configure(text="Countdown: Idle")
            return

        self.preview_text.delete("0.0", "end")
        self.preview_text.insert("0.0", text)
        self.ocr_status_label.configure(text="OCR status: Selected text copied into preview.")
        self.countdown_label.configure(text="Countdown: Idle")
        self.log("External selection copied into preview after countdown.")
        self._append_history(text, "selection")
        self.start_typing()

    def start_capture_mode(self):
        self.log("Starting capture mode.")
        self.withdraw()
        self.after(300, self._capture_screen_region)

    def _capture_screen_region(self):
        try:
            bbox = self._snip_screen_region()
            if not bbox:
                self.log("Capture canceled.")
                return

            screenshot = ImageGrab.grab(bbox)
            image_path = self.screenshots_path / f"ocr_capture_{int(time.time())}.png"
            screenshot.save(image_path)
            self.current_image_path = str(image_path)
            self.log(f"Captured region saved: {image_path.name}")
            self._start_ocr(str(image_path), "OCR status: Processing captured image...")
        except Exception as err:
            self.log(f"Capture error: {err}")
        finally:
            self.deiconify()

    def _snip_screen_region(self):
        overlay = tk.Toplevel(self)
        overlay.attributes("-fullscreen", True)
        overlay.attributes("-alpha", 0.25)
        overlay.attributes("-topmost", True)
        overlay.configure(bg="black")

        canvas = tk.Canvas(overlay, cursor="cross", bg="black")
        canvas.pack(fill="both", expand=True)

        capture_data = {"start": None, "rect": None, "bbox": None}

        def on_button_press(event):
            capture_data["start"] = (event.x, event.y)
            capture_data["rect"] = canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="#00ffff", width=2)

        def on_move(event):
            if capture_data["rect"]:
                x1, y1 = capture_data["start"]
                canvas.coords(capture_data["rect"], x1, y1, event.x, event.y)

        def on_button_release(event):
            if not capture_data["start"]:
                return
            x1, y1 = capture_data["start"]
            x2, y2 = event.x, event.y
            capture_data["bbox"] = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            overlay.destroy()

        def on_escape(event=None):
            capture_data["bbox"] = None
            overlay.destroy()

        canvas.bind("<ButtonPress-1>", on_button_press)
        canvas.bind("<B1-Motion>", on_move)
        canvas.bind("<ButtonRelease-1>", on_button_release)
        overlay.bind('<Escape>', on_escape)
        overlay.wait_window()

        return capture_data["bbox"]

    def _run_ocr(self, image_path, request_id):
        with self.ocr_lock:
            if request_id != self.ocr_request_id:
                return

            started_at = time.monotonic()
            try:
                if not os.path.exists(image_path):
                    raise FileNotFoundError("Image not found.")

                cache_key = self._get_ocr_cache_key(image_path)
                cached = self.ocr_cache.get(cache_key)
                if cached is not None:
                    text, confidence = cached
                    self._ui_call(
                        self.log,
                        "OCR result loaded from cache.",
                    )
                else:
                    image = self._preprocess_image(image_path)
                    text, confidence = self._extract_text(image)
                    if request_id == self.ocr_request_id:
                        self.ocr_cache[cache_key] = (text, confidence)

                if request_id != self.ocr_request_id:
                    return

                if not text.strip():
                    self._ui_call(
                        self.ocr_status_label.configure,
                        text="OCR status: No text found.",
                    )
                    self._ui_call(self._finish_ocr_ui)
                    self._ui_call(self.log, "OCR completed, but no text was detected.")
                    return

                def update_preview():
                    self.preview_text.delete("0.0", "end")
                    self.preview_text.insert("0.0", text)
                    self.ocr_status_label.configure(
                        text=f"OCR status: Complete ({confidence:.1f}% confidence)"
                    )

                self._ui_call(update_preview)
                elapsed = time.monotonic() - started_at
                self._ui_call(
                    self.log,
                    f"OCR completed in {elapsed:.1f}s with confidence {confidence:.1f}%.",
                )
                self._append_history(text, "ocr")
                self._ui_call(self._finish_ocr_ui)
            except Exception as exc:
                if request_id == self.ocr_request_id:
                    self._ui_call(
                        self.ocr_status_label.configure,
                        text="OCR status: Error during OCR.",
                    )
                    self._ui_call(self.log, f"OCR error: {exc}")
                    self._ui_call(self._finish_ocr_ui)
                traceback.print_exc()

    def _preprocess_image(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Cannot open image file.")
        height, width = image.shape[:2]
        scale_ratio = min(2.0, max(1.0, 1024 / max(width, height)))
        if scale_ratio != 1.0:
            interpolation = (
                cv2.INTER_CUBIC
                if scale_ratio > 1.0
                else cv2.INTER_AREA
            )
            image = cv2.resize(
                image,
                None,
                fx=scale_ratio,
                fy=scale_ratio,
                interpolation=interpolation,
            )

        if self.preprocessing_mode == "Enhanced":
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return image

    def _extract_text(self, image):
        try:
            self._initialize_ocr()

            # Newer versions expose `predict`; avoid passing unsupported kwargs like 'cls'
            try:
                results = self.ocr_reader.predict(image)
            except Exception:
                if hasattr(self.ocr_reader, "ocr"):
                    results = self.ocr_reader.ocr(image)
                else:
                    raise RuntimeError("PaddleOCR does not provide predict() or ocr().")

            if not results:
                return "", 0.0

            return extract_ocr_result(results)
        except Exception as exc:
            self._ui_call(self.log, f"OCR runtime error: {exc}")
            return "", 0.0

    def start_typing(self):
        current_text = self.preview_text.get("0.0", "end").rstrip()
        if not current_text.strip():
            messagebox.showwarning("No Text", "Please upload an image and extract text before typing.")
            return

        if self.typing_thread and self.typing_thread.is_alive():
            messagebox.showinfo("Typing Active", "Typing is already running.")
            return

        delay = float(self.speed_slider.get())
        self.stop_event.clear()
        self.typing_pause_event.set()
        self.pause_button.configure(text="Pause Typing", fg_color="#6c757d")
        self.typing_thread = threading.Thread(
            target=self._prepare_and_type,
            args=(current_text, delay),
            daemon=True,
        )
        self.typing_thread.start()

    def _prepare_and_type(self, text, delay):
        self._ui_call(
            self.log,
            "Typing will begin in 3 seconds. Place cursor manually in destination.",
        )
        for countdown in range(3, 0, -1):
            if self.stop_event.is_set():
                self._ui_call(
                    self.countdown_label.configure,
                    text="Countdown stopped",
                )
                self._ui_call(self.log, "Typing canceled before starting.")
                return
            while not self.typing_pause_event.is_set():
                if self.stop_event.is_set():
                    return
                time.sleep(0.05)
            self._ui_call(
                self.countdown_label.configure,
                text=f"Typing in {countdown}...",
            )
            time.sleep(1)

        self._ui_call(self.countdown_label.configure, text="Typing now...")
        self._ui_call(self.log, "Typing started.")
        self._type_text(text, delay)

        if self.stop_event.is_set():
            self._ui_call(self.countdown_label.configure, text="Typing stopped")
            self._ui_call(self.log, "Typing was stopped by ESC.")
        else:
            self._ui_call(self.countdown_label.configure, text="Typing complete")
            self._ui_call(self.log, "Typing completed successfully.")

    def _type_text(self, text, delay):
        chunk_size = 64
        segments = split_typable_text(text)
        for segment in segments:
            if self.stop_event.is_set():
                return
            while not self.typing_pause_event.is_set():
                if self.stop_event.is_set():
                    return
                time.sleep(0.05)
            if segment == "\n":
                pyautogui.press("enter")
            elif segment == "\t":
                pyautogui.press("tab")
            elif segment:
                for start in range(0, len(segment), chunk_size):
                    if self.stop_event.is_set():
                        return
                    while not self.typing_pause_event.is_set():
                        if self.stop_event.is_set():
                            return
                        time.sleep(0.05)
                    pyautogui.write(
                        segment[start:start + chunk_size],
                        interval=delay,
                    )

    def toggle_typing_pause(self):
        if not self.typing_thread or not self.typing_thread.is_alive():
            self.log("No typing operation is active.")
            return
        if self.typing_pause_event.is_set():
            self.typing_pause_event.clear()
            self.pause_button.configure(text="Resume Typing", fg_color="#d97706")
            self.countdown_label.configure(text="Typing paused")
            self.log("Typing paused.")
        else:
            self.typing_pause_event.set()
            self.pause_button.configure(text="Pause Typing", fg_color="#6c757d")
            self.countdown_label.configure(text="Typing now...")
            self.log("Typing resumed.")

    def request_stop(self):
        self.selection_countdown_cancelled = True
        self.typing_pause_event.set()
        self.pause_button.configure(text="Pause Typing", fg_color="#6c757d")

        def cancel_selection_countdown():
            if self.selection_countdown_after_id is not None:
                try:
                    self.after_cancel(self.selection_countdown_after_id)
                except Exception:
                    pass
                self.selection_countdown_after_id = None
            self.countdown_label.configure(text="Emergency stop requested")
            self.log("Emergency stop activated.")

        self._ui_call(cancel_selection_countdown)
        if self.stop_event.is_set():
            return
        self.stop_event.set()

    def clear_text(self):
        self.preview_text.delete("0.0", "end")
        self.ocr_status_label.configure(text="OCR status: Ready")
        self.countdown_label.configure(text="Countdown: Idle")
        self.log("Preview text cleared.")

    def _append_history(self, text, source="clipboard"):
        if not text or not text.strip():
            return
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        try:
            with sqlite3.connect(self.history_db_path) as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO history (created_at, source, text)
                    VALUES (?, ?, ?)
                    """,
                    (created_at, source, text),
                )
                connection.commit()
                entry_id = cursor.lastrowid
        except sqlite3.Error as exc:
            self._ui_call(self.log, f"History save error: {exc}")
            return

        entry = {
            "id": entry_id,
            "created_at": created_at,
            "source": source,
            "text": text,
        }
        self.history.insert(0, entry)
        self.history = self.history[:20]
        self._ui_call(self._refresh_history_menu)

    def log(self, message):
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{timestamp}] {message}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def on_exit(self):
        if keyboard:
            try:
                keyboard.unhook_all_hotkeys()
            except Exception as e:
                self.log(f"Hotkey cleanup error: {e}")
        self.destroy()


if __name__ == "__main__":
    app = OcrTypingAssistant()
    app.mainloop()
