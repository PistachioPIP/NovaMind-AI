import gc
import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk
import numpy as np
import psutil
import torch
from PIL import Image
from moviepy import ImageSequenceClip
from proglog import ProgressBarLogger
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)
from diffusers import (
    AnimateDiffPipeline,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    MotionAdapter,
    StableDiffusionPipeline,
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
HISTORY_FILE = BASE_DIR / "chat_history.json"

CHAT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
IMAGE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
MOTION_MODEL = "guoyww/animatediff-motion-adapter-v1-5-2"

MAX_NEW_TOKENS = 2048

BG = "#0B0E17"
PANEL = "#121827"
CARD = "#192235"
ACCENT = "#7667F5"
MUTED = "#9AA8C4"

SYSTEM_PROMPT = (
    "You are NovaMind, a helpful AI assistant. "
    "Answer the user's question directly. "
    "Match your answer length to the task: simple questions need short "
    "answers; complex questions need enough detail to be useful. "
    "Do not repeat yourself or add unrelated information. "
    "Do not omit important steps just to be brief. "
    "Finish your sentences, lists, and code blocks. "
    "Be honest about uncertainty."
)

DEFAULT_NEGATIVE = (
    "blurry, distorted, malformed, low quality, "
    "watermark, text, oversaturated"
)


class Cancelled(Exception):
    pass


class CancelText(StoppingCriteria):
    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


class EncodingLogger(ProgressBarLogger):
    def __init__(self, event, publish):
        super().__init__()
        self.event = event
        self.publish = publish
        self.last_update = 0.0

    def callback(self, **changes):
        if self.event.is_set():
            raise Cancelled()

    def bars_callback(self, bar, attr, value, old_value=None):
        if self.event.is_set():
            raise Cancelled()

        if attr != "index":
            return

        now = time.monotonic()
        if now - self.last_update < 0.15:
            return

        self.last_update = now
        total = self.bars.get(bar, {}).get("total") or 1
        fraction = min(1.0, max(0.0, value / total))

        self.publish(
            0.96 + 0.03 * fraction,
            f"Encoding MP4 • {fraction:.0%} • ETA unavailable",
        )


class NovaApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("NovaMind AI")
        self.geometry("1240x840")
        self.minsize(1040, 740)
        self.configure(fg_color=BG)

        self.events = queue.Queue()
        self.cancel_event = threading.Event()
        self.busy = False
        self.closed = False

        self.model = None
        self.tokenizer = None
        self.pipe = None
        self.pipe_kind = None

        self.process = psutil.Process()
        psutil.cpu_percent(interval=None)

        self.sessions = self.load_history()
        self.current_id = next(iter(self.sessions), None)

        if self.current_id is None:
            self.current_id = uuid.uuid4().hex
            self.sessions[self.current_id] = {
                "title": "New conversation",
                "messages": [],
            }

        self.build_ui()
        self.refresh_history()
        self.render_chat()

        self.protocol("WM_DELETE_WINDOW", self.close_app)
        self.after(80, self.process_events)
        self.after(1000, self.monitor_resources)

    # ---------- Persistent chat history ----------

    def load_history(self):
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return {}

            valid = {}
            for key, value in data.items():
                if not isinstance(value, dict):
                    continue

                messages = value.get("messages")
                if not isinstance(messages, list):
                    continue

                cleaned = [
                    item for item in messages
                    if isinstance(item, dict)
                    and item.get("role") in ("user", "assistant")
                    and isinstance(item.get("content"), str)
                ]

                valid[key] = {
                    "title": str(value.get("title", "Conversation")),
                    "messages": cleaned,
                }

            return valid
        except (OSError, ValueError):
            return {}

    def save_history(self):
        try:
            temporary = HISTORY_FILE.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(self.sessions, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary.replace(HISTORY_FILE)
        except OSError:
            pass

    # ---------- Interface ----------

    def build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        sidebar = ctk.CTkFrame(
            self, width=255, corner_radius=0, fg_color=PANEL
        )
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(4, weight=1)

        ctk.CTkLabel(
            sidebar,
            text="N",
            width=46,
            height=46,
            corner_radius=14,
            fg_color=ACCENT,
            font=ctk.CTkFont(size=25, weight="bold"),
        ).grid(row=0, column=0, sticky="w", padx=20, pady=(24, 8))

        ctk.CTkLabel(
            sidebar,
            text="NovaMind AI",
            font=ctk.CTkFont(size=24, weight="bold"),
        ).grid(row=1, column=0, sticky="w", padx=20)

        ctk.CTkLabel(
            sidebar,
            text="YOUR LOCAL CREATIVE WORKSPACE",
            font=ctk.CTkFont(size=10),
            text_color=MUTED,
        ).grid(row=2, column=0, sticky="w", padx=20, pady=(5, 20))

        self.new_button = ctk.CTkButton(
            sidebar,
            text="+  New conversation",
            height=42,
            fg_color=ACCENT,
            command=self.new_chat,
        )
        self.new_button.grid(
            row=3, column=0, sticky="ew", padx=16, pady=(0, 12)
        )

        self.history_panel = ctk.CTkScrollableFrame(
            sidebar, fg_color="transparent"
        )
        self.history_panel.grid(
            row=4, column=0, sticky="nsew", padx=10
        )

        ctk.CTkLabel(
            sidebar,
            text=(
                "Qwen 2.5 · One assistant\n"
                "Answer length adapts to your question.\n\n"
                "No API key. Local processing."
            ),
            text_color=MUTED,
            justify="left",
            anchor="w",
            wraplength=215,
        ).grid(row=5, column=0, sticky="ew", padx=20, pady=18)

        self.resources = ctk.CTkLabel(
            sidebar,
            text="Measuring resources...",
            text_color=MUTED,
            justify="left",cfvhbghvb
            anchor="w",
            font=ctk.CTkFont(size=11),
        )
        self.resources.grid(
            row=6, column=0, sticky="ew", padx=20, pady=(0, 20)
        )

        main = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            main,
            text="Imagine. Ask. Create.",
            font=ctk.CTkFont(size=26, weight="bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=24, pady=(22, 8))

        self.tabs = ctk.CTkTabview(
            main,
            fg_color=BG,
            segmented_button_selected_color=ACCENT,
        )
        self.tabs.grid(
            row=1, column=0, sticky="nsew", padx=18, pady=4
        )

        for name in ("Text", "Image", "Video"):
            self.tabs.add(name)

        self.build_chat_tab()

        self.media = {}
        self.build_media_tab("Image")
        self.build_media_tab("Video")

        footer = ctk.CTkFrame(main, fg_color=PANEL)
        footer.grid(
            row=2, column=0, sticky="ew", padx=22, pady=(8, 18)
        )
        footer.grid_columnconfigure(0, weight=1)

        self.progress = ctk.CTkProgressBar(
            footer, height=8, progress_color=ACCENT
        )
        self.progress.grid(
            row=0, column=0, columnspan=2,
            sticky="ew", padx=14, pady=(14, 8)
        )
        self.progress.set(0)

        self.status = ctk.CTkLabel(
            footer,
            text="Ready • Models download on first use",
            anchor="w",
            wraplength=650,
            text_color=MUTED,
        )
        self.status.grid(
            row=1, column=0, sticky="ew", padx=14, pady=(0, 12)
        )

        self.cancel_button = ctk.CTkButton(
            footer,
            text="Cancel",
            width=95,
            fg_color="#B94354",
            hover_color="#D05265",
            state="disabled",
            command=self.cancel_task,
        )
        self.cancel_button.grid(
            row=1, column=1, padx=14, pady=(0, 12)
        )

    def build_chat_tab(self):
        tab = self.tabs.tab("Text")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        self.chat_box = ctk.CTkTextbox(
            tab,
            fg_color=PANEL,
            corner_radius=16,
            wrap="word",
            font=ctk.CTkFont(family="Segoe UI", size=14),
        )
        self.chat_box.grid(
            row=0, column=0, sticky="nsew", pady=(8, 12)
        )

        # No per-tag font arguments: CTkTextbox forbids them.
        self.chat_box.tag_config("user", foreground="#ABA2FF")
        self.chat_box.tag_config("assistant", foreground="#80D8C2")
        self.chat_box.configure(state="disabled")

        composer = ctk.CTkFrame(tab, fg_color=PANEL)
        composer.grid(row=1, column=0, sticky="ew")
        composer.grid_columnconfigure(0, weight=1)

        self.chat_input = ctk.CTkTextbox(
            composer, height=85, fg_color=CARD, wrap="word"
        )
        self.chat_input.grid(
            row=0, column=0, sticky="ew", padx=12, pady=12
        )
        self.chat_input.bind("<Control-Return>", self.chat_shortcut)

        self.send_button = ctk.CTkButton(
            composer,
            text="Send",
            width=100,
            height=42,
            fg_color=ACCENT,
            command=self.start_chat,
        )
        self.send_button.grid(
            row=0, column=1, padx=(0, 12), pady=12
        )

    def build_media_tab(self, name):
        tab = self.tabs.tab(name)
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(5, weight=1)

        is_video = name == "Video"

        description = (
            "Choose animated image or real AnimateDiff motion. "
            "Real motion is experimental on 8 GB RAM."
            if is_video else
            "Stable Diffusion 1.5 • Local CPU • 512 × 512"
        )

        ctk.CTkLabel(
            tab,
            text=description,
            text_color=MUTED,
            anchor="w",
            wraplength=740,
        ).grid(row=0, column=0, sticky="ew", pady=(8, 10))

        backend = None
        if is_video:
            backend = ctk.CTkOptionMenu(
                tab,
                values=[
                    "Animated image (camera zoom)",
                    "Real motion (AnimateDiff)",
                ],
                width=290,
            )
            backend.set("Animated image (camera zoom)")
            backend.grid(row=1, column=0, sticky="w", pady=(0, 10))

        prompt = ctk.CTkTextbox(
            tab, height=85, fg_color=CARD, wrap="word"
        )
        prompt.grid(row=2, column=0, sticky="ew", pady=(0, 10))

        settings = ctk.CTkFrame(tab, fg_color=PANEL)
        settings.grid(row=3, column=0, sticky="ew")

        ctk.CTkLabel(
            settings, text="Steps"
        ).grid(row=0, column=0, padx=(12, 6), pady=12)

        steps = ctk.CTkOptionMenu(
            settings, values=["20", "25", "30", "40"], width=78
        )
        steps.set("30")
        steps.grid(row=0, column=1, padx=(0, 12))

        ctk.CTkLabel(
            settings, text="Guidance"
        ).grid(row=0, column=2, padx=(0, 6))

        guidance = ctk.CTkOptionMenu(
            settings,
            values=["6.0", "7.0", "7.5", "8.0", "8.5"],
            width=78,
        )
        guidance.set("7.5")
        guidance.grid(row=0, column=3, padx=(0, 12))

        duration = None
        if is_video:
            ctk.CTkLabel(
                settings, text="Zoom seconds"
            ).grid(row=0, column=4, padx=(0, 6))

            duration = ctk.CTkOptionMenu(
                settings, values=["2", "3", "4", "6"], width=70
            )
            duration.set("3")
            duration.grid(row=0, column=5, padx=(0, 12))

        button = ctk.CTkButton(
            tab,
            text="Generate video" if is_video else "Generate image",
            height=42,
            fg_color=ACCENT,
            command=lambda n=name: self.start_media(n),
        )
        button.grid(row=4, column=0, sticky="ew", pady=12)

        preview = ctk.CTkLabel(
            tab,
            text=(
                "Real motion: 8 generated frames, 256 × 256, 4 FPS.\n"
                "Animated image: a 512 × 512 still with camera zoom."
                if is_video else
                "Your generated image will appear here."
            ),
            fg_color=PANEL,
            text_color=MUTED,
            corner_radius=16,
        )
        preview.grid(row=5, column=0, sticky="nsew")

        ctk.CTkButton(
            tab,
            text="Open outputs folder",
            fg_color=CARD,
            command=lambda: self.open_path(OUTPUT_DIR),
        ).grid(row=6, column=0, sticky="e", pady=10)

        self.media[name] = {
            "prompt": prompt,
            "steps": steps,
            "guidance": guidance,
            "duration": duration,
            "backend": backend,
            "button": button,
            "preview": preview,
        }

    # ---------- Chat actions ----------

    def new_chat(self):
        if self.busy:
            return

        self.current_id = uuid.uuid4().hex
        self.sessions[self.current_id] = {
            "title": "New conversation",
            "messages": [],
        }
        self.save_history()
        self.refresh_history()
        self.render_chat()

    def select_chat(self, session_id):
        if self.busy:
            return

        self.current_id = session_id
        self.refresh_history()
        self.render_chat()

    def refresh_history(self):
        for child in self.history_panel.winfo_children():
            child.destroy()

        for session_id, session in reversed(list(self.sessions.items())):
            ctk.CTkButton(
                self.history_panel,
                text=session["title"][:27],
                anchor="w",
                height=38,
                fg_color=(
                    CARD if session_id == self.current_id
                    else "transparent"
                ),
                command=lambda key=session_id: self.select_chat(key),
            ).pack(fill="x", pady=3)

    def render_chat(self):
        self.chat_box.configure(state="normal")
        self.chat_box.delete("1.0", "end")

        messages = self.sessions[self.current_id]["messages"]
        if not messages:
            self.chat_box.insert(
                "end",
                "NovaMind\n\nAsk a question or describe an idea.\n"
                "Ctrl+Enter sends your message.\n\n",
                "assistant",
            )

        for item in messages:
            title = "You" if item["role"] == "user" else "NovaMind"
            self.chat_box.insert(
                "end", f"{title}\n", item["role"]
            )
            self.chat_box.insert("end", item["content"] + "\n\n")

        self.chat_box.configure(state="disabled")
        self.chat_box.see("end")

    def chat_shortcut(self, event):
        self.start_chat()
        return "break"

    def start_chat(self):
        if self.busy:
            return

        prompt = self.chat_input.get("1.0", "end").strip()
        if not prompt:
            return

        session_id = self.current_id
        session = self.sessions[session_id]
        session["messages"].append({
            "role": "user",
            "content": prompt,
        })

        if session["title"] == "New conversation":
            session["title"] = prompt.replace("\n", " ")[:40]

        history = [
            dict(item) for item in session["messages"][-12:]
        ]

        self.chat_input.delete("1.0", "end")
        self.render_chat()
        self.refresh_history()
        self.save_history()

        self.launch_task(
            lambda: self.chat_worker(session_id, history)
        )

    # ---------- Worker coordination ----------

    def launch_task(self, work):
        if self.busy:
            return

        self.busy = True
        self.cancel_event.clear()
        self.set_controls(False)

        self.progress.configure(mode="indeterminate")
        self.progress.start()
        self.status.configure(text="Preparing task • ETA unavailable")

        def runner():
            try:
                work()
            except Cancelled:
                self.events.put(("cancelled", None))
            except Exception as error:
                self.events.put(("error", str(error)))
            finally:
                self.events.put(("finished", None))

        threading.Thread(target=runner, daemon=True).start()

    def set_controls(self, enabled):
        state = "normal" if enabled else "disabled"
        self.send_button.configure(state=state)
        self.new_button.configure(state=state)

        for widgets in self.media.values():
            widgets["button"].configure(state=state)

        self.cancel_button.configure(
            state="disabled" if enabled else "normal"
        )

    def cancel_task(self):
        if not self.busy:
            return

        self.cancel_event.set()
        self.cancel_button.configure(state="disabled")
        self.status.configure(
            text="Cancellation requested • Waiting for the current operation..."
        )

    def check_cancelled(self):
        if self.cancel_event.is_set():
            raise Cancelled()

    def publish_status(self, text):
        self.events.put(("status", text))

    def publish_progress(self, value, text):
        self.events.put(("progress", (value, text)))

    # ---------- Model memory management ----------

    def release_models(self):
        self.model = None
        self.tokenizer = None
        self.pipe = None
        self.pipe_kind = None
        gc.collect()

    def prepare_chat_model(self):
        self.check_cancelled()

        if self.pipe is not None:
            self.publish_status("Releasing image/video model from RAM...")
            self.release_models()

        if self.model is None:
            self.publish_status(
                "Downloading/loading Qwen • ETA unavailable"
            )

            tokenizer = AutoTokenizer.from_pretrained(CHAT_MODEL)
            self.check_cancelled()

            model = AutoModelForCausalLM.from_pretrained(
                CHAT_MODEL,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
            ).to("cpu")
            model.eval()

            self.tokenizer = tokenizer
            self.model = model

        self.check_cancelled()

    def prepare_pipeline(self, kind):
        self.check_cancelled()

        if self.pipe is not None and self.pipe_kind == kind:
            return

        self.publish_status("Releasing previous model from RAM...")
        self.release_models()

        self.publish_status(
            f"Downloading/loading {kind} • ETA unavailable"
        )

        if kind == "AnimateDiff":
            adapter = MotionAdapter.from_pretrained(
                MOTION_MODEL,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
            )
            self.check_cancelled()

            pipeline = AnimateDiffPipeline.from_pretrained(
                IMAGE_MODEL,
                motion_adapter=adapter,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
            )

            pipeline.scheduler = DDIMScheduler.from_config(
                pipeline.scheduler.config,
                clip_sample=False,
                timestep_spacing="linspace",
                beta_schedule="linear",
                steps_offset=1,
            )

            pipeline.unet.enable_forward_chunking(
                chunk_size=1, dim=1
            )
            del adapter
        else:
            pipeline = StableDiffusionPipeline.from_pretrained(
                IMAGE_MODEL,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
            )

            pipeline.scheduler = (
                DPMSolverMultistepScheduler.from_config(
                    pipeline.scheduler.config
                )
            )

        pipeline.to("cpu")

        if hasattr(pipeline, "enable_attention_slicing"):
            pipeline.enable_attention_slicing("max")

        # Configure the VAE directly, avoiding removed pipeline methods.
        if hasattr(pipeline.vae, "enable_slicing"):
            pipeline.vae.enable_slicing()

        if hasattr(pipeline.vae, "enable_tiling"):
            pipeline.vae.enable_tiling()

        self.check_cancelled()

        self.pipe = pipeline
        self.pipe_kind = kind
        gc.collect()

    # ---------- Text generation ----------

    def chat_worker(self, session_id, history):
        self.prepare_chat_model()

        messages = [{
            "role": "system",
            "content": SYSTEM_PROMPT,
        }] + history

        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        previous_side = self.tokenizer.truncation_side
        try:
            self.tokenizer.truncation_side = "left"
            inputs = self.tokenizer(
                formatted,
                return_tensors="pt",
                truncation=True,
                max_length=3072,
            )
        finally:
            self.tokenizer.truncation_side = previous_side

        self.check_cancelled()
        self.publish_status(
            "Qwen is answering • Cancel is available • ETA unavailable"
        )

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=1.08,
                pad_token_id=self.tokenizer.eos_token_id,
                stopping_criteria=StoppingCriteriaList([
                    CancelText(self.cancel_event)
                ]),
            )

        self.check_cancelled()

        generated = output[0, inputs["input_ids"].shape[-1]:]
        response = self.tokenizer.decode(
            generated, skip_special_tokens=True
        ).strip()

        eos_ids = self.model.generation_config.eos_token_id
        if eos_ids is None:
            eos_ids = self.tokenizer.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        elif eos_ids is None:
            eos_ids = []

        ended_normally = (
            len(generated) > 0
            and int(generated[-1].item()) in eos_ids
        )

        if len(generated) >= MAX_NEW_TOKENS and not ended_normally:
            response += (
                "\n\n[Safety length limit reached. "
                "Ask me to continue if needed.]"
            )

        self.events.put((
            "chat",
            (session_id, response or "(No response generated.)"),
        ))

    # ---------- Image/video generation ----------

    def start_media(self, name):
        if self.busy:
            return

        widgets = self.media[name]
        prompt = widgets["prompt"].get("1.0", "end").strip()

        if not prompt:
            messagebox.showwarning(
                "Prompt required", "Describe a scene first."
            )
            return

        backend = (
            widgets["backend"].get()
            if widgets["backend"] else ""
        )
        real_motion = "Real motion" in backend

        if real_motion:
            accepted = messagebox.askyesno(
                "Experimental local video",
                "AnimateDiff may exhaust your 8 GB RAM and may be "
                "extremely slow.\n\n"
                "This test generates only 8 frames at 256 × 256.\n"
                "Motion and image quality are not guaranteed.\n\n"
                "Continue?",
            )
            if not accepted:
                return

        settings = {
            "name": name,
            "prompt": prompt,
            "steps": int(widgets["steps"].get()),
            "guidance": float(widgets["guidance"].get()),
            "duration": (
                int(widgets["duration"].get())
                if widgets["duration"] else 0
            ),
            "real_motion": real_motion,
        }

        self.launch_task(lambda: self.media_worker(settings))

    def step_callback(self, steps, share):
        start = time.monotonic()

        def callback(pipeline, step_index, timestep, callback_kwargs):
            self.check_cancelled()

            completed = step_index + 1
            elapsed = time.monotonic() - start
            remaining = elapsed / completed * (steps - completed)
            minutes, seconds = divmod(int(remaining), 60)

            self.publish_progress(
                share * completed / steps,
                f"Denoising {completed}/{steps} • "
                f"Stage ETA ≈ {minutes}m {seconds:02d}s "
                "(decoding/export extra)",
            )
            return callback_kwargs

        return callback

    def media_worker(self, settings):
        name = settings["name"]
        real_motion = settings["real_motion"]
        is_video = name == "Video"

        self.prepare_pipeline(
            "AnimateDiff" if real_motion else "Stable Diffusion"
        )
        self.check_cancelled()

        self.publish_status(
            "Starting generation • ETA appears after the first step"
        )

        arguments = {
            "prompt": settings["prompt"],
            "negative_prompt": DEFAULT_NEGATIVE,
            "num_inference_steps": settings["steps"],
            "guidance_scale": settings["guidance"],
            "callback_on_step_end": self.step_callback(
                settings["steps"], 0.85 if is_video else 0.95
            ),
        }

        if real_motion:
            arguments.update({
                "width": 256,
                "height": 256,
                "num_frames": 8,
                "decode_chunk_size": 1,
            })
        else:
            arguments.update({"width": 512, "height": 512})

        with torch.inference_mode():
            result = self.pipe(**arguments)

        self.check_cancelled()

        stamp = (
            time.strftime("%Y%m%d_%H%M%S")
            + "_" + uuid.uuid4().hex[:6]
        )

        if real_motion:
            generated_frames = result.frames[0]
            frames = [
                np.asarray(frame.convert("RGB"))
                for frame in generated_frames
            ]
            preview = generated_frames[0].convert("RGB")
            fps = 4
        else:
            flagged = getattr(result, "nsfw_content_detected", None)
            if flagged is not None and any(flagged):
                raise ValueError(
                    "The safety checker flagged this result. "
                    "Try another prompt."
                )

            preview = result.images[0].convert("RGB")
            image_path = OUTPUT_DIR / f"image_{stamp}.png"
            preview.save(image_path)

            if not is_video:
                self.events.put((
                    "image", (preview, str(image_path))
                ))
                return

            frames = self.create_zoom_frames(
                preview, settings["duration"]
            )
            fps = 12

        self.events.put(("preview", ("Video", preview)))

        prefix = "motion" if real_motion else "animated_still"
        video_path = OUTPUT_DIR / f"{prefix}_{stamp}.mp4"

        self.encode_video(frames, fps, video_path)
        self.check_cancelled()

        self.events.put((
            "video", (preview, str(video_path))
        ))

    def create_zoom_frames(self, image, duration):
        fps = 12
        count = duration * fps
        frames = []
        width, height = image.size

        for index in range(count):
            self.check_cancelled()

            fraction = index / max(count - 1, 1)
            zoom = 1.0 + fraction * 0.12

            crop_width = int(width / zoom)
            crop_height = int(height / zoom)
            left = (width - crop_width) // 2
            top = (height - crop_height) // 2

            frame = image.crop((
                left,
                top,
                left + crop_width,
                top + crop_height,
            )).resize(image.size, Image.Resampling.LANCZOS)

            frames.append(np.asarray(frame))

            self.publish_progress(
                0.85 + 0.10 * (index + 1) / count,
                f"Camera animation • Frame {index + 1}/{count}",
            )

        return frames

    def encode_video(self, frames, fps, path):
        self.check_cancelled()
        clip = None
        successful = False

        try:
            clip = ImageSequenceClip(frames, fps=fps)
            self.publish_progress(
                0.96, "Encoding MP4 • ETA unavailable"
            )

            clip.write_videofile(
                str(path),
                fps=fps,
                codec="libx264",
                audio=False,
                preset="ultrafast",
                threads=2,
                logger=EncodingLogger(
                    self.cancel_event, self.publish_progress
                ),
            )

            self.check_cancelled()
            successful = True
        finally:
            if clip is not None:
                clip.close()

            frames.clear()

            if not successful:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    # ---------- Main-thread UI updates ----------

    def process_events(self):
        if self.closed:
            return

        for _ in range(100):
            try:
                event, payload = self.events.get_nowait()
            except queue.Empty:
                break

            if event == "status":
                if not self.cancel_event.is_set():
                    self.status.configure(text=payload)

            elif event == "progress":
                if not self.cancel_event.is_set():
                    value, text = payload
                    self.progress.stop()
                    self.progress.configure(mode="determinate")
                    self.progress.set(value)
                    self.status.configure(text=text)

            elif event == "chat":
                session_id, response = payload
                self.sessions[session_id]["messages"].append({
                    "role": "assistant",
                    "content": response,
                })
                self.save_history()
                self.render_chat()
                self.complete("Answer ready.")

            elif event == "preview":
                name, image = payload
                self.show_preview(name, image)

            elif event == "image":
                image, path = payload
                self.show_preview("Image", image)
                self.complete(f"Saved • {Path(path).name}")

            elif event == "video":
                image, path = payload
                self.show_preview("Video", image)
                self.complete(f"Saved • {Path(path).name}")
                self.open_path(path)

            elif event == "cancelled":
                self.progress.stop()
                self.progress.configure(mode="determinate")
                self.status.configure(text="Task cancelled.")

            elif event == "error":
                self.progress.stop()
                self.progress.configure(mode="determinate")
                self.status.configure(text="Task failed.")

                messagebox.showerror(
                    "Generation failed",
                    payload
                    + "\n\nIf this mentions memory, close other apps "
                    "or avoid the experimental AnimateDiff option.",
                )

            elif event == "finished":
                self.busy = False
                self.progress.stop()
                self.progress.configure(mode="determinate")
                self.set_controls(True)

        self.after(80, self.process_events)

    def complete(self, text):
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.progress.set(1)
        self.status.configure(text=text)

    def show_preview(self, name, image):
        preview = image.copy()
        preview.thumbnail((380, 280), Image.Resampling.LANCZOS)

        photo = ctk.CTkImage(
            light_image=preview,
            dark_image=preview,
            size=preview.size,
        )

        label = self.media[name]["preview"]
        label.configure(image=photo, text="")
        label.image = photo

    def monitor_resources(self):
        if self.closed:
            return

        try:
            cpu = psutil.cpu_percent(interval=None)
            memory = psutil.virtual_memory()
            app_ram = self.process.memory_info().rss / (1024 ** 3)

            self.resources.configure(
                text=(
                    f"CPU       {cpu:.0f}%\n"
                    f"RAM       {memory.percent:.0f}% used\n"
                    f"Available {memory.available / (1024 ** 3):.1f} GB\n"
                    f"This app  {app_ram:.2f} GB"
                )
            )
        except psutil.Error:
            pass

        self.after(1000, self.monitor_resources)

    def open_path(self, path):
        try:
            path = str(Path(path).resolve())

            if os.name == "nt":
                os.startfile(path)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except OSError as error:
            messagebox.showerror("Cannot open file", str(error))

    def close_app(self):
        if self.busy:
            if not messagebox.askyesno(
                "Exit NovaMind?",
                "A task is running. Exit anyway?\n"
                "An unfinished video may not be playable.",
            ):
                return

        self.cancel_event.set()
        self.save_history()
        self.closed = True
        self.destroy()


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")

    torch.set_num_threads(
        max(1, min(4, (os.cpu_count() or 2) - 1))
    )

    app = NovaApp()
    app.mainloop()
