
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import queue
import time
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

# ScenePartner color palette.

WHITE = "#FFF9FC"
PINK = "#E8C7D6"
DARK = "#7A3F5B"
BG = "#F9EEF4"
TEXT = "#5B3146"
FIELD = "#FFFDFE"
BORDER = "#D8B7C7"
BUTTON = "#E4C3D1"
BUTTON_HOVER = "#D8AABD"
PROGRESS = "#D9AFC1"
ACCENT_DARK = "#7A3F5B"
ACCENT = "#E8C7D6" 
CARD = "#FFF9FC"
LIGHT = "#F2DDE6"


class ScenePartnerApp:

    def __init__(self, root):

        self.root = root
        style = ttk.Style()
        style.theme_use("clam") 
        style.configure(
            "Custom.TCombobox",
            fieldbackground=FIELD,
            background=FIELD,
            foreground=TEXT,
            bordercolor=BORDER,
            lightcolor=FIELD,
            darkcolor=FIELD,
            arrowcolor=ACCENT_DARK,
            padding=6
        )

        style.map(
            "Custom.TCombobox",
            fieldbackground=[("readonly", FIELD)],
            background=[("readonly", FIELD)],
            foreground=[("readonly", TEXT)]
        )

        style.configure(
            "Custom.Horizontal.TProgressbar",
            troughcolor="#F2DDE6",
            background=PROGRESS,
            bordercolor="#F2DDE6",
            lightcolor=PROGRESS,
            darkcolor=PROGRESS
)
        self.root.title("The Scene Partner")
        self.root.geometry("1000x820")
        self.root.minsize(820, 650)
        self.root.configure(bg=BG)

        self.events = queue.Queue()

        self.stop_event = threading.Event()
        self.next_event = threading.Event()
        self.repeat_event = threading.Event()

        self.running = False
        self.recognizer = None
        self.dialogue = []

        self.script_path = tk.StringVar(
            value=str(ROOT / "data/scriptexample.txt")
        )

        self.character = tk.StringVar()
        self.voice_mode = tk.StringVar(value="Expressive")
        self.detection_mode = tk.StringVar(value="Balanced")
        self.threshold = tk.DoubleVar(value=0.5)
        self.prep_time = tk.StringVar(value="5")

        self.status = tk.StringVar(
            value="Ready when you are."
        )

        self.progress = tk.DoubleVar(value=0)

        self.build_styles()
        self.build_interface()
        self.load_characters()

        self.root.after(50, self.process_events)


    def build_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")

        for name, fill, ink, hover, pressed in (
            ("Primary.TButton", "#713B55", "#FFFFFF", "#864866", "#603047"),
            ("Secondary.TButton", "#EBD1DF", "#713B55", "#E1BFD1", "#D8AABD"),
        ):
            style.configure(
                name, background=fill, foreground=ink,
                bordercolor=fill, lightcolor=fill, darkcolor=fill,
                focuscolor=fill, relief="flat", borderwidth=1,
                padding=(14, 12), font=("Helvetica", 13, "bold")
            )
            style.map(
                name,
                background=[("disabled", "#F0E2EA"), ("pressed", pressed), ("active", hover)],
                foreground=[("disabled", "#927786"), ("!disabled", ink)],
                bordercolor=[("disabled", "#F0E2EA"), ("pressed", pressed), ("active", hover), ("!disabled", fill)],
                lightcolor=[("!disabled", fill)],
                darkcolor=[("!disabled", fill)],
                relief=[("pressed", "flat"), ("!pressed", "flat")]
            )

        style.configure(
            "Vertical.TScrollbar", background="#D8B7C7",
            troughcolor="#F5E5ED", bordercolor="#F5E5ED",
            lightcolor="#D8B7C7", darkcolor="#D8B7C7",
            arrowcolor=DARK, arrowsize=12, relief="flat"
        )
        style.map("Vertical.TScrollbar", background=[("pressed", "#BC8DA5"), ("active", "#C9A1B5")])
        style.configure("Custom.Horizontal.TProgressbar", background="#A45F80", troughcolor=LIGHT, bordercolor=LIGHT, lightcolor="#A45F80", darkcolor="#A45F80")
        self.root.option_add("*TCombobox*Listbox.background", FIELD)
        self.root.option_add("*TCombobox*Listbox.foreground", DARK)
        self.root.option_add("*TCombobox*Listbox.selectBackground", PINK)
        self.root.option_add("*TCombobox*Listbox.selectForeground", DARK)

    def button(self, parent, text, command, primary=True):
        return ttk.Button(
            parent, text=text, command=command,
            style="Primary.TButton" if primary else "Secondary.TButton"
        )


    def label(self, parent, text, size=11, bold=False):

        return tk.Label(
            parent,
            text=text,
            bg=parent.cget("bg"),
            fg=DARK,
            font=(
                "Helvetica",
                size,
                "bold" if bold else "normal"
            ),
            anchor="w"
        )


    def card(self, parent, title):

        frame = tk.Frame(
            parent,
            bg=CARD,
            highlightthickness=1,
            highlightbackground="#EAD7E0",
            padx=18,
            pady=14
        )

        frame.pack(
            fill="x",
            pady=(0, 12)
        )

        self.label(
            frame,
            title,
            size=15,
            bold=True
        ).pack(
            anchor="w",
            pady=(0, 10)
        )

        return frame


    def build_interface(self):

        header = tk.Frame(
            self.root,
            bg=BG,
            padx=28,
            pady=18
        )

        header.pack(fill="x")

        self.label(
            header,
            "The Scene Partner",
            size=30,
            bold=True
        ).pack(anchor="w")

        body = tk.Frame(self.root, bg=BG)

        body.pack(
            fill="both",
            expand=True,
            padx=25,
            pady=(0, 20)
        )

        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        # Scrollable settings panel.

        left_container = tk.Frame(body, bg=BG)

        left_container.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 12)
        )

        canvas = tk.Canvas(
            left_container,
            bg=BG,
            highlightthickness=0
        )

        scrollbar = ttk.Scrollbar(
            left_container,
            orient="vertical",
            command=canvas.yview
        )

        canvas.configure(
            yscrollcommand=scrollbar.set
        )

        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        left = tk.Frame(canvas, bg=BG)

        window = canvas.create_window(
            (0, 0),
            window=left,
            anchor="nw"
        )

        left.bind(
            "<Configure>",
            lambda event: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(
                window,
                width=event.width
            )
        )

        right = tk.Frame(body, bg=BG)

        right.grid(
            row=0,
            column=1,
            sticky="nsew"
        )

        # SCRIPT SETTINGS

        script_card = self.card(
            left,
            "01. Your script"
        )

        self.script_label = self.label(
            script_card,
            "scriptexample.txt"
        )

        self.script_label.pack(
            anchor="w",
            pady=(0, 8)
        )

        self.button(
            script_card,
            "Choose script (.txt)",
            self.choose_script,
            primary=False
        ).pack(fill="x")

        self.label(
            script_card,
            "Your character",
            bold=True
        ).pack(
            anchor="w",
            pady=(12, 5)
        )

        self.character_box = ttk.Combobox(
            script_card,
            textvariable=self.character,
            state="readonly",
            style="Custom.TCombobox"
        )

        self.character_box.pack(fill="x")

        # VOICE SETTINGS

        voice_card = self.card(
            left,
            "02. Cast your scene partner"
        )

        self.label(
            voice_card,
            "Voice generation mode",
            bold=True
        ).pack(anchor="w")

        ttk.Combobox(
            voice_card,
            textvariable=self.voice_mode,
            values=[
                "Expressive",
                "Consistent",
                "Lightweight"
            ],
            state="readonly",
            style="Custom.TCombobox"
        ).pack(fill="x", pady=5)

        self.label(
            voice_card,
            "Voice description",
            bold=True
        ).pack(anchor="w", pady=(8, 4))

        self.description = tk.Text(
            voice_card,
            height=3,
            wrap="word",
            bg=FIELD,
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor="#A45F80",
            borderwidth=0,
            fg=DARK,
            insertbackground=DARK,
            font=("Helvetica", 12),
            relief="flat",
            padx=8,
            pady=8
        )

        self.description.pack(fill="x")

        self.description.insert(
            "1.0",
            "A British male actor in his early twenties "
            "with a youthful, grounded speaking voice."
        )

        self.label(
            voice_card,
            "Acting direction",
            bold=True
        ).pack(anchor="w", pady=(10, 4))

        self.direction = tk.Text(
            voice_card,
            height=5,
            wrap="word",
            bg=FIELD,
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor="#A45F80",
            borderwidth=0,
            fg=DARK,
            insertbackground=DARK,
            font=("Helvetica", 12),
            relief="flat",
            padx=8,
            pady=8
        )

        self.direction.pack(fill="x")

        self.direction.insert(
            "1.0",
            "You are confessing your feelings to your closest "
            "friend. You are nervous, frustrated and afraid of "
            "rejection. Fight to be understood. Speak at a "
            "slightly faster, natural conversational pace, with "
            "a sense of urgency. Keep the dialogue moving "
            "without rushing or sacrificing clarity. Avoid "
            "unnecessarily long pauses between sentences. "
            "Clear, supported vocal projection. Emotionally "
            "honest and spontaneous. Not seductive, not "
            "whispering, not overly breathy."
        )

        # REHEARSAL SETTINGS

        settings = self.card(
            left,
            "03. Reading settings"
        )

        self.label(
            settings,
            "Cue detection mode",
            bold=True
        ).pack(anchor="w")

        ttk.Combobox(
            settings,
            textvariable=self.detection_mode,
            values=[
                "Balanced",
                "Responsive",
                "Classic"
            ],
            state="readonly",
            style="Custom.TCombobox"
        ).pack(fill="x", pady=5)

        self.label(
            settings,
            "Response threshold",
            bold=True
        ).pack(anchor="w", pady=(8, 0))

        tk.Scale(
            settings,
            variable=self.threshold,
            from_=0.1,
            to=0.9,
            resolution=0.05,
            orient="horizontal",
            bg=WHITE,
            fg=DARK,
            troughcolor=PINK,
            highlightthickness=0
        ).pack(fill="x")

        self.label(
            settings,
            "Lower = more responsive"
        ).pack(anchor="w")

        self.label(
            settings,
            "Preparation time (seconds)",
            bold=True
        ).pack(anchor="w", pady=(10, 4))

        ttk.Combobox(
            settings,
            textvariable=self.prep_time,
            values=["0", "5", "10", "15", "30", "60"],
            state="readonly",
            style="Custom.TCombobox"
        ).pack(fill="x")

        self.start_button = self.button(
            left,
            "Prepare & start reading",
            self.start_rehearsal
        )

        self.start_button.pack(
            fill="x",
            pady=(0, 15)
        )

        # LIVE REHEARSAL PANEL

        live = self.card(
            right,
            "Scene Readings"
        )

        self.progress_label = self.label(
            live,
            "No reading in progress"
        )

        self.progress_label.pack(anchor="w")

        ttk.Progressbar(
            live,
            variable=self.progress,
            maximum=100,
            style="Custom.Horizontal.TProgressbar",
        ).pack(fill="x", pady=10)

        tk.Label(
            live,
            textvariable=self.status,
            bg=LIGHT,
            fg=DARK,
            font=("Helvetica", 13, "bold"),
            wraplength=340,
            pady=12
        ).pack(fill="x")

        self.label(
            live,
            "SCENE PARTNER",
            bold=True
        ).pack(anchor="w", pady=(15, 5))

        self.partner_line = tk.Label(
            live,
            text="Your scene partner's dialogue appears here.",
            bg=WHITE,
            fg=DARK,
            font=("Helvetica", 15),
            wraplength=340,
            justify="left",
            anchor="nw"
        )

        self.partner_line.pack(fill="x")

        self.label(
            live,
            "YOUR LINE",
            bold=True
        ).pack(anchor="w", pady=(18, 5))

        self.actor_line = tk.Label(
            live,
            text="Your dialogue appears here.",
            bg=LIGHT,
            fg=DARK,
            font=("Helvetica", 16, "bold"),
            wraplength=340,
            justify="left",
            anchor="nw",
            padx=12,
            pady=12
        )

        self.actor_line.pack(fill="x")

        controls = tk.Frame(live, bg=WHITE)

        controls.pack(fill="x", pady=(15, 0))

        self.button(
            controls,
            "Repeat cue",
            self.request_repeat,
            primary=False
        ).pack(side="left", expand=True, fill="x", padx=(0, 4))

        self.button(
            controls,
            "Next cue",
            self.request_next
        ).pack(side="left", expand=True, fill="x", padx=(4, 0))

        self.button(
            live,
            "End reading",
            self.request_stop,
            primary=False
        ).pack(fill="x", pady=(8, 0))

        # LIVE TRANSCRIPT

        transcript_card = tk.Frame(
            right,
            bg=WHITE,
            padx=18,
            pady=14
        )

        transcript_card.pack(
            fill="both",
            expand=True
        )

        self.label(
            transcript_card,
            "Reading activity",
            size=15,
            bold=True
        ).pack(anchor="w", pady=(0, 8))

        self.transcript = tk.Text(
            transcript_card,
            bg=FIELD,
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor="#A45F80",
            borderwidth=0,
            fg=DARK,
            font=("Helvetica", 11),
            relief="flat",
            wrap="word",
            padx=10,
            pady=10,
            height=10,
            state="disabled"
        )

        self.transcript.pack(
            fill="both",
            expand=True
        )


    def choose_script(self):

        if self.running:
            return

        path = filedialog.askopenfilename(
            filetypes=[("Text scripts", "*.txt")]
        )

        if path:

            self.script_path.set(path)
            self.load_characters()


    def load_characters(self):

        try:

            from scriptreader import (
                load_script,
                get_characters
            )

            self.dialogue = load_script(
                self.script_path.get()
            )

            characters = get_characters(self.dialogue)

            if not characters:
                raise ValueError("No dialogue found in script.")

            self.character_box["values"] = characters

            if "JO" in characters:
                self.character.set("JO")
            else:
                self.character.set(characters[0])

            self.script_label.configure(
                text=(
                    Path(self.script_path.get()).name
                    + f" | {len(self.dialogue)} lines"
                )
            )

        except Exception as error:

            self.dialogue = []

            messagebox.showerror(
                "Script error",
                str(error)
            )


    def emit(self, kind, value):

        self.events.put((kind, value))


    def add_log(self, text):

        self.transcript.configure(state="normal")

        self.transcript.insert(
            "end",
            str(text) + "\n"
        )

        self.transcript.see("end")

        self.transcript.configure(state="disabled")


    def process_events(self):

        while True:

            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break

            if kind == "status":

                self.status.set(value)

            elif kind == "partner":

                self.partner_line.configure(text=value)

            elif kind == "actor":

                self.actor_line.configure(text=value)

            elif kind == "progress":

                index, total = value

                self.progress.set(index / total * 100)

                self.progress_label.configure(
                    text=f"Line {index} of {total}"
                )

            elif kind == "log":

                self.add_log(value)

            elif kind == "error":

                self.status.set("Something went wrong.")

                self.add_log(value)

                messagebox.showerror(
                    "Reading error",
                    value
                )

            elif kind == "finished":

                self.running = False

                self.start_button.configure(
                    state="normal"
                )

        self.root.after(50, self.process_events)


    def request_next(self):

        if self.running:

            self.next_event.set()
            self.status.set("Next cue requested...")


    def request_repeat(self):

        if self.running:

            self.repeat_event.set()
            self.status.set("Repeat cue requested...")


    def request_stop(self):

        if self.running:

            self.stop_event.set()
            self.status.set("Ending reading...")


    def start_rehearsal(self):

        if self.running:
            return

        if not self.dialogue:

            messagebox.showerror(
                "No script",
                "Please load a valid script first."
            )

            return

        # Read all Tkinter variables on the main thread.

        settings = {
            "dialogue": list(self.dialogue),
            "character": self.character.get(),
            "voice_mode": self.voice_mode.get(),
            "detection_mode": self.detection_mode.get().lower(),
            "threshold": self.threshold.get(),
            "prep_time": int(self.prep_time.get()),
            "description": self.description.get(
                "1.0", "end-1c"
            ).strip(),
            "direction": self.direction.get(
                "1.0", "end-1c"
            ).strip()
        }

        self.running = True

        self.stop_event.clear()
        self.next_event.clear()
        self.repeat_event.clear()

        self.progress.set(0)

        self.start_button.configure(state="disabled")

        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.configure(state="disabled")

        self.partner_line.configure(text="")
        self.actor_line.configure(text="")

        self.status.set("Initializing your scene partner...")

        threading.Thread(
            target=self.run_rehearsal,
            args=(settings,),
            daemon=True
        ).start()


    def clean_dialogue(self, text):

        return re.sub(
            r"^\[pause=\d+(?:\.\d+)?\]\s*",
            "",
            text
        )


    def run_rehearsal(self, settings):

        try:

            self.rehearsal_worker(settings)

        except Exception as error:

            import traceback

            traceback.print_exc()

            self.emit("error", str(error))

        finally:

            self.emit("finished", None)



    def review_audio(
        self, dialogue, prepared_audio,
        generator, direction, references, voice_mode
    ):
        import queue
        import subprocess

        requests = queue.Queue()
        indices = list(prepared_audio)

        if not indices:
            return True

        protected = {
            str(ref["audio"])
            for ref in references.values()
        }

        def open_window():

            window = tk.Toplevel(self.root)
            window.title("Review scene partner audio")
            window.geometry("780x480")
            window.configure(bg=WHITE)

            window.transient(self.root)
            window.grab_set()

            tk.Label(
                window,
                text="Review scene partner audio",
                font=("Helvetica", 22, "bold"),
                bg=WHITE,
                fg=DARK
            ).pack(pady=(20, 8))

            tk.Label(
                window,
                text="Select a line to preview or regenerate.",
                bg=WHITE,
                fg=DARK
            ).pack(pady=(0, 12))

            frame = tk.Frame(window, bg=WHITE)
            frame.pack(
                fill="both", expand=True,
                padx=20, pady=10
            )

            scrollbar = ttk.Scrollbar(frame, orient="vertical")
            scrollbar.pack(side="right", fill="y")

            lines = tk.Listbox(
                frame,
                font=("Helvetica", 13),
                bg=FIELD,
                highlightthickness=1,
                highlightbackground=BORDER,
                highlightcolor="#A45F80",
                borderwidth=0,
                selectbackground=PINK,
                selectforeground=DARK,
                fg=DARK,
                selectmode="single",
                exportselection=False,
                yscrollcommand=scrollbar.set
            )

            lines.pack(fill="both", expand=True)
            scrollbar.configure(command=lines.yview)

            for index in indices:
                line = dialogue[index]
                text = self.clean_dialogue(line["text"])
                lines.insert(
                    "end",
                    f'{index + 1}. {line["character"]}: {text}'
                )

            lines.selection_set(0)

            status = tk.StringVar(
                value="Audio ready."
            )

            tk.Label(
                window,
                textvariable=status,
                bg=WHITE,
                fg=DARK
            ).pack(pady=8)

            controls = tk.Frame(window, bg=WHITE)
            controls.pack(fill="x", padx=20, pady=10)

            buttons = []

            def set_busy(busy):
                for button in buttons:
                    button.configure(
                        state="disabled" if busy else "normal"
                    )

            def finished(message):
                if window.winfo_exists():
                    status.set(message)
                    set_busy(False)

            def submit(action):

                selection = lines.curselection()

                if not selection:
                    status.set("Select a line first.")
                    return

                index = indices[selection[0]]
                path = str(prepared_audio[index])

                if action == "regenerate":

                    if path in protected:
                        status.set(
                            "This line is the voice reference "
                            "for Consistent mode."
                        )
                        return

                    copies = sum(
                        str(p) == path
                        for p in prepared_audio.values()
                    )

                    if copies > 1:
                        status.set(
                            "Identical lines share this audio. "
                            "Regeneration is disabled."
                        )
                        return

                set_busy(True)

                status.set(
                    "Playing audio..."
                    if action == "preview"
                    else "Regenerating selected line..."
                )

                requests.put(
                    (action, index, finished)
                )

            def proceed():
                requests.put(("continue", None, None))
                window.destroy()

            def cancel():
                if str(start_button["state"]) == "disabled":
                    return
                requests.put(("cancel", None, None))
                window.destroy()

            preview_button = self.button(
                controls,
                "Preview",
                lambda: submit("preview"), primary=False
            )

            preview_button.pack(
                side="left", padx=4
            )

            regenerate_button = self.button(
                controls,
                "Regenerate",
                lambda: submit("regenerate"), primary=False
            )

            regenerate_button.pack(
                side="left", padx=4
            )

            start_button = self.button(
                controls,
                "Start reading",
                proceed
            )

            start_button.pack(
                side="right", padx=4
            )

            buttons.extend([
                preview_button,
                regenerate_button,
                start_button
            ])

            window.protocol(
                "WM_DELETE_WINDOW", cancel
            )

            def check_stop():
                if not window.winfo_exists():
                    return
                if self.stop_event.is_set():
                    window.destroy()
                    return
                window.after(200, check_stop)

            check_stop()

        self.root.after(0, open_window)

        while not self.stop_event.is_set():

            try:
                action, index, finished = requests.get(
                    timeout=0.2
                )
            except queue.Empty:
                continue

            if action == "continue":
                return True

            if action == "cancel":
                return False

            try:

                if action == "preview":

                    subprocess.run(
                        [
                            "afplay",
                            str(prepared_audio[index])
                        ],
                        check=True
                    )

                    message = "Preview complete."

                elif action == "regenerate":

                    line = dialogue[index]
                    text = self.clean_dialogue(
                        line["text"]
                    )

                    kwargs = {}

                    if voice_mode == "Consistent":
                        ref = references[
                            line["character"]
                        ]

                        kwargs = {
                            "ref_audio": ref["audio"],
                            "ref_text": ref["text"]
                        }

                    prepared_audio[index] = (
                        generator.generate(
                            text,
                            direction,
                            force=True,
                            **kwargs
                        )
                    )

                    message = (
                        f"Line {index + 1} regenerated. "
                        "Preview it to hear the new version."
                    )

            except Exception as error:
                message = f"Audio error: {error}"

            self.root.after(
                0,
                finished,
                message
            )

        return False


    def rehearsal_worker(self, settings):

        dialogue = settings["dialogue"]
        user_character = settings["character"]
        voice_mode = settings["voice_mode"]

        prepared_audio = {}
        references = {}

        direction = (
            settings["description"] + ". " +
            settings["direction"] + ". " +
            "Natural conversational speech. "
            "Speak clearly with believable emotion. "
            "Avoid robotic or exaggerated delivery."
        )

        self.emit(
            "status",
            "Preparing scene partner dialogue..."
        )

        if voice_mode == "Lightweight":

            from voicegeneration import VoiceGenerator

            generator = VoiceGenerator()

        else:

            from qwenvoice import QwenVoiceGenerator

            generator = QwenVoiceGenerator()

        preparation_start = time.perf_counter()

        ai_count = sum(
            line["character"] != user_character
            for line in dialogue
        )

        prepared_count = 0

        # Generate audio before starting live listening.

        for index, line in enumerate(dialogue):

            if self.stop_event.is_set():

                self.emit("status", "Preparation cancelled.")
                return

            character = line["character"]

            if character == user_character:
                continue

            text = self.clean_dialogue(line["text"])

            self.emit(
                "status",
                f"Preparing dialogue {prepared_count + 1} "
                f"of {ai_count}..."
            )

            if voice_mode == "Expressive":

                # Independently direct each line for the
                # most natural expressive delivery.

                audio_path = generator.generate(
                    text,
                    direction
                )

            elif voice_mode == "Consistent":

                if character not in references:

                    audio_path = generator.generate(
                        text,
                        direction
                    )

                    references[character] = {
                        "audio": audio_path,
                        "text": text
                    }

                else:

                    reference = references[character]

                    audio_path = generator.generate(
                        text,
                        direction,
                        ref_audio=reference["audio"],
                        ref_text=reference["text"]
                    )

            else:

                audio_path = generator.generate(
                    text,
                    voice="af_heart",
                    language="en-us"
                )

            prepared_audio[index] = audio_path

            prepared_count += 1

            self.emit(
                "log",
                f"Prepared {character}: {text}"
            )

        preparation_time = (
            time.perf_counter() - preparation_start
        )

        self.emit(
            "log",
            f"Audio preparation: {preparation_time:.2f}s"
        )

        if self.stop_event.is_set():

            self.emit("status", "Reading cancelled.")
            return

        if voice_mode != "Lightweight":

            self.emit(
                "status",
                "Review your scene partner audio..."
            )

            approved = self.review_audio(
                dialogue,
                prepared_audio,
                generator,
                direction,
                references,
                voice_mode
            )

            if not approved:
                self.emit("status", "Reading cancelled.")
                return

        # Delay heavyweight imports until audio is ready.

        self.emit("status", "Loading listening models...")

        from speechrecognition import SpeechRecognizer
        from cuedetector import LiveCueDetector

        detector = LiveCueDetector(
            mode=settings["detection_mode"],
            threshold=settings["threshold"]
        )

        # Reuse speech models between rehearsals.

        if self.recognizer is None:

            self.recognizer = SpeechRecognizer()

        recognizer = self.recognizer

        # Warm up the trained classifier.

        for _ in range(5):

            detector.predict(
                "I thought you would understand.",
                "I thought you would understand."
            )

        self.emit(
            "log",
            "Listening models ready."
        )

        # Preparation countdown.

        for remaining in range(
            settings["prep_time"], 0, -1
        ):

            self.emit(
                "status",
                f"Starting in {remaining}..."
            )

            if self.stop_event.wait(1):

                self.emit("status", "Reading cancelled.")
                return

        recognized = 0
        manual_cues = 0
        attempts = 0
        inference_times = []

        scene_start = time.perf_counter()

        previous_audio = None

        # LIVE REHEARSAL

        for index, line in enumerate(dialogue):

            if self.stop_event.is_set():
                break

            self.next_event.clear()
            self.repeat_event.clear()

            character = line["character"]
            raw_text = line["text"]

            text = self.clean_dialogue(raw_text)

            self.emit(
                "progress",
                (index + 1, len(dialogue))
            )

            if character != user_character:

                self.emit(
                    "partner",
                    f"{character}: {text}"
                )

                self.emit("actor", "")

                self.emit(
                    "status",
                    f"{character} is speaking..."
                )

                pause = re.match(
                    r"^\[pause=(\d+(?:\.\d+)?)\]\s*",
                    raw_text
                )

                if pause:

                    if self.stop_event.wait(
                        float(pause.group(1))
                    ):
                        break

                print(f"playing line{index+1}:{text}")
                print(f"audio file:{prepared_audio[index]}")
                generator.play(
                    prepared_audio[index]
                )

                previous_audio = prepared_audio[index]

                continue

            # Human actor's dialogue.

            self.emit(
                "actor",
                f"{character}: {text}"
            )

            accumulated = ""

            while not self.stop_event.is_set():

                if self.next_event.is_set():

                    self.next_event.clear()

                    manual_cues += 1

                    self.emit(
                        "log",
                        "Cue advanced manually."
                    )

                    break

                if self.repeat_event.is_set():

                    self.repeat_event.clear()

                    accumulated = ""

                    if previous_audio:

                        self.emit(
                            "status",
                            "Repeating previous cue..."
                        )

                        generator.play(previous_audio)

                self.emit(
                    "status",
                    "Listening to you..."
                )

                audio = recognizer.record_with_silero(
                    wait_timeout=1
                )

                if self.stop_event.is_set():

                    break

                if (
                    self.next_event.is_set()
                    or self.repeat_event.is_set()
                ):

                    continue

                if len(audio) == 0:
                    continue

                self.emit(
                    "status",
                    "Understanding your dialogue..."
                )

                spoken = recognizer.transcribe(audio)

                if not spoken.strip():
                    continue

                if not any(
                    c.isalnum() for c in spoken
                ):
                    continue

                duration = len(audio) / 16000

                if len(spoken.split()) > max(
                    5, duration * 7
                ):

                    self.emit(
                        "log",
                        "Implausible transcription discarded."
                    )

                    continue

                accumulated = (
                    accumulated + " " + spoken
                ).strip()

                max_words = max(
                    15,
                    len(text.split()) * 3
                )

                accumulated = " ".join(
                    accumulated.split()[-max_words:]
                )

                attempts += 1

                start = time.perf_counter()

                respond, probability = detector.predict(
                    text,
                    accumulated
                )

                if not respond:

                    latest_respond, latest_probability = (
                        detector.predict(text, spoken)
                    )

                    if latest_respond:

                        respond = True
                        probability = latest_probability

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                inference_times.append(elapsed)

                self.emit(
                    "log",
                    f"You said: {spoken}"
                )

                if probability is not None:

                    self.emit(
                        "log",
                        f"Cue score: {probability:.1%}"
                    )

                if self.stop_event.is_set():
                    break

                if (
                    self.next_event.is_set()
                    or self.repeat_event.is_set()
                ):
                    continue

                if respond:

                    recognized += 1

                    self.emit(
                        "log",
                        f"Cue recognized ({elapsed:.2f} ms)"
                    )

                    break

                self.emit(
                    "status",
                    "Waiting for your ending cue..."
                )

        # READING SUMMARY

        duration = time.perf_counter() - scene_start

        if self.stop_event.is_set():

            self.emit(
                "status",
                "Reading ended."
            )

        else:

            self.emit(
                "status",
                "Scene complete! Beautiful work."
            )

        self.emit("log", "\nREADING SUMMARY")

        self.emit(
            "log",
            f"Automatically recognized cues: {recognized}"
        )

        self.emit(
            "log",
            f"Manual cues: {manual_cues}"
        )

        self.emit(
            "log",
            f"Total cue evaluations: {attempts}"
        )

        self.emit(
            "log",
            f"Scene duration: {duration:.2f}s"
        )

        if inference_times:

            mean = (
                sum(inference_times)
                / len(inference_times)
            )

            self.emit(
                "log",
                f"Mean cue processing: {mean:.3f} ms"
            )

            self.emit(
                "log",
                f"Maximum cue processing: "
                f"{max(inference_times):.3f} ms"
            )


if __name__ == "__main__":

    root = tk.Tk()

    app = ScenePartnerApp(root)

    root.mainloop()