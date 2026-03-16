import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np


class ForgingAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Analizator Odkuwek 2D - Trzy widoki")
        self.root.geometry("1400x900")

        self.root.minsize(1000, 700)

        self.top_view_image_pil = None  # Widok od góry
        self.side_view_image_pil = None  # Widok z boku (pierwszy)
        self.side_view_R_image_pil = None  # Widok z boku (drugi - "r")
        self.top_view_image_np = None
        self.side_view_image_np = None
        self.side_view_R_image_np = None

        self.top_view_processed = None
        self.side_view_processed = None
        self.side_view_R_processed = None

        self.width_mm = tk.StringVar(value="--")
        self.height_mm = tk.StringVar(value="--")
        self.thickness_mm = tk.StringVar(value="--")
        self.curvature_radius = tk.StringVar(value="--")
        self.side_view_R_thickness = tk.StringVar(value="--")
        self.side_view_R_curvature = tk.StringVar(value="--")
        self.length_mm = tk.StringVar(value="--")
        self.r_out_mm = tk.StringVar(value="--")
        self.r_in_mm = tk.StringVar(value="--")

        self.R_inner = 0
        self.R_outer = 0

        self.image_refs = {
            'original_top': None,
            'original_side': None,
            'original_side_R': None,
            'processed_top': None,
            'processed_side': None,
            'processed_side_R': None
        }

        self.original_images = {
            'original_top': None,
            'original_side': None,
            'original_side_R': None,
            'processed_top': None,
            'processed_side': None,
            'processed_side_R': None
        }

        self.create_gui()
        self.bind_resize_events()

    def create_gui(self):
        self.main_frame = ttk.Frame(self.root, padding=20)
        self.main_frame.pack(expand=True, fill="both")

        upload_frame = ttk.LabelFrame(self.main_frame, text="Wczytaj obrazy odkuwki", padding=15)
        upload_frame.pack(fill="x", pady=(0, 15))

        ttk.Button(upload_frame, text="Wczytaj widok od góry",
                   command=lambda: self.load_image("top")).pack(side="left", padx=10)
        ttk.Button(upload_frame, text="Wczytaj widok z boku",
                   command=lambda: self.load_image("side")).pack(side="left", padx=10)
        ttk.Button(upload_frame, text="Wczytaj widok z boku (r)",
                   command=lambda: self.load_image("side_R")).pack(side="left", padx=10)

        self.images_frame = ttk.LabelFrame(self.main_frame, text="Wizualizacja", padding=15)
        self.images_frame.pack(fill="both", expand=True, pady=(0, 15))

        self.images_frame.grid_columnconfigure(0, weight=1, uniform="image_col")
        self.images_frame.grid_columnconfigure(1, weight=1, uniform="image_col")
        self.images_frame.grid_columnconfigure(2, weight=1, uniform="image_col")
        self.images_frame.grid_rowconfigure(0, weight=1, uniform="image_row")
        self.images_frame.grid_rowconfigure(1, weight=1, uniform="image_row")

        self.original_top_frame = ttk.Frame(self.images_frame, relief="solid", borderwidth=1)
        self.original_top_frame.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        self.original_top_frame.grid_propagate(False)

        self.original_top_label = ttk.Label(self.original_top_frame, text="Widok od góry\n(oryginalny)",
                                            font=('Arial', 10), anchor="center")
        self.original_top_label.pack(expand=True, fill="both")

        self.original_side_frame = ttk.Frame(self.images_frame, relief="solid", borderwidth=1)
        self.original_side_frame.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        self.original_side_frame.grid_propagate(False)

        self.original_side_label = ttk.Label(self.original_side_frame, text="Widok z boku\n(oryginalny)",
                                             font=('Arial', 10), anchor="center")
        self.original_side_label.pack(expand=True, fill="both")

        self.original_side_R_frame = ttk.Frame(self.images_frame, relief="solid", borderwidth=1)
        self.original_side_R_frame.grid(row=0, column=2, padx=5, pady=5, sticky="nsew")
        self.original_side_R_frame.grid_propagate(False)

        self.original_side_R_label = ttk.Label(self.original_side_R_frame, text="Widok z boku (r)\n(oryginalny)",
                                               font=('Arial', 10), anchor="center")
        self.original_side_R_label.pack(expand=True, fill="both")

        self.processed_top_frame = ttk.Frame(self.images_frame, relief="solid", borderwidth=1)
        self.processed_top_frame.grid(row=1, column=0, padx=5, pady=5, sticky="nsew")
        self.processed_top_frame.grid_propagate(False)

        self.processed_top_label = ttk.Label(self.processed_top_frame, text="Widok od góry\n(zwymiarowany)",
                                             font=('Arial', 10), anchor="center")
        self.processed_top_label.pack(expand=True, fill="both")

        self.processed_side_frame = ttk.Frame(self.images_frame, relief="solid", borderwidth=1)
        self.processed_side_frame.grid(row=1, column=1, padx=5, pady=5, sticky="nsew")
        self.processed_side_frame.grid_propagate(False)

        self.processed_side_label = ttk.Label(self.processed_side_frame, text="Widok z boku\n(analiza od góry)",
                                              font=('Arial', 10), anchor="center")
        self.processed_side_label.pack(expand=True, fill="both")

        self.processed_side_R_frame = ttk.Frame(self.images_frame, relief="solid", borderwidth=1)
        self.processed_side_R_frame.grid(row=1, column=2, padx=5, pady=5, sticky="nsew")
        self.processed_side_R_frame.grid_propagate(False)

        self.processed_side_R_label = ttk.Label(self.processed_side_R_frame, text="Widok z boku (r)\n(analiza z boku)",
                                                font=('Arial', 10), anchor="center")
        self.processed_side_R_label.pack(expand=True, fill="both")

        results_frame = ttk.LabelFrame(self.main_frame, text="Wyniki pomiarów", padding=10)
        results_frame.pack(fill="x")

        results_grid = ttk.Frame(results_frame)
        results_grid.pack(fill="x", pady=5)

        results_grid = ttk.Frame(results_frame)
        results_grid.pack(fill="x", pady=5)

        ttk.Label(results_grid, text="Szerokość [mm]:", font=('Arial', 10, 'bold')).grid(row=0, column=0, sticky="w", padx=10, pady=5)
        ttk.Label(results_grid, textvariable=self.width_mm, font=('Arial', 12, 'bold')).grid(row=0, column=1,sticky="w", padx=5)
        #ttk.Label(results_grid, text="(z widoku od góry)", font=('Arial', 9)).grid(row=0, column=2, sticky="w", padx=5)

        self.length_mm = tk.StringVar(value="--")
        ttk.Label(results_grid, text="Długość [mm]:", font=('Arial', 10, 'bold')).grid(row=1, column=0, sticky="w", padx=10, pady=5)
        ttk.Label(results_grid, textvariable=self.length_mm, font=('Arial', 12, 'bold')).grid(row=1, column=1,sticky="w", padx=5)
        #ttk.Label(results_grid, text="(z widoku z boku - analiza od góry)", font=('Arial', 9)).grid(row=1, column=2,sticky="w", padx=5)

        ttk.Label(results_grid, text="Grubość [mm]:", font=('Arial', 10, 'bold')).grid(row=2, column=0, sticky="w",padx=10, pady=5)
        ttk.Label(results_grid, textvariable=self.thickness_mm, font=('Arial', 12, 'bold')).grid(row=2, column=1,sticky="w", padx=5)
        #ttk.Label(results_grid, text="(R_outer - R_inner)", font=('Arial', 9)).grid(row=2, column=2, sticky="w", padx=5)

        ttk.Label(results_grid, text="Promienie krzywizny:", font=('Arial', 10, 'bold')).grid(row=3, column=0, sticky="w", padx=10,pady=5)
        radius_frame = ttk.Frame(results_grid)
        radius_frame.grid(row=3, column=1, columnspan=2, sticky="w", padx=5)

        ttk.Label(radius_frame, text="R_out = ", font=('Arial', 10)).pack(side="left", padx=(0, 2))
        self.r_out_label = ttk.Label(radius_frame, text="--", font=('Arial', 10, 'bold'))
        self.r_out_label.pack(side="left", padx=(0, 10))

        ttk.Label(radius_frame, text="R_in = ", font=('Arial', 10)).pack(side="left", padx=(0, 2))
        self.r_in_label = ttk.Label(radius_frame, text="--", font=('Arial', 10, 'bold'))
        self.r_in_label.pack(side="left", padx=(0, 5))

        ttk.Label(radius_frame, text="[mm]", font=('Arial', 9)).pack(side="left")

        buttons_frame = ttk.Frame(results_frame)
        buttons_frame.pack(fill="x", pady=(10, 0))

        ttk.Button(buttons_frame, text="Wykonaj analizę wszystkich obrazów",
                   command=self.perform_analysis).pack(side="left", padx=5)
        ttk.Button(buttons_frame, text="Wyczyść wszystko",
                   command=self.clear_all).pack(side="left", padx=5)

    def bind_resize_events(self):
        self.root.bind('<Configure>', self.on_window_resize)

        frames = [
            self.original_top_frame, self.original_side_frame, self.original_side_R_frame,
            self.processed_top_frame, self.processed_side_frame, self.processed_side_R_frame
        ]

        for frame in frames:
            frame.bind('<Configure>', self.on_frame_resize)

    def on_window_resize(self, event):
        if event.widget == self.root:
            self.root.after(100, self.update_all_images)

    def on_frame_resize(self, event):
        self.root.after(50, self.update_single_image, event.widget)

    def update_all_images(self):
        frame_to_key = {
            self.original_top_frame: 'original_top',
            self.original_side_frame: 'original_side',
            self.original_side_R_frame: 'original_side_R',
            self.processed_top_frame: 'processed_top',
            self.processed_side_frame: 'processed_side',
            self.processed_side_R_frame: 'processed_side_R'
        }

        key_to_label = {
            'original_top': self.original_top_label,
            'original_side': self.original_side_label,
            'original_side_R': self.original_side_R_label,
            'processed_top': self.processed_top_label,
            'processed_side': self.processed_side_label,
            'processed_side_R': self.processed_side_R_label
        }

        for frame, key in frame_to_key.items():
            if self.original_images[key] is not None:
                label = key_to_label[key]
                self.scale_and_display_image(frame, self.original_images[key], label, key)

    def update_single_image(self, frame):
        frame_to_key = {
            self.original_top_frame: 'original_top',
            self.original_side_frame: 'original_side',
            self.original_side_R_frame: 'original_side_R',
            self.processed_top_frame: 'processed_top',
            self.processed_side_frame: 'processed_side',
            self.processed_side_R_frame: 'processed_side_R'
        }

        key_to_label = {
            'original_top': self.original_top_label,
            'original_side': self.original_side_label,
            'original_side_R': self.original_side_R_label,
            'processed_top': self.processed_top_label,
            'processed_side': self.processed_side_label,
            'processed_side_R': self.processed_side_R_label
        }

        if frame in frame_to_key:
            key = frame_to_key[frame]
            if self.original_images[key] is not None:
                label = key_to_label[key]
                self.scale_and_display_image(frame, self.original_images[key], label, key)

    def load_image(self, view_type):
        file_path = filedialog.askopenfilename(
            title=f"Wybierz obraz dla widoku {view_type}",
            filetypes=[("Pliki obrazów", "*.jpg *.jpeg *.png *.bmp"), ("Wszystkie pliki", "*.*")]
        )

        if file_path:
            try:
                img_pil = Image.open(file_path)
                img_np = np.array(img_pil)

                if view_type == "top":
                    self.top_view_image_pil = img_pil
                    self.top_view_image_np = img_np
                    self.original_images['original_top'] = img_pil
                    self.scale_and_display_image(self.original_top_frame, img_pil,
                                                 self.original_top_label, 'original_top')
                    print(f"Wczytano widok od góry: {file_path}")

                elif view_type == "side":
                    self.side_view_image_pil = img_pil
                    self.side_view_image_np = img_np
                    self.original_images['original_side'] = img_pil
                    self.scale_and_display_image(self.original_side_frame, img_pil,
                                                 self.original_side_label, 'original_side')
                    print(f"Wczytano widok z boku: {file_path}")

                else:  # "side_R"
                    self.side_view_R_image_pil = img_pil
                    self.side_view_R_image_np = img_np
                    self.original_images['original_side_R'] = img_pil
                    self.scale_and_display_image(self.original_side_R_frame, img_pil,
                                                 self.original_side_R_label, 'original_side_R')
                    print(f"Wczytano widok z boku (r): {file_path}")

            except Exception as e:
                print(f"Błąd wczytywania obrazu: {e}")

    def scale_and_display_image(self, frame, pil_image, label_widget, image_key):
        frame.update_idletasks()
        frame_width = frame.winfo_width()
        frame_height = frame.winfo_height()

        if frame_width <= 10 or frame_height <= 10:
            frame_width = 250
            frame_height = 180

        available_width = max(frame_width - 20, 10)
        available_height = max(frame_height - 40, 10)

        original_width, original_height = pil_image.size

        width_ratio = available_width / original_width
        height_ratio = available_height / original_height
        scale_factor = min(width_ratio, height_ratio)

        new_width = int(original_width * scale_factor)
        new_height = int(original_height * scale_factor)

        img_resized = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        if new_width < available_width or new_height < available_height:
            new_img = Image.new('RGB', (available_width, available_height), (240, 240, 240))

            x_offset = (available_width - new_width) // 2
            y_offset = (available_height - new_height) // 2

            new_img.paste(img_resized, (x_offset, y_offset))
            img_resized = new_img

        img_tk = ImageTk.PhotoImage(image=img_resized)

        self.image_refs[image_key] = img_tk

        label_widget.configure(image=img_tk)

        if hasattr(label_widget, 'original_text'):
            label_widget.configure(text="")

    def perform_analysis(self):
        self.R_inner = 0
        self.R_outer = 0

        self.side_view_R_thickness.set("--")
        self.side_view_R_curvature.set("--")

        if self.top_view_image_np is not None:
            from imgProcessor_3 import analyze_top_view
            result_img, width, height = analyze_top_view(self.top_view_image_np)

            if result_img is not None and isinstance(result_img, np.ndarray) and len(result_img.shape) >= 2:
                try:
                    self.top_view_processed = result_img
                    if len(result_img.shape) == 3 and result_img.shape[2] == 3:
                        result_pil = Image.fromarray(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
                    else:
                        result_pil = Image.fromarray(result_img).convert('RGB')

                    self.original_images['processed_top'] = result_pil
                    self.scale_and_display_image(self.processed_top_frame, result_pil,
                                                 self.processed_top_label, 'processed_top')

                    self.width_mm.set(f"{width:.3f}" if width > 0 else "--")
                    self.height_mm.set(f"{height:.3f}" if height > 0 else "--")
                except Exception as e:
                    print(f"Błąd analizy widoku od góry: {e}")
                    if self.top_view_image_pil:
                        self.original_images['processed_top'] = self.top_view_image_pil
                        self.scale_and_display_image(self.processed_top_frame, self.top_view_image_pil,
                                                     self.processed_top_label, 'processed_top')
            else:
                print("Błąd: analyze_top_view zwróciła nieprawidłowy obraz")

        if self.side_view_image_np is not None:
            from imgProcessor_3 import analyze_top_view_circle
            result_img,circle_r, width, height = analyze_top_view_circle(self.side_view_image_np)

            if result_img is not None and isinstance(result_img, np.ndarray) and len(result_img.shape) >= 2:
                try:
                    self.side_view_processed = result_img
                    if len(result_img.shape) == 3 and result_img.shape[2] == 3:
                        result_pil = Image.fromarray(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
                    else:
                        result_pil = Image.fromarray(result_img).convert('RGB')

                    self.original_images['processed_side'] = result_pil
                    self.scale_and_display_image(self.processed_side_frame, result_pil,
                                                 self.processed_side_label, 'processed_side')

                    self.length_mm.set(f"{height:.3f}" if height > 0 else "--")

                    print(f"Drugi widok (analiza od góry): szerokość={width:.3f}, wysokość={height:.3f}")

                except Exception as e:
                    print(f"Błąd analizy drugiego widoku: {e}")
                    if self.side_view_image_pil:
                        self.original_images['processed_side'] = self.side_view_image_pil
                        self.scale_and_display_image(self.processed_side_frame, self.side_view_image_pil,
                                                     self.processed_side_label, 'processed_side')
            else:
                print("Błąd: analyze_top_view dla drugiego widoku zwróciła nieprawidłowy obraz")

        if self.side_view_R_image_np is not None:
            from imgProcessor_3 import analyze_side_view
            result_img, R_outer, R_inner = analyze_side_view(self.side_view_R_image_np)

            print(f"Trzeci widok (analiza z boku): R_outer={R_outer}, R_inner={R_inner}")

            self.R_outer = R_outer
            self.R_inner = R_inner

            if R_outer > 0:
                self.r_out_label.config(text=f"{R_outer:.1f}")
            if R_inner > 0:
                self.r_in_label.config(text=f"{R_inner:.1f}")

            if result_img is not None and isinstance(result_img, np.ndarray) and len(result_img.shape) >= 2:
                try:
                    self.side_view_R_processed = result_img
                    if len(result_img.shape) == 3 and result_img.shape[2] == 3:
                        result_pil = Image.fromarray(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
                    else:
                        result_pil = Image.fromarray(result_img).convert('RGB')

                    self.original_images['processed_side_R'] = result_pil
                    self.scale_and_display_image(self.processed_side_R_frame, result_pil,
                                                 self.processed_side_R_label, 'processed_side_R')

                    if R_outer > 0 and R_inner > 0:
                        thickness_calculated = abs(R_outer - R_inner)
                        self.side_view_R_thickness.set(f"{thickness_calculated:.3f}")
                        self.side_view_R_curvature.set(f"R_in={R_inner:.1f} mm, R_ou={R_outer:.1f} mm")
                        print(f"Trzeci widok - grubość: {thickness_calculated:.3f} mm")

                        self.thickness_mm.set(f"{thickness_calculated:.3f}")
                        self.curvature_radius.set(f"R_in={R_inner:.1f} mm, R_ou={R_outer:.1f} mm")

                except Exception as e:
                    print(f"Błąd analizy trzeciego widoku: {e}")
                    if self.side_view_R_image_pil:
                        self.original_images['processed_side_R'] = self.side_view_R_image_pil
                        self.scale_and_display_image(self.processed_side_R_frame, self.side_view_R_image_pil,
                                                     self.processed_side_R_label, 'processed_side_R')
            else:
                print("Błąd: analyze_side_view zwróciła nieprawidłowy obraz")

        elif self.R_outer > 0 and self.R_inner > 0:
            thickness_calculated = self.R_outer - self.R_inner
            self.thickness_mm.set(f"{thickness_calculated:.3f}")
            self.curvature_radius.set(f"R_in={self.R_inner:.1f} mm, R_ou={self.R_outer:.1f} mm")

    def clear_all(self):
        self.top_view_image_pil = None
        self.side_view_image_pil = None
        self.side_view_R_image_pil = None
        self.top_view_image_np = None
        self.side_view_image_np = None
        self.side_view_R_image_np = None
        self.top_view_processed = None
        self.side_view_processed = None
        self.side_view_R_processed = None

        self.R_inner = 0
        self.R_outer = 0

        for key in self.original_images:
            self.original_images[key] = None

        for key in self.image_refs:
            self.image_refs[key] = None

        labels_info = [
            (self.original_top_label, "Widok od góry\n(oryginalny)"),
            (self.original_side_label, "Widok z boku\n(oryginalny)"),
            (self.original_side_R_label, "Widok z boku (r)\n(oryginalny)"),
            (self.processed_top_label, "Widok od góry\n(zwymiarowany)"),
            (self.processed_side_label, "Widok z boku\n(analiza od góry)"),
            (self.processed_side_R_label, "Widok z boku (r)\n(analiza z boku)")
        ]

        for label, default_text in labels_info:
            label.configure(image='', text=default_text)
            if not hasattr(label, 'original_text'):
                label.original_text = default_text

        self.width_mm.set("--")
        self.height_mm.set("--")
        self.thickness_mm.set("--")
        self.curvature_radius.set("--")
        self.side_view_R_thickness.set("--")
        self.side_view_R_curvature.set("--")
        self.length_mm.set("--")
        self.r_out_mm.set("--")
        self.r_in_mm.set("--")