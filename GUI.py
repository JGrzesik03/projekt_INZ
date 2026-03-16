import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from io import BytesIO

from fetcher import Fetcher
from imgProcessor import process,process_final_1, process_test_final_1

import threading


class CameraApp:
    def __init__(self, root, rpi_ip):
        self.root = root
        self.root.title("Aplikacja Kamery")
        self.root.geometry("800x600")

        self.rpi_ip = rpi_ip

        self.cp_unprocessed = Image

        self.settings = {
            'iso': 200,
            'exposure_time': 30000,
            'awb_mode': 0,
            'brightness': 0.0,
            'contrast': 1.0,
            'saturation': 1.0,
            'sharpness': 0.0,
            'calib' : 1.0
        }

        self.create_gui()
        #podgląd live
        self.tick_update()

    def create_gui(self):
        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(expand=True, fill="both")

        settings_frame = ttk.LabelFrame(main_frame, text="Ustawienia kamery", padding=15)
        settings_frame.pack(side="left", fill="both", expand=False, padx=10, pady=10)

        # ISO
        ttk.Label(settings_frame, text="ISO:", font=('Arial', 10)).grid(row=0, column=0, sticky="w", pady=5)
        self.iso_var = tk.IntVar(value=self.settings['iso'])
        iso_options = [100, 200, 320, 400, 500, 640, 800]
        ttk.Combobox(settings_frame, textvariable=self.iso_var, values=iso_options, width=15).grid(row=0, column=1,
                                                                                                   sticky="ew", pady=5)
        self.iso_var.trace_add("write", self.update_camera_settings)

        # Czas naświetlania (μs)
        ttk.Label(settings_frame, text="Czas naświetlania (μs):", font=('Arial', 10)).grid(row=1, column=0, sticky="w",
                                                                                           pady=5)
        self.exposure_time_var = tk.IntVar(value=self.settings['exposure_time'])
        tk.Scale(settings_frame, from_=100, to=100000, variable=self.exposure_time_var,
                 orient="horizontal", length=140, resolution=100).grid(row=1, column=1, sticky="ew", pady=5)
        self.exposure_time_var.trace_add("write", self.update_camera_settings)

        # Balans bieli
        ttk.Label(settings_frame, text="Balans bieli:", font=('Arial', 10)).grid(row=2, column=0, sticky="w", pady=5)
        self.awb_mode_var = tk.IntVar(value=self.settings['awb_mode'])
        awb_frame = ttk.Frame(settings_frame)
        awb_frame.grid(row=2, column=1, sticky="ew", pady=5)

        ttk.Radiobutton(awb_frame, text="Auto", variable=self.awb_mode_var, value=0).pack(side="left", padx=5)
        ttk.Radiobutton(awb_frame, text="Tungsten", variable=self.awb_mode_var, value=1).pack(side="left", padx=5)
        ttk.Radiobutton(awb_frame, text="Fluorescent", variable=self.awb_mode_var, value=2).pack(side="left", padx=5)
        self.awb_mode_var.trace_add("write", self.update_camera_settings)

        # Jasność
        ttk.Label(settings_frame, text="Jasność:", font=('Arial', 10)).grid(row=3, column=0, sticky="w", pady=5)
        self.brightness_var = tk.DoubleVar(value=self.settings['brightness'])
        tk.Scale(settings_frame, from_=-1.0, to=1.0, variable=self.brightness_var,
                 orient="horizontal", length=140, resolution=0.01).grid(row=3, column=1, sticky="ew", pady=5)
        self.brightness_var.trace_add("write", self.update_camera_settings)

        # Kontrast
        ttk.Label(settings_frame, text="Kontrast:", font=('Arial', 10)).grid(row=4, column=0, sticky="w", pady=5)
        self.contrast_var = tk.DoubleVar(value=self.settings['contrast'])
        tk.Scale(settings_frame, from_=0.0, to=32.0, variable=self.contrast_var,
                 orient="horizontal", length=140, resolution=0.1).grid(row=4, column=1, sticky="ew", pady=5)
        self.contrast_var.trace_add("write", self.update_camera_settings)

        # Nasycenie
        ttk.Label(settings_frame, text="Nasycenie:", font=('Arial', 10)).grid(row=5, column=0, sticky="w", pady=5)
        self.saturation_var = tk.DoubleVar(value=self.settings['saturation'])
        tk.Scale(settings_frame, from_=0.0, to=32.0, variable=self.saturation_var,
                 orient="horizontal", length=140, resolution=0.1).grid(row=5, column=1, sticky="ew", pady=5)
        self.saturation_var.trace_add("write", self.update_camera_settings)

        # Ostrość
        ttk.Label(settings_frame, text="Ostrość:", font=('Arial', 10)).grid(row=6, column=0, sticky="w", pady=5)
        self.sharpness_var = tk.DoubleVar(value=self.settings['sharpness'])
        tk.Scale(settings_frame, from_=0.0, to=16.0, variable=self.sharpness_var,
                 orient="horizontal", length=140, resolution=0.1).grid(row=6, column=1, sticky="ew", pady=5)
        self.sharpness_var.trace_add("write", self.update_camera_settings)

        # Kalibracja
        ttk.Label(settings_frame, text="Kalibracja:", font=('Arial', 10)).grid(row=7, column=0, sticky="w", pady=5)
        self.calib_var = tk.BooleanVar(value=bool(self.settings['calib']))

        calib_frame = ttk.Frame(settings_frame)
        calib_frame.grid(row=7, column=1, columnspan=2, sticky="w", pady=5)
        ttk.Radiobutton(calib_frame, text="ON", variable=self.calib_var, value=True).pack(side="left", padx=5)
        ttk.Radiobutton(calib_frame, text="OFF", variable=self.calib_var, value=False).pack(side="left", padx=5)
        self.calib_var.trace_add("write", self.update_camera_settings)

        button_frame = ttk.Frame(main_frame)
        button_frame.pack(side="bottom", fill="x", pady=15)

        ttk.Button(button_frame, text="Zrób zdjęcie", command=self.take_picture_local).pack(side="left", padx=5,
                                                                                            fill="x", expand=True)
        ttk.Button(button_frame, text="Resetuj", command=self.reset_settings).pack(side="left", padx=5, fill="x",
                                                                                   expand=True)

        preview_frame = ttk.LabelFrame(main_frame, text="Podgląd", padding=0)
        preview_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        self.preview_label = ttk.Label(preview_frame, text="Podgląd obrazu",
                                       font=('Arial', 12), anchor="center")
        self.preview_label.pack(expand=True, fill="both")

    def update_camera_settings(self, *args):
        self.settings = {
            'iso': self.iso_var.get(),
            'exposure_time': self.exposure_time_var.get(),
            'awb_mode': self.awb_mode_var.get(),
            'brightness': self.brightness_var.get(),
            'contrast': self.contrast_var.get(),
            'saturation': self.saturation_var.get(),
            'sharpness': self.sharpness_var.get(),
            'calib' : self.calib_var.get()
        }

        print("Aktualne ustawienia kamery:")

        print(f"\n🔹 Parametry: {self.settings}")
        # for key, value in self.settings.items():
        #     print(f"{key}: {value}")

    def take_picture_local(self):
        process_test_final_1(self.cp_unprocessed)

    def tick_update(self):
        thread = threading.Thread(target=self.fetch_and_update_image)
        thread.daemon = True
        thread.start()

        self.root.after(int(1000), self.tick_update)

    def fetch_and_update_image(self):
        try:
            f = Fetcher(self.rpi_ip)
            content = f.fetch_img(self.settings, log=False)
            img_up = Image.open(BytesIO(content))

            eh = self.preview_label.master.winfo_height()
            ew = self.preview_label.master.winfo_width()

            if ew <= 1 or eh <= 1:
                ew = self.preview_label.winfo_width()
                eh = self.preview_label.winfo_height()

            if ew > 1 and eh > 1:
                original_width, original_height = img_up.size
                width_ratio = ew / original_width
                height_ratio = eh / original_height
                scale_factor = min(width_ratio, height_ratio)

                new_width = int(original_width * scale_factor)
                new_height = int(original_height * scale_factor)

                img = img_up.resize((new_width, new_height), Image.Resampling.LANCZOS)
            else:
                img = img_up

            self.root.after(0, lambda: self.update_gui_with_image(img,img_up))

        except Exception as e:
            print(f"Error fetching image: {e}")

    def update_gui_with_image(self, img, img_up):
        self.cp_unprocessed = img_up
        self.preview_photo = ImageTk.PhotoImage(image=img)
        self.preview_label.configure(image=self.preview_photo)
        self.preview_label.image = self.preview_photo

    def reset_settings(self):
        print("Resetowanie ustawień do domyślnych")
        self.iso_var.set(200)
        self.exposure_time_var.set(30000)
        self.awb_mode_var.set(0)
        self.brightness_var.set(0.0)
        self.contrast_var.set(1.0)
        self.saturation_var.set(1.0)
        self.sharpness_var.set(0.0)

