# -*- coding: utf-8 -*-

"""
Filename: mean_gui.py

Description:
Interface to find the best way of computing the mean hologram of a movie. All the computation is in
temporal_correlation.py (step 1) and sliding_background.py (step 2); this file only displays and
chains them.

First line of the bar: choose the movie directory and the segment to load (first image, number of
images; 0 = to the end of the movie). Everything that follows, the mean hologram included, is computed
on this segment only.

Step 1, "Correlation" tab: compute the mean hologram of the loaded images, then compare the images
divided by this mean at various lags:
    1. D(tau), mean squared difference (the curve to read), its fit and the bounds of the sliding
       window W_min (the bacteria passing by) and W_max (the drift of the background);
    2. C(tau), correlation coefficient, biased by the global mean (tau_c depends on the length of
       the movie); hollow markers: fewer than 5 image pairs;
    3. cross-correlation peak of the raw images and rms shift of the peak;
    4. background trajectory: displacement of each image relative to the mean.
"number of lags" sets how many lags tau are computed (geometric progression from 1 to T - 1,
duplicates removed), "pairs per lag" how many image pairs (t, t + tau) are averaged for each lag.

Step 2, "Sliding background" tab: background type (arithmetic, logarithmic, median), window W,
number of images excluded around the image (see sliding_background.py). "Validation curve": standard
deviation of the residual versus W, background estimated without the neighbouring images; the minimum
is the suggested window, "Use the suggested window" copies it.

"Images" tab: one image of the movie chosen with a slider: raw, mean hologram, sliding background,
divided by the mean or by the sliding background, difference of the two backgrounds
((sliding background - mean) / mean: what the sliding background corrects), difference of the two
results (I / sliding background - I / mean, close to minus the previous one, since I / background ~ 1),
or the two divided images side by side with the same grey scale and a shared zoom.

These three tabs serve to choose the settings. The "Generate" tab is the only one that writes files:
which images (the loaded ones, the whole movie, or a segment), which background (global or sliding;
arithmetic, logarithmic or median; window and exclusion shared with the Sliding background tab), and
what to save (the cleaned movie I / background, as 8-bit BMP or float TIF, the background(s), or
both). It then draws D(tau) before and after.

Usage:
    python code_mean/mean_gui.py

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import os
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd
from PIL import Image
import ttkbootstrap as tb
from ttkbootstrap.tooltip import ToolTip
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import temporal_correlation as tc            # first: sets CUPY_ACCELERATORS before importing cupy
import sliding_background as sb
import cupy as cp

IMAGE_MODES = ("raw", "mean hologram", "sliding background", "divided by the mean - 1",
               "divided by the sliding background - 1",
               "difference of the backgrounds: (sliding background - mean) / mean",
               "difference of the results: I / sliding background - I / mean",
               "side by side: divided by the mean - 1 | divided by the sliding background - 1")
TYPE_STYLES = {"arithmetic": "o-", "logarithmic": "s--", "median": "^-."}


def tip(widget, text):
    """Tooltip shown when the mouse rests on the widget."""
    ToolTip(widget, text=text, wraplength=450)


class MeanWindow:

    def __init__(self, root):
        self.root = root
        root.title("HoloTracker - search for the best mean hologram")
        root.geometry("1450x980")

        # state: the loaded movie and the results
        self.directory = None
        self.directory_has_images = False
        self.paths = None
        self.stack = None              # (T, Y, X), original type
        self.mean = None               # (Y, X), float32
        self.results = None            # step 1: dictionary from temporal_correlation()
        self.trajectory = None         # step 1: (t, dy, dx, height)
        self.fit = None                # step 1: fit_D()
        self.validations = {}          # step 2: type -> (windows, deviations, number of excluded images)
        self.generated = None          # Generate tab: D(tau) before and after, and what was generated
        self.messages = queue.Queue()  # the computing thread posts its progress here

        self.build_bar()
        tabs = ttk.Notebook(self.root)
        tabs.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.build_correlation_tab(tabs)
        self.build_background_tab(tabs)
        self.build_images_tab(tabs)
        self.build_generate_tab(tabs)
        self.root.after(100, self.read_messages)

    # ------------------------------------------------------------------ widgets
    def build_bar(self):
        """Three lines: loading the movie, step 1 (correlation), progress."""

        def add_field(line, text, variable, help_text):
            label = ttk.Label(line, text=text)
            label.pack(side=tk.LEFT, padx=(12, 4))
            entry = ttk.Entry(line, textvariable=variable, width=7)
            entry.pack(side=tk.LEFT)
            tip(label, help_text)
            tip(entry, help_text)

        # line 1: which images of the movie are loaded (the mean hologram is computed on them only)
        line = ttk.Frame(self.root, padding=(8, 8, 8, 2))
        line.pack(side=tk.TOP, fill=tk.X)
        button = ttk.Button(line, text="Choose a directory...", command=self.choose_directory)
        button.pack(side=tk.LEFT, padx=4)
        tip(button, "Directory of the hologram movie. The images are read in alphabetical order, with the most "
                    "frequent extension of the directory (bmp, tif, tiff or png).")
        self.directory_label = ttk.Label(line, text="(no movie)", width=60)
        self.directory_label.pack(side=tk.LEFT, padx=4)
        self.first_image = tk.IntVar(value=0)
        self.n_images = tk.IntVar(value=0)
        add_field(line, "first image", self.first_image,
                  "Index of the first image loaded, counted from 0 in alphabetical order.\n"
                  "Everything that follows (mean hologram, correlation, sliding backgrounds, cleaned movie) "
                  "uses the loaded images only.")
        add_field(line, "number of images (0 = to the end)", self.n_images,
                  "How many images are loaded from the first one; 0 = up to the end of the movie.\n"
                  "Memory: the images are kept in their original type, 1 MB per 1024 x 1024 8-bit image.")
        self.load_button = ttk.Button(line, text="Load movie", command=self.start_loading)
        self.load_button.pack(side=tk.LEFT, padx=12)
        tip(self.load_button, "Reads the images into memory and computes their mean hologram "
                              "(arithmetic mean, with Locate's function).")

        # line 2: step 1, temporal correlation
        line = ttk.Frame(self.root, padding=(8, 2))
        line.pack(side=tk.TOP, fill=tk.X)
        self.compute_button = ttk.Button(line, text="Compute correlation", command=self.start_correlation,
                                         state=tk.DISABLED)
        self.compute_button.pack(side=tk.LEFT, padx=4)
        tip(self.compute_button, "Step 1. Divides each image by the mean hologram, then compares images t and "
                                 "t + tau: mean squared difference D(tau) (the curve to read) and correlation "
                                 "C(tau) (biased by the global mean).\n"
                                 "The fit of D gives the bounds of the sliding window, W_min and W_max, which "
                                 "pre-fill the excluded images and the window of the Sliding background tab.")
        self.n_lags = tk.IntVar(value=tc.N_LAGS)
        self.pairs = tk.IntVar(value=tc.PAIRS_PER_LAG)
        add_field(line, "number of lags", self.n_lags,
                  "Number of lags tau requested, in geometric progression from 1 to the number of images - 1: "
                  "dense at small lags, sparse at large ones.\n"
                  "Rounded to integers without duplicates, so fewer may be computed "
                  "(40 requested give 35 on 1000 images).")
        add_field(line, "pairs per lag", self.pairs,
                  "Number of image pairs (t, t + tau), evenly spread over the movie, averaged for each lag.\n"
                  "More pairs: smoother curves, longer computation. The largest lags have fewer possible "
                  "pairs (hollow markers: fewer than 5).")
        self.save_button = ttk.Button(line, text="Save (CSV + PNG)", command=self.save, state=tk.DISABLED)
        self.save_button.pack(side=tk.LEFT, padx=12)
        tip(self.save_button, "Saves the correlation results and the background trajectory (CSV), the figure "
                              "(PNG) and the summary (TXT); also the validation curves and their figure, if "
                              "computed.")

        # line 3: progress of the running computation
        line = ttk.Frame(self.root, padding=(8, 2, 8, 8))
        line.pack(side=tk.TOP, fill=tk.X)
        self.progress_bar = ttk.Progressbar(line, length=300, mode="determinate")
        self.progress_bar.pack(side=tk.LEFT, padx=4)
        self.status = ttk.Label(line, text="")
        self.status.pack(side=tk.LEFT, padx=8)

    def build_correlation_tab(self, tabs):
        frame = ttk.Frame(tabs)
        tabs.add(frame, text="Correlation")
        self.figure = Figure(figsize=(13, 7.5), dpi=90)
        self.axes = self.figure.subplots(2, 2)
        self.shift_axis = self.axes[1, 0].twinx()      # right axis of the peak plot, created once
        self.canvas = FigureCanvasTkAgg(self.figure, master=frame)
        NavigationToolbar2Tk(self.canvas, frame).update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.summary_text = tk.Text(frame, height=7, font=("Consolas", 10))
        self.summary_text.pack(side=tk.BOTTOM, fill=tk.X)

    def build_background_tab(self, tabs):
        frame = ttk.Frame(tabs)
        tabs.add(frame, text="Sliding background")
        controls = ttk.Frame(frame, padding=6)
        controls.pack(side=tk.TOP, fill=tk.X)

        self.background_type = tk.StringVar(value="arithmetic")
        self.window = tk.IntVar(value=51)
        self.excluded = tk.IntVar(value=21)
        self.validation_images = tk.IntVar(value=12)
        self.validation_windows = tk.IntVar(value=15)
        type_help = ("How the images of the window are combined into a background:\n"
                     "arithmetic: mean;\n"
                     "logarithmic: geometric mean, exp(mean of the logs);\n"
                     "median: interpolated median, insensitive to a bacterium present in less than half of "
                     "the window, but slow (one sort per image, seconds for long windows).")
        fields = (
            ("window W (images)", self.window,
             "Number of images of the sliding mean: the background of image t is computed from images "
             "t - W//2 to t + W//2 (shortened at the ends of the movie; an even W is rounded up to the next "
             "odd number).\nPre-filled with W_max after Compute correlation."),
            ("images excluded around t (0 = none)", self.excluded,
             "Number of images removed from the window of t, centred on t, so that the background of t does "
             "not contain the moving bacteria of image t itself:\n"
             "0: none, image t included (classic sliding mean);\n"
             "1: image t;\n"
             "3: images t - 1, t and t + 1;\n"
             "5: images t - 2 to t + 2; and so on (an even number is rounded up to the next odd one).\n"
             "The background then averages W minus this number of images.\n"
             "Used everywhere a sliding background is computed (validation, Images tab, Generate tab). "
             "Pre-filled with 2 W_min + 1 after Compute correlation: the bacteria of image t have left "
             "after W_min images."),
            ("images tested (validation)", self.validation_images,
             "Validation curve only: number of images t, evenly spread over the movie, on which the "
             "residual is measured for each window. More images: more precise curve, longer computation. "
             "No effect on the generated movie."),
            ("W values tested (validation)", self.validation_windows,
             "Validation curve only: number of points of the curve, i.e. of windows W tried, from the "
             "excluded images + 2 (one image on each side) to the length of the movie (1001 at most for the "
             "median), in geometric progression. The suggested W is the lowest point: with 15 values on a "
             "movie of 3000 images, successive W differ by a factor 1.4. Computation time is proportional "
             "to this number. No effect on the generated movie."))
        type_help += "\nUsed by the validation curve and the Images tab; the Generate tab has its own type."
        label = ttk.Label(controls, text="type")
        label.grid(row=0, column=0, sticky="e", padx=4)
        combo = ttk.Combobox(controls, textvariable=self.background_type, values=sb.TYPES, state="readonly",
                             width=14)
        combo.grid(row=0, column=1, sticky="w")
        tip(label, type_help)
        tip(combo, type_help)
        for i, (text, variable, help_text) in enumerate(fields):
            label = ttk.Label(controls, text=text)
            label.grid(row=0, column=2 + 2 * i, sticky="e", padx=4)
            entry = ttk.Entry(controls, textvariable=variable, width=7)
            entry.grid(row=0, column=3 + 2 * i, sticky="w")
            tip(label, help_text)
            tip(entry, help_text)

        self.validation_button = ttk.Button(controls, text="Validation curve", command=self.start_validation,
                                            state=tk.DISABLED)
        self.validation_button.grid(row=1, column=0, columnspan=2, padx=4, pady=6, sticky="w")
        self.suggestion_button = ttk.Button(controls, text="Use the suggested window",
                                            command=self.use_suggestion, state=tk.DISABLED)
        self.suggestion_button.grid(row=1, column=2, columnspan=2, padx=4, sticky="w")
        tip(self.validation_button, "For 8 windows, from the excluded images + 2 to the length of the movie "
                                    "(at most 1001 images for the median): standard deviation of the residual "
                                    "I(t) / background(t) - 1, the background of t being computed without "
                                    "the excluded images. The minimum is the suggested window.\n"
                                    "Beware: a bacterium still present in the background is partly erased "
                                    "by the division, which lowers the residual and favours short windows. "
                                    "Exclude enough images for the bacteria of t to leave (pre-filled value). "
                                    "With 0, the validation excludes image t alone, which is not enough: its "
                                    "neighbours contain nearly the same bacteria.")
        tip(self.suggestion_button, "Copies into 'window W' the window with the smallest residual on the "
                                    "validation curve of the selected type.")
        self.suggestion_label = ttk.Label(controls, text="")
        self.suggestion_label.grid(row=2, column=0, columnspan=8, sticky="w", padx=4)

        self.validation_figure = Figure(figsize=(13, 5), dpi=90)
        self.validation_axis = self.validation_figure.add_subplot(111)
        self.validation_canvas = FigureCanvasTkAgg(self.validation_figure, master=frame)
        NavigationToolbar2Tk(self.validation_canvas, frame).update()
        self.validation_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.plot_validation()          # empty panel, saying which button fills it

    def build_generate_tab(self, tabs):
        """The only tab that writes files: the other tabs serve to choose the settings."""
        frame = ttk.Frame(tabs)
        tabs.add(frame, text="Generate")
        controls = ttk.Frame(frame, padding=6)
        controls.pack(side=tk.TOP, fill=tk.X)

        def section(row, text):
            ttk.Label(controls, text=text, font=("", 10, "bold")).grid(row=row, column=0, sticky="w", padx=4, pady=6)
            line = ttk.Frame(controls)
            line.grid(row=row, column=1, sticky="w")
            return line

        def add(widget, help_text, padx=6):
            widget.pack(side=tk.LEFT, padx=padx)
            tip(widget, help_text)
            return widget

        # which images
        line = section(0, "Images")
        self.generate_range = tk.StringVar(value="whole")
        self.generate_first = tk.IntVar(value=0)
        self.generate_count = tk.IntVar(value=0)
        add(ttk.Radiobutton(line, text="loaded images", value="loaded", variable=self.generate_range),
            "The images loaded with 'Load movie' (already in memory).")
        add(ttk.Radiobutton(line, text="whole movie", value="whole", variable=self.generate_range),
            "Every image of the movie directory, read into memory first: for example after choosing the "
            "settings on a segment.")
        add(ttk.Radiobutton(line, text="images from", value="range", variable=self.generate_range),
            "A segment of the movie: first image (index from 0 in alphabetical order) and number of images "
            "(0 = to the end), read into memory first.")
        add(ttk.Entry(line, textvariable=self.generate_first, width=7), "First image, counted from 0.", padx=2)
        add(ttk.Label(line, text="number (0 = to the end)"), "Number of images from the first one.")
        add(ttk.Entry(line, textvariable=self.generate_count, width=7), "Number of images; 0 = to the end.", padx=2)

        # which background
        line = section(1, "Background")
        self.generate_mode = tk.StringVar(value="sliding")
        self.generate_type = tk.StringVar(value="arithmetic")
        add(ttk.Radiobutton(line, text="global", value="global", variable=self.generate_mode),
            "One background for all the images: the background(s) is written once, as background.tif.")
        add(ttk.Radiobutton(line, text="sliding", value="sliding", variable=self.generate_mode),
            "One background per image, over a window of W images centred on it, without the excluded images.")
        add(ttk.Label(line, text="type"), "How the images are combined.", padx=(18, 4))
        add(ttk.Combobox(line, textvariable=self.generate_type, values=sb.TYPES, state="readonly", width=14),
            "arithmetic: mean;\nlogarithmic: geometric mean, exp(mean of the logs);\n"
            "median: interpolated median (slow for long sliding windows).")
        self.sliding_widgets = [
            add(ttk.Label(line, text="window W"), "Same field as in the Sliding background tab: changing one "
                                                  "changes the other.", padx=(18, 4)),
            add(ttk.Entry(line, textvariable=self.window, width=7), "Window W, in images (sliding only).", padx=2),
            add(ttk.Label(line, text="images excluded around t"), "Same field as in the Sliding background tab: "
                                                                  "0 = none, 1 = image t, 3 = t - 1 to t + 1...",
                padx=(18, 4)),
            add(ttk.Entry(line, textvariable=self.excluded, width=7), "Images excluded around t (sliding only).",
                padx=2)]
        self.generate_mode.trace_add("write", lambda *args: self.update_generate_fields())

        # what to write
        line = section(2, "Save")
        self.save_cleaned = tk.BooleanVar(value=True)
        self.save_backgrounds = tk.BooleanVar(value=True)
        self.cleaned_format = tk.StringVar(value="8-bit BMP")
        add(ttk.Checkbutton(line, text="cleaned movie (I / background) as", variable=self.save_cleaned),
            "Writes I(t) / background(t) in cleaned/, in the format chosen on the right. Needed for the "
            "curve 'after'.")
        add(ttk.Combobox(line, textvariable=self.cleaned_format, values=("8-bit BMP", "float TIF"), state="readonly",
                         width=10),
            "8-bit BMP (1 MB per image, readable by any viewer and by Locate): grey = 128 + 256 x "
            "(I / background - 1), i.e. I / background from 0.5 to 1.5 over the 256 levels. Measured on "
            "three real movies: the rounding adds 0.05 sigma of noise, about one pixel per image is clipped "
            "(counted in parameters.json). Locate finds the same objects as on the float TIF (100 images of "
            "manip1: 97 % identical, the others are 1 to 2 voxel noise detections).\n"
            "float TIF (4 MB per image): I / background exactly, without the - 1.", padx=(0, 12))
        add(ttk.Checkbutton(line, text="background(s)", variable=self.save_backgrounds),
            "Sliding: the background of each image in backgrounds/ (4 MB per image). Global: one file, "
            "background.tif. 32-bit float TIF: for example to inspect them, or to build hybrid holograms.")

        self.generate_button = ttk.Button(controls, text="Generate...", command=self.start_generation,
                                          state=tk.DISABLED)
        self.generate_button.grid(row=3, column=0, columnspan=2, sticky="w", padx=4, pady=8)
        tip(self.generate_button, "Needs only the movie directory: the images are read and everything is "
                                  "recomputed with the settings above, without 'Load movie'.\n"
                                  "Asks for the output directory, then writes what is ticked, plus "
                                  "parameters.json and residual_per_image.csv (residual of every image with the "
                                  "generated background and with the arithmetic mean). Then draws D(tau) of the "
                                  "movie divided by the mean (before) and of the cleaned movie (after).")

        self.generate_figure = Figure(figsize=(13, 5), dpi=90)
        self.generate_axis = self.generate_figure.add_subplot(111)
        self.generate_canvas = FigureCanvasTkAgg(self.generate_figure, master=frame)
        NavigationToolbar2Tk(self.generate_canvas, frame).update()
        self.generate_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.plot_generation()

    def update_generate_fields(self):
        """Window and exclusion only matter for a sliding background: greyed out in global mode."""
        state = tk.NORMAL if self.generate_mode.get() == "sliding" else tk.DISABLED
        for widget in self.sliding_widgets:
            widget.config(state=state)

    def build_images_tab(self, tabs):
        frame = ttk.Frame(tabs)
        tabs.add(frame, text="Images")
        controls = ttk.Frame(frame, padding=4)
        controls.pack(side=tk.TOP, fill=tk.X)
        self.image_mode = tk.StringVar(value="divided by the mean - 1")
        combo = ttk.Combobox(controls, textvariable=self.image_mode, state="readonly", width=70, values=IMAGE_MODES)
        combo.pack(side=tk.LEFT, padx=4)
        tip(combo, "What is shown for image t. The sliding background uses the type, window and exclusion of "
                   "the Sliding background tab.\n"
                   "Grey scale: +/- 3 standard deviations for the divided images and the differences; the "
                   "side-by-side view uses the same scale for both panels, and zooming one zooms the other.")
        self.image_mode.trace_add("write", lambda *args: self.show_image())
        self.slider = ttk.Scale(controls, from_=0, to=0, orient=tk.HORIZONTAL, length=700)
        self.slider.pack(side=tk.LEFT, padx=4)
        self.slider.bind("<ButtonRelease-1>", lambda event: self.show_image())
        tip(self.slider, "Image shown, redrawn when the mouse button is released. The index counts from the "
                         "first loaded image; the file name is shown on the right. The zoom is kept.")
        self.image_label = ttk.Label(controls, text="")
        self.image_label.pack(side=tk.LEFT, padx=4)
        self.image_figure = Figure(figsize=(8, 8), dpi=90)
        self.image_canvas = FigureCanvasTkAgg(self.image_figure, master=frame)
        NavigationToolbar2Tk(self.image_canvas, frame).update()       # zoom, shared by the two panels
        self.image_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------ step 1
    def choose_directory(self):
        directory = filedialog.askdirectory(title="Movie directory")
        if directory:
            self.directory = directory
            try:
                n_images = len(tc.list_movie(directory))
                self.directory_label.config(text="{}  ({} images)".format(directory, n_images))
            except ValueError:                  # no bmp, tif, tiff or png in it
                n_images = 0
                self.directory_label.config(text="{}  (no image)".format(directory))
            self.directory_has_images = n_images > 0
            self.buttons_enabled(True)          # Generate only needs a directory with images

    def start_loading(self):
        if not self.directory:
            messagebox.showwarning("Movie", "Choose a directory first.")
            return
        try:
            paths = tc.list_movie(self.directory)
        except ValueError as error:
            messagebox.showerror("Movie", str(error))
            return
        first, n = self.first_image.get(), self.n_images.get()
        if not 0 <= first < len(paths) - 1:
            messagebox.showerror("Movie", "first image must be between 0 and {} (the movie has {} images).".format(
                len(paths) - 2, len(paths)))
            return
        paths = paths[first:first + n] if n > 0 else paths[first:]
        self.paths = paths
        self.stack = self.mean = self.results = self.trajectory = self.fit = None
        self.validations, self.generated = {}, None
        for button in (self.compute_button, self.save_button, self.validation_button,
                       self.suggestion_button, self.generate_button):
            button.config(state=tk.DISABLED)

        def work():
            stack = tc.load_movie(paths, self.progress("reading images"))
            mean = tc.mean_hologram(paths, self.progress("mean hologram"))
            return stack, mean
        self.run(work, self.loading_done)

    def loading_done(self, result):
        self.stack, self.mean = result
        T, ny, nx = self.stack.shape
        first = self.first_image.get()
        self.status.config(text="images {} to {} of the movie loaded ({} images {} x {}, {}, {:.1f} GB in memory), "
                                "from {} to {}".format(first, first + T - 1, T, nx, ny, self.stack.dtype,
                                                       self.stack.nbytes / 1e9, os.path.basename(self.paths[0]),
                                                       os.path.basename(self.paths[-1])))
        self.slider.config(to=T - 1)
        self.show_image()
        self.plot_validation()          # the curves of the previous movie are gone
        self.plot_generation()

    def start_correlation(self):
        stack, mean = self.stack, self.mean
        pairs, n_lags = self.pairs.get(), self.n_lags.get()

        def work():
            res = tc.temporal_correlation(stack, mean, pairs, n_lags, self.progress("lag"))
            traj = tc.background_trajectory(stack, mean, progress=self.progress("background trajectory"))
            return res, traj
        self.run(work, self.correlation_done)

    def correlation_done(self, result):
        self.results, self.trajectory = result
        self.fit = tc.fit_D(self.results["tau"], self.results["D"], self.results["pairs"])
        self.status.config(text="correlation computed ({} lags)".format(len(self.results["tau"])))
        self.plot_correlation()
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert(tk.END, tc.summary(self.results, self.trajectory))
        # proposals for step 2: exclude images t - W_min to t + W_min (the bacteria of t have left after
        # W_min images), window up to W_max; the validation curve will decide
        if self.fit is not None:
            T = self.stack.shape[0]
            excluded = 2 * int(round(self.fit["W_min"])) + 1
            self.excluded.set(excluded)
            w = self.fit["W_max"] or T
            self.window.set(int(max(excluded + 2, min(w, T))) // 2 * 2 + 1)
        self.save_button.config(state=tk.NORMAL)

    def save(self):
        path = filedialog.asksaveasfilename(title="Base name of the files", defaultextension=".csv",
                                            initialfile=os.path.basename(self.directory) + "_correlation.csv")
        if not path:
            return
        base = os.path.splitext(path)[0]
        pd.DataFrame(self.results).to_csv(base + ".csv", index=False)
        t, dy, dx, height = self.trajectory
        pd.DataFrame({"image": t, "dy_px": dy, "dx_px": dx, "peak": height}).to_csv(
            base + "_trajectory.csv", index=False)
        self.figure.savefig(base + ".png", dpi=120)
        if self.validations:
            rows = [dict(type=typ, excluded=g, window=w, deviation=e)
                    for typ, (ws, es, g) in self.validations.items()
                    for w, e in zip(ws, es)]
            pd.DataFrame(rows).to_csv(base + "_validation.csv", index=False)
            self.validation_figure.savefig(base + "_validation.png", dpi=120)
        with open(base + "_summary.txt", "w", encoding="utf-8") as f:
            f.write("movie: {}\n{}\n".format(self.directory, tc.summary(self.results, self.trajectory)))
        self.status.config(text="saved: {}.csv, .png, _summary.txt ...".format(base))

    # ------------------------------------------------------------------ step 2
    def start_validation(self):
        stack, typ = self.stack, self.background_type.get()
        excluded, n = self.excluded.get(), self.validation_images.get()
        n_windows = max(self.validation_windows.get(), 2)
        # image t must never be in its own background: the division would erase part of its noise, the
        # more so as W is short, and the curve would favour short windows. With 0 (no exclusion), the
        # validation therefore excludes image t alone, and says that this is not enough.
        excluded = max(excluded, 1)
        # the median keeps the whole window on the GPU: limited to 1001 images
        windows = sb.windows_to_test(stack.shape[0], excluded, n_windows,
                                     max_window=1001 if typ == "median" else None)

        def work():
            return typ, excluded, sb.validation_curve(stack, windows, typ, excluded, n,
                                                      self.progress("validation " + typ))
        self.run(work, self.validation_done)

    def validation_done(self, result):
        typ, excluded, (windows, deviations) = result
        self.validations[typ] = (windows, deviations, sb.excluded_count(excluded))
        best = int(windows[np.argmin(deviations)])
        note = ""
        if self.excluded.get() < 1:
            note = (" - validated excluding image t alone: its neighbours contain nearly the same bacteria, "
                    "which favours short windows; exclude more images for a reliable suggestion")
        self.suggestion_label.config(text="{}: suggested window W = {} (residual standard deviation {:.5f}){}".format(
            typ, best, deviations.min(), note))
        self.status.config(text="validation curve computed ({})".format(typ))
        self.plot_validation()

    def use_suggestion(self):
        typ = self.background_type.get()
        if typ not in self.validations:
            messagebox.showinfo("Suggestion", "Compute the validation curve of the {} type first.".format(typ))
            return
        windows, deviations, _ = self.validations[typ]
        self.window.set(int(windows[np.argmin(deviations)]))

    def start_generation(self):
        save_cleaned, save_backgrounds = self.save_cleaned.get(), self.save_backgrounds.get()
        if not (save_cleaned or save_backgrounds):
            messagebox.showwarning("Generate", "Tick the cleaned movie, the background(s), or both.")
            return
        mode, typ = self.generate_mode.get(), self.generate_type.get()
        w, ex, n_lags = self.window.get(), self.excluded.get(), self.n_lags.get()

        # which images: the loaded ones (already in memory), or read from the movie directory
        stack = None
        if self.generate_range.get() == "loaded":
            if self.stack is None:
                messagebox.showwarning("Generate", "No images loaded: choose 'whole movie' or 'images from', "
                                                   "or load a movie first.")
                return
            paths, stack = self.paths, self.stack
        else:
            paths = tc.list_movie(self.directory)
            if self.generate_range.get() == "range":
                first, n = self.generate_first.get(), self.generate_count.get()
                if not 0 <= first < len(paths) - 1:
                    messagebox.showerror("Generate", "first image must be between 0 and {} (the movie has {} "
                                                     "images).".format(len(paths) - 2, len(paths)))
                    return
                paths = paths[first:first + n] if n > 0 else paths[first:]
        first_image = np.asarray(Image.open(paths[0]))       # image size, for the disk and memory estimates
        T, image_mb = len(paths), first_image.size * 4 / 1e6
        if mode == "sliding" and ex // 2 >= w // 2 and ex > 0:
            messagebox.showerror("Generate", "Window {} too short for {} excluded images.".format(w, ex))
            return

        directory = filedialog.askdirectory(title="Output directory")
        if not directory:
            return
        def size(mb):
            return "{:.1f} GB".format(mb / 1e3) if mb >= 1e3 else "{:.0f} MB".format(mb)
        written = []
        if save_cleaned:
            bmp = self.cleaned_format.get() == "8-bit BMP"   # one byte per pixel instead of four
            written.append("cleaned movie as {} {}".format("8-bit BMP" if bmp else "float TIF",
                                                          size(T * image_mb / (4 if bmp else 1))))
        if save_backgrounds:
            written.append("backgrounds as float TIF {}".format(size(T * image_mb)) if mode == "sliding"
                           else "background.tif {}".format(size(image_mb)))
        reading = "" if stack is not None else "\nThe images are read into memory first ({}).".format(
            size(T * first_image.nbytes / 1e6))
        if not messagebox.askyesno("Generate", "{} images, {} to {}.\nWritten: {}.{}\nContinue?".format(
                T, os.path.basename(paths[0]), os.path.basename(paths[-1]), ", ".join(written), reading)):
            return
        if mode == "global":
            label = "global {} background".format(typ)
        else:
            label = "sliding {} background (W = {}, {} excluded)".format(typ, w, sb.excluded_count(ex))

        cleaned_format = "bmp" if self.cleaned_format.get() == "8-bit BMP" else "tif"

        def work():
            images = stack if stack is not None else tc.load_movie(paths, self.progress("reading images"))
            _, outputs = sb.generate_movie(images, paths, directory, typ, mode, w, ex, save_cleaned,
                                           save_backgrounds, cleaned_format, self.progress("generating"))
            # D(tau) before (divided by the arithmetic mean of these images) and after (cleaned movie read
            # back from disk and decoded to I / background; 10 pairs per lag, each image is read from disk)
            mean = cp.asnumpy(sb.global_background(images, "arithmetic"))
            before = tc.temporal_correlation(images, mean, 10, n_lags, self.progress("lag (movie / mean)"))
            after = None
            if save_cleaned:
                after = tc.temporal_correlation(sb.CleanedMovie(outputs), np.ones(mean.shape, np.float32), 10,
                                                n_lags, self.progress("lag (cleaned movie)"))
            return dict(before=before, after=after, label=label, images=T, directory=directory)
        self.run(work, self.generation_done)

    def generation_done(self, result):
        self.generated = result      # the residual of every image is in residual_per_image.csv
        self.status.config(text="{} images written to {} ({})".format(result["images"], result["directory"],
                                                                      result["label"]))
        self.plot_generation()

    # ------------------------------------------------------------------ computing in a separate thread
    def progress(self, step):
        """Function (i, n, detail) to hand to the computation: it posts the progress to the message queue."""
        return lambda i, n, detail="": self.messages.put(("progress", step, i, n, detail))

    def run(self, work, then):
        """Run work() in a separate thread (the interface stays responsive), then then(result)."""
        self.buttons_enabled(False)

        def thread():
            try:
                self.messages.put(("done", then, work()))
            except Exception as error:           # show the error instead of freezing the interface
                self.messages.put(("error", None, error))
        threading.Thread(target=thread, daemon=True).start()

    def buttons_enabled(self, enabled):
        """During a computation everything is greyed out; afterwards each button according to what is computed."""
        state = lambda condition: tk.NORMAL if (enabled and condition) else tk.DISABLED
        self.load_button.config(state=state(True))
        self.compute_button.config(state=state(self.stack is not None))
        for button in (self.validation_button, self.suggestion_button):
            button.config(state=state(self.stack is not None))
        # Generate reads the images itself: a chosen directory with images is enough
        self.generate_button.config(state=state(self.directory_has_images))

    def read_messages(self):
        try:
            while True:
                message = self.messages.get_nowait()
                if message[0] == "progress":
                    _, step, i, n, detail = message
                    self.progress_bar.config(maximum=n, value=i)
                    self.status.config(text="{} {} / {}{}".format(step, i, n, " ({})".format(detail) if detail else ""))
                    continue
                if message[0] == "done":
                    message[1](message[2])
                else:
                    messagebox.showerror("Error", str(message[2]))
                self.buttons_enabled(True)
        except queue.Empty:
            pass
        self.root.after(100, self.read_messages)

    # ------------------------------------------------------------------ display
    def plot_correlation(self):
        r = self.results
        tau = r["tau"]
        few = r["pairs"] < 5                        # fewer than 5 pairs: unreliable points
        (a1, a2), (a3, a4) = self.axes
        for axis in (a1, a2, a3, a4):
            axis.clear()
            axis.grid(alpha=0.3)

        self.shift_axis.clear()
        for axis, key in ((a1, "D"), (a2, "C")):
            values = r[key]
            axis.plot(tau, values, "-", color="black", label="measured (filled: >= 5 pairs, hollow: < 5)")
            axis.plot(tau[~few], values[~few], "o", ms=4, color="black")
            axis.plot(tau[few], values[few], "o", ms=4, color="black", mfc="none")
        a1.set_xscale("log")
        a1.set_yscale("log")
        a2.set_xscale("log")
        fit = self.fit
        if fit is not None:
            x = np.geomspace(1, tau[-1], 200)
            a1.plot(x, fit["model"](x, fit["D0"], fit["A"], fit["tau_b"], fit["s"]), ":", color="grey",
                    label="fit D0 + A (1 - exp(-tau / tau_b)) + s tau")
            for name, w in (("W_min", fit["W_min"]), ("W_max", fit["W_max"])):
                if w and w <= tau[-1]:
                    a1.axvline(w, color="grey", lw=0.8)
                    a1.annotate("{} = {:.0f}".format(name, w), (w, a1.get_ylim()[0]), xytext=(3, 8),
                                textcoords="offset points", rotation=90)
        a1.set_xlabel("lag tau (images)")
        a1.set_ylabel("D(tau) = mean of [dI(t+tau) - dI(t)]^2")
        a1.set_title("Squared difference of the images divided by the mean")
        a1.legend(fontsize=8)
        a2.axhline(0, color="grey", lw=0.8)
        a2.set_xlabel("lag tau (images)")
        a2.set_ylabel("C(tau)")
        a2.set_title("Correlation (biased by the global mean)")
        a2.legend(fontsize=8)

        peak_line, = a3.semilogx(tau, r["peak"], "o-", ms=4, color="black", label="peak height (left axis)")
        shift_line, = self.shift_axis.semilogx(tau, r["shift_rms"], "s--", ms=4, color="tab:orange",
                                               label="rms shift of the peak (right axis)")
        a3.set_xlabel("lag tau (images)")
        a3.set_ylabel("cross-correlation peak height")
        self.shift_axis.set_ylabel("rms shift of the peak (px)", color="tab:orange")
        self.shift_axis.yaxis.set_label_position("right")     # clear() puts it back on the left
        a3.set_title("Cross-correlation of the raw images I(t) and I(t+tau)")
        a3.legend(handles=[peak_line, shift_line], fontsize=8)

        t, dy, dx, _ = self.trajectory
        a4.plot(t, dy, "-", label="dy (rows)")
        a4.plot(t, dx, "--", label="dx (columns)")
        a4.set_xlabel("image")
        a4.set_ylabel("displacement relative to the mean (px)")
        a4.set_title("Background trajectory")
        a4.legend(fontsize=8)
        self.figure.tight_layout()
        self.canvas.draw()

    def plot_validation(self):
        axis = self.validation_axis
        axis.clear()
        axis.grid(alpha=0.3)
        for typ, (windows, deviations, excluded) in self.validations.items():
            line, = axis.semilogx(windows, deviations, TYPE_STYLES[typ], ms=4,
                                  label="{} ({} excluded)".format(typ, excluded))
            k = int(np.argmin(deviations))
            axis.plot(windows[k], deviations[k], "*", ms=14, color=line.get_color())
        axis.set_xlabel("window W (images)")
        axis.set_ylabel("residual standard deviation")
        axis.set_title("Cross-validation (star: minimum)")
        if self.validations:
            axis.legend(fontsize=8)
        else:
            self.empty_panel_text(axis, "Filled by 'Validation curve'\n(one curve per background type)")
        self.validation_figure.tight_layout()
        self.validation_canvas.draw()

    def plot_generation(self):
        axis = self.generate_axis
        axis.clear()
        axis.grid(alpha=0.3)
        g = self.generated
        if g is None:
            self.empty_panel_text(axis, "Filled by 'Generate...'\n"
                                        "(the curve after needs 'cleaned movie' ticked)")
        else:
            axis.loglog(g["before"]["tau"], g["before"]["D"], "o-", ms=4,
                        label="movie / arithmetic mean of these images")
            if g["after"] is not None:
                axis.loglog(g["after"]["tau"], g["after"]["D"], "s--", ms=4, label="movie / " + g["label"])
            axis.legend(fontsize=8)
            axis.set_title("D(tau) before and after, {} images".format(g["images"]))
        axis.set_xlabel("lag tau (images)")
        axis.set_ylabel("D(tau)")
        self.generate_figure.tight_layout()
        self.generate_canvas.draw()

    @staticmethod
    def empty_panel_text(axis, text):
        """Grey text in the middle of a panel, saying which button fills it."""
        axis.text(0.5, 0.5, text, transform=axis.transAxes, ha="center", va="center", color="grey", fontsize=9)

    def sliding_background_of(self, t):
        """Sliding background of image t (cupy), with the settings of the "Sliding background" tab."""
        indices = sb.window_indices(t, self.stack.shape[0], self.window.get(), self.excluded.get())
        return sb.background_from_images(self.stack, indices, self.background_type.get())

    def show_image(self):
        """Draw the image t chosen by the slider, in the chosen mode: one panel, or two side by side."""
        if self.stack is None:
            return
        t = int(round(float(self.slider.get())))
        mode = self.image_mode.get()
        settings = "{}, W = {}, {} excluded".format(self.background_type.get(), self.window.get(),
                                                   sb.excluded_count(self.excluded.get()))
        d_mean = cp.asarray(self.mean)
        try:
            d_background = self.sliding_background_of(t) if "sliding background" in mode else None
        except Exception as error:
            messagebox.showerror("Sliding background", str(error))
            return

        # panels: (image, title, symmetric grey scale around 0?)
        if mode == "raw":
            panels = [(self.stack[t], "raw", False)]
        elif mode == "mean hologram":
            panels = [(self.mean, "mean hologram of the loaded images", False)]
        elif mode == "sliding background":
            panels = [(cp.asnumpy(d_background), "sliding background ({})".format(settings), False)]
        elif mode == "divided by the mean - 1":
            panels = [(cp.asnumpy(cp.asarray(self.stack[t], dtype=cp.float32) / d_mean - 1),
                       "divided by the mean - 1", True)]
        elif mode == "divided by the sliding background - 1":
            panels = [(cp.asnumpy(cp.asarray(self.stack[t], dtype=cp.float32) / d_background - 1),
                       "divided by the sliding background - 1 ({})".format(settings), True)]
        elif mode.startswith("difference of the backgrounds"):
            panels = [(cp.asnumpy((d_background - d_mean) / d_mean),
                       "(sliding background - mean) / mean ({})".format(settings), True)]
        elif mode.startswith("difference of the results"):
            d_image = cp.asarray(self.stack[t], dtype=cp.float32)
            panels = [(cp.asnumpy(d_image / d_background - d_image / d_mean),
                       "I / sliding background - I / mean ({})".format(settings), True)]
        else:   # side by side
            d_image = cp.asarray(self.stack[t], dtype=cp.float32)
            panels = [(cp.asnumpy(d_image / d_mean - 1), "divided by the mean - 1", True),
                      (cp.asnumpy(d_image / d_background - 1),
                       "divided by the sliding background - 1\n({})".format(settings), True)]

        # same grey scale for every panel: +/- 3 standard deviations of the first one
        s = 3 * panels[0][0].std()

        # keep the zoom when only the image changes (same number of panels)
        old_axes = self.image_figure.get_axes()
        zoom = (old_axes[0].get_xlim(), old_axes[0].get_ylim()) if len(old_axes) == len(panels) else None
        self.image_figure.clear()
        axes = self.image_figure.subplots(1, len(panels), sharex=True, sharey=True, squeeze=False)[0]
        for axis, (image, title, symmetric) in zip(axes, panels):
            if symmetric:
                axis.imshow(image, cmap="gray", vmin=-s, vmax=s)
                title += "\nstandard deviation {:.4f}".format(image.std())
            else:
                axis.imshow(image, cmap="gray")
            axis.set_title(title, fontsize=10)
        self.image_figure.suptitle("image {} ({})".format(t, os.path.basename(self.paths[t])), fontsize=11)
        if zoom is not None:
            axes[0].set_xlim(zoom[0])
            axes[0].set_ylim(zoom[1])
        self.image_figure.tight_layout()
        self.image_canvas.draw_idle()
        self.image_label.config(text="image {} / {} ({})".format(t, self.stack.shape[0] - 1,
                                                                os.path.basename(self.paths[t])))

if __name__ == "__main__":
    root = tb.Window(themename="superhero")
    MeanWindow(root)
    root.mainloop()
