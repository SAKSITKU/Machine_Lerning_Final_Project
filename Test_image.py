"""
🎸 Guitar Chord Predictor — MULTI IMAGE
ต้องติดตั้ง: pip install mediapipe opencv-python joblib scikit-learn numpy pillow
"""

import cv2
import numpy as np
import mediapipe as mp
import joblib
import json
import os
import threading
import time
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk

# ─── CONFIG ──────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, 'rf_model_Fi.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler_Fi.pkl')
LE_PATH     = os.path.join(BASE_DIR, 'label_encoder.pkl')
FEAT_PATH   = os.path.join(BASE_DIR, 'feature_names.json')

CHORD_COLORS_HEX = {
    'A': '#00D4FF', 'B': '#FF6B6B', 'C': '#FFD93D',
    'D': '#6BCB77', 'E': '#845EC2', 'F': '#FF9671', 'G': '#F9F871',
}
CHORD_COLORS_BGR = {
    'A': (255,212,0),   'B': (107,107,255), 'C': (61,217,255),
    'D': (119,203,107), 'E': (194,94,132),  'F': (113,150,255), 'G': (113,248,249),
}
BG        = '#0a0a14'
BG2       = '#0d0d1a'
BG3       = '#12122a'
ACCENT    = '#00D4FF'
CARD_W    = 220
CARD_H    = 260
GRID_COLS = 4
PAD       = 12

# ─── LOAD MODEL ──────────────────────────────────────────
print("Loading model...")
rf = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
le = joblib.load(LE_PATH)
with open(FEAT_PATH) as f:
    feature_names = json.load(f)
print(f"✅ Model loaded | Classes: {rf.classes_}")

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

# ─── NORMALIZE ───────────────────────────────────────────
def normalize_landmarks(raw_landmarks):
    kp = [(lm.x, lm.y) for lm in raw_landmarks]
    wx, wy = kp[0]
    kp = [(x - wx, y - wy) for x, y in kp]
    scale = np.sqrt(kp[9][0]**2 + kp[9][1]**2) + 1e-6
    kp = [(x / scale, y / scale) for x, y in kp]
    return kp

# ─── FEATURE BUILDER ─────────────────────────────────────
def build_features(landmarks):

    kp = normalize_landmarks(landmarks)

    feats = []

    for x, y in kp:
        feats.append(x)
        feats.append(y)

    return np.array(feats).reshape(1, -1)

# ─── PREDICTOR ───────────────────────────────────────────
def predict_from_image(img_path):
    """Returns (chord, confidence, annotated_bgr) or (None, 0, original_bgr)"""
    img_bgr = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        return None, 0, None

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    with mp_hands.Hands(static_image_mode=True, max_num_hands=1,
                        min_detection_confidence=0.5) as hands:
        result = hands.process(img_rgb)
        annotated = img_bgr.copy()

        if not result.multi_hand_landmarks:
            return None, 0, annotated

        lm = result.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(
            annotated, lm, mp_hands.HAND_CONNECTIONS,
            mp_styles.get_default_hand_landmarks_style(),
            mp_styles.get_default_hand_connections_style(),
        )
        X = build_features(lm.landmark)

        # ใช้ scaler ก่อน
        X_scaled = scaler.transform(X)

        pred   = rf.predict(X_scaled)[0]
        proba  = rf.predict_proba(X_scaled)[0]
        chord  = pred
        conf   = proba.max() * 100
        return chord, conf, annotated

# ─── MAKE THUMBNAIL ──────────────────────────────────────
def make_card_image(img_bgr, chord, conf, thumb_w=CARD_W, thumb_h=CARD_W):
    """Resize image to thumbnail with chord label overlay"""
    if img_bgr is None:
        blank = np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8)
        blank[:] = (20, 20, 40)
        cv2.putText(blank, "ERROR", (thumb_w//2-40, thumb_h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80,80,100), 2)
        return blank

    h, w = img_bgr.shape[:2]
    scale = min(thumb_w/w, thumb_h/h)
    nw, nh = int(w*scale), int(h*scale)
    resized = cv2.resize(img_bgr, (nw, nh))

    # Pad to exact size
    canvas = np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8)
    canvas[:] = (15, 15, 30)
    y0 = (thumb_h - nh) // 2
    x0 = (thumb_w - nw) // 2
    canvas[y0:y0+nh, x0:x0+nw] = resized

    # Chord overlay bar at bottom
    color_bgr = CHORD_COLORS_BGR.get(chord, (180,180,180)) if chord else (60,60,80)
    cv2.rectangle(canvas, (0, thumb_h-36), (thumb_w, thumb_h), (8,8,20), -1)
    if chord:
        cv2.putText(canvas, chord, (10, thumb_h-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color_bgr, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{conf:.0f}%", (thumb_w-62, thumb_h-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1, cv2.LINE_AA)
    else:
        cv2.putText(canvas, "No hand", (10, thumb_h-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80,80,100), 1, cv2.LINE_AA)
    return canvas

# ─── MAIN APP ────────────────────────────────────────────
class MultiImageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🎸 Guitar Chord Predictor — Multi Image")
        self.root.configure(bg=BG)
        self.root.geometry('1200x750')
        self.root.minsize(900, 600)

        self.image_paths  = []   # all loaded paths
        self.results      = {}   # path -> (chord, conf, annotated_bgr)
        self.card_imgs    = {}   # path -> PhotoImage (thumbnail)
        self.selected_path = None
        self._build_ui()

    # ── UI BUILD ─────────────────────────────────────────
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg='#080810', height=56)
        hdr.pack(fill='x')
        hdr.pack_propagate(False)
        tk.Label(hdr, text="🎸  GUITAR CHORD PREDICTOR",
                 font=('Courier New', 17, 'bold'), fg=ACCENT, bg='#080810').pack(side='left', padx=20, pady=10)
        tk.Label(hdr, text="Multi-Image Mode",
                 font=('Courier New', 10), fg='#333366', bg='#080810').pack(side='left', pady=18)

        # Toolbar
        toolbar = tk.Frame(self.root, bg='#0c0c1e', height=48)
        toolbar.pack(fill='x')
        toolbar.pack_propagate(False)

        def btn(parent, text, cmd, fg):
            b = tk.Button(parent, text=text, command=cmd,
                          font=('Courier New', 9, 'bold'),
                          bg='#14142a', fg=fg, activebackground='#1e1e3a',
                          activeforeground=fg, relief='flat', cursor='hand2',
                          padx=14, pady=6, bd=0)
            b.pack(side='left', padx=4, pady=6)
            return b

        btn(toolbar, "📂  Add Images",    self.add_images,    ACCENT)
        btn(toolbar, "📁  Add Folder",    self.add_folder,    '#845EC2')
        btn(toolbar, "🗑  Clear All",     self.clear_all,     '#FF6B6B')
        btn(toolbar, "▶  Run All",        self.run_all,       '#6BCB77')
        btn(toolbar, "💾  Export CSV",    self.export_csv,    '#FFD93D')

        self.progress_var = tk.DoubleVar()
        self.pbar = ttk.Progressbar(toolbar, variable=self.progress_var,
                                    maximum=100, length=180, mode='determinate')
        self.pbar.pack(side='left', padx=12, pady=14)

        self.status_var = tk.StringVar(value="Add images to start")
        tk.Label(toolbar, textvariable=self.status_var,
                 font=('Courier New', 8), fg='#444466', bg='#0c0c1e').pack(side='left', padx=4)

        # Summary bar
        self.summary_frame = tk.Frame(self.root, bg='#0c0c1e', height=36)
        self.summary_frame.pack(fill='x')
        self.summary_labels = {}
        for cls in le.classes_:
            lbl = tk.Label(self.summary_frame, text=f"{cls}: 0",
                           font=('Courier New', 9, 'bold'),
                           fg=CHORD_COLORS_HEX.get(cls,'#fff'), bg='#0c0c1e')
            lbl.pack(side='left', padx=10, pady=8)
            self.summary_labels[cls] = lbl
        self.summary_labels['none'] = tk.Label(
            self.summary_frame, text="No hand: 0",
            font=('Courier New', 9), fg='#444466', bg='#0c0c1e')
        self.summary_labels['none'].pack(side='left', padx=10)

        # Body: grid left, detail right
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill='both', expand=True)

        # ── Grid panel (scrollable)
        grid_outer = tk.Frame(body, bg=BG2)
        grid_outer.pack(side='left', fill='both', expand=True)

        self.canvas_scroll = tk.Canvas(grid_outer, bg=BG2, highlightthickness=0)
        vbar = tk.Scrollbar(grid_outer, orient='vertical', command=self.canvas_scroll.yview)
        self.canvas_scroll.configure(yscrollcommand=vbar.set)
        vbar.pack(side='right', fill='y')
        self.canvas_scroll.pack(side='left', fill='both', expand=True)

        self.grid_frame = tk.Frame(self.canvas_scroll, bg=BG2)
        self.grid_window = self.canvas_scroll.create_window(
            (0, 0), window=self.grid_frame, anchor='nw')

        self.grid_frame.bind('<Configure>', self._on_grid_resize)
        self.canvas_scroll.bind('<Configure>', self._on_canvas_resize)
        self.canvas_scroll.bind('<MouseWheel>', lambda e: self.canvas_scroll.yview_scroll(-1*(e.delta//120), 'units'))

        # Empty state label
        self.empty_label = tk.Label(self.grid_frame,
                                    text="📂  Click 'Add Images' or 'Add Folder' to get started",
                                    font=('Courier New', 12), fg='#222244', bg=BG2)
        self.empty_label.grid(row=0, column=0, padx=40, pady=80)

        # ── Detail panel (right)
        detail = tk.Frame(body, bg=BG, width=260)
        detail.pack(side='right', fill='y')
        detail.pack_propagate(False)

        tk.Label(detail, text="SELECTED", font=('Courier New', 8, 'bold'),
                 fg='#333355', bg=BG).pack(anchor='w', padx=12, pady=(12,4))

        # Preview
        self.preview_canvas = tk.Canvas(detail, bg=BG2, width=236, height=180,
                                        highlightthickness=1, highlightbackground='#1a1a2e')
        self.preview_canvas.pack(padx=12, pady=4)
        self.preview_canvas.create_text(118, 90, text="Select an image",
                                        font=('Courier New', 9), fill='#333355')

        # Chord big label
        self.det_chord = tk.Label(detail, text="—", font=('Courier New', 64, 'bold'),
                                  fg='#222244', bg=BG)
        self.det_chord.pack(pady=(4,0))
        self.det_conf  = tk.Label(detail, text="", font=('Courier New', 10),
                                  fg='#444466', bg=BG)
        self.det_conf.pack()
        self.det_file  = tk.Label(detail, text="", font=('Courier New', 7),
                                  fg='#333355', bg=BG, wraplength=240)
        self.det_file.pack(pady=(2,8))

        # Prob bars
        tk.Label(detail, text="ALL CHORDS", font=('Courier New', 7, 'bold'),
                 fg='#333355', bg=BG).pack(anchor='w', padx=14)
        self.bar_widgets = {}
        for cls in le.classes_:
            row = tk.Frame(detail, bg=BG)
            row.pack(fill='x', padx=12, pady=1)
            tk.Label(row, text=cls, font=('Courier New', 9, 'bold'), width=2,
                     fg=CHORD_COLORS_HEX.get(cls,'#fff'), bg=BG).pack(side='left')
            bar_bg = tk.Frame(row, bg='#111122', height=14, width=160)
            bar_bg.pack(side='left', padx=3)
            bar_bg.pack_propagate(False)
            bar_fill = tk.Frame(bar_bg, bg='#222244', height=14)
            bar_fill.place(x=0, y=0, relheight=1, width=0)
            pct = tk.Label(row, text="0%", font=('Courier New', 7),
                           fg='#444466', bg=BG, width=4)
            pct.pack(side='left')
            self.bar_widgets[cls] = (bar_fill, pct, bar_bg)

        tk.Button(detail, text="💾  Save Annotated", command=self.save_selected,
                  font=('Courier New', 9, 'bold'), bg='#1a2e1a', fg='#6BCB77',
                  activebackground='#2a4e2a', relief='flat', cursor='hand2',
                  pady=6).pack(fill='x', padx=12, pady=8)

    # ── GRID HELPERS ─────────────────────────────────────
    def _on_grid_resize(self, event):
        self.canvas_scroll.configure(scrollregion=self.canvas_scroll.bbox('all'))

    def _on_canvas_resize(self, event):
        self.canvas_scroll.itemconfig(self.grid_window, width=event.width)

    def _refresh_grid(self):
        for w in self.grid_frame.winfo_children():
            w.destroy()

        if not self.image_paths:
            self.empty_label = tk.Label(self.grid_frame,
                                        text="📂  Click 'Add Images' or 'Add Folder' to get started",
                                        font=('Courier New', 12), fg='#222244', bg=BG2)
            self.empty_label.grid(row=0, column=0, padx=40, pady=80)
            return

        for idx, path in enumerate(self.image_paths):
            row, col = divmod(idx, GRID_COLS)
            self._make_card(path, row, col)

    def _make_card(self, path, row, col):
        chord, conf, annotated = self.results.get(path, (None, 0, None))
        pending = path not in self.results

        card = tk.Frame(self.grid_frame, bg=BG3, bd=0,
                        highlightthickness=2,
                        highlightbackground='#1a1a2e' if path != self.selected_path else ACCENT)
        card.grid(row=row, column=col, padx=PAD//2, pady=PAD//2, sticky='nw')
        card.bind('<Button-1>', lambda e, p=path: self._select(p))

        if pending:
            # Show placeholder while not yet processed
            placeholder = tk.Label(card, text="⏳", font=('Arial', 28),
                                   bg=BG3, fg='#222244',
                                   width=CARD_W//14, height=CARD_W//28)
            placeholder.pack()
            placeholder.bind('<Button-1>', lambda e, p=path: self._select(p))
            fname_lbl = tk.Label(card, text=os.path.basename(path)[:22],
                                 font=('Courier New', 7), fg='#333355', bg=BG3,
                                 wraplength=CARD_W-10)
            fname_lbl.pack(pady=(0,4))
            fname_lbl.bind('<Button-1>', lambda e, p=path: self._select(p))
        else:
            # Thumbnail
            img_for_thumb = annotated if annotated is not None else None
            card_img = make_card_image(img_for_thumb, chord, conf, CARD_W, CARD_W-40)
            card_rgb = cv2.cvtColor(card_img, cv2.COLOR_BGR2RGB)
            pil_img  = Image.fromarray(card_rgb)
            tk_img   = ImageTk.PhotoImage(pil_img)
            self.card_imgs[path] = tk_img  # keep reference

            img_lbl = tk.Label(card, image=tk_img, bg=BG3, cursor='hand2')
            img_lbl.pack()
            img_lbl.bind('<Button-1>', lambda e, p=path: self._select(p))

            # Chord badge
            color = CHORD_COLORS_HEX.get(chord, '#555577') if chord else '#333355'
            badge_text = chord if chord else "?"
            badge = tk.Label(card, text=badge_text,
                             font=('Courier New', 11, 'bold'),
                             fg=color, bg=BG3, width=CARD_W//14)
            badge.pack(pady=(2, 0))
            badge.bind('<Button-1>', lambda e, p=path: self._select(p))

            conf_lbl = tk.Label(card,
                                text=f"{conf:.0f}%" if chord else "No hand",
                                font=('Courier New', 8),
                                fg='#444466', bg=BG3)
            conf_lbl.pack(pady=(0, 4))
            conf_lbl.bind('<Button-1>', lambda e, p=path: self._select(p))

    def _select(self, path):
        self.selected_path = path
        self._refresh_grid()
        self._update_detail(path)

    def _update_detail(self, path):
        chord, conf, annotated = self.results.get(path, (None, 0, None))

        # Preview image
        self.preview_canvas.delete('all')
        img = annotated if annotated is not None else \
              cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            h, w = img.shape[:2]
            pw, ph = 236, 180
            scale = min(pw/w, ph/h)
            nw, nh = int(w*scale), int(h*scale)
            rgb = cv2.cvtColor(cv2.resize(img, (nw, nh)), cv2.COLOR_BGR2RGB)
            tk_img = ImageTk.PhotoImage(Image.fromarray(rgb))
            self._preview_tk = tk_img
            self.preview_canvas.create_image(pw//2, ph//2, anchor='center', image=tk_img)

        # Chord label
        if path not in self.results:
            self.det_chord.config(text="⏳", fg='#333355')
            self.det_conf.config(text="Not processed yet")
            self.det_file.config(text=os.path.basename(path))
            return

        color = CHORD_COLORS_HEX.get(chord, '#FF6B6B') if chord else '#FF6B6B'
        self.det_chord.config(text=chord if chord else "?", fg=color)
        self.det_conf.config(text=f"{conf:.1f}% confidence" if chord else "No hand detected",
                             fg=color)
        self.det_file.config(text=os.path.basename(path))

        # Prob bars (need proba from results)
        proba = self.results_proba.get(path)
        if proba is not None:
            for i, cls in enumerate(le.classes_):
                p = proba[i]
                bar_fill, pct_lbl, bar_bg = self.bar_widgets[cls]
                bar_bg.update_idletasks()
                max_w = bar_bg.winfo_width() or 160
                fill_w = int(p * max_w)
                c = CHORD_COLORS_HEX.get(cls,'#fff') if cls == chord else '#2a2a3a'
                bar_fill.place(x=0, y=0, relheight=1, width=fill_w)
                bar_fill.config(bg=c)
                pct_lbl.config(text=f"{p*100:.0f}%",
                               fg=CHORD_COLORS_HEX.get(cls,'#aaa') if cls == chord else '#444466')

    def _update_summary(self):
        counts = {cls: 0 for cls in le.classes_}
        counts['none'] = 0
        for path, (chord, conf, _) in self.results.items():
            if chord:
                counts[chord] = counts.get(chord, 0) + 1
            else:
                counts['none'] += 1
        for cls in le.classes_:
            self.summary_labels[cls].config(text=f"{cls}: {counts[cls]}")
        self.summary_labels['none'].config(text=f"No hand: {counts['none']}")

    # ── ACTIONS ──────────────────────────────────────────
    def add_images(self):
        paths = filedialog.askopenfilenames(
            title="Select images",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All", "*.*")]
        )
        if not paths:
            return
        new = [p for p in paths if p not in self.image_paths]
        self.image_paths.extend(new)
        self.status_var.set(f"{len(self.image_paths)} images loaded — click ▶ Run All")
        self._refresh_grid()

    def add_folder(self):
        folder = filedialog.askdirectory(title="Select folder")
        if not folder:
            return
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        new_paths = []
        for fname in sorted(os.listdir(folder)):
            if os.path.splitext(fname)[1].lower() in exts:
                full = os.path.join(folder, fname)
                if full not in self.image_paths:
                    new_paths.append(full)
        self.image_paths.extend(new_paths)
        self.status_var.set(f"{len(self.image_paths)} images loaded — click ▶ Run All")
        self._refresh_grid()

    def clear_all(self):
        self.image_paths.clear()
        self.results.clear()
        self.results_proba = {}
        self.card_imgs.clear()
        self.selected_path = None
        self.progress_var.set(0)
        self.status_var.set("Cleared")
        self._refresh_grid()
        self._update_summary()

    def run_all(self):
        if not self.image_paths:
            messagebox.showinfo("Info", "No images loaded.")
            return
        todo = [p for p in self.image_paths if p not in self.results]
        if not todo:
            messagebox.showinfo("Info", "All images already processed.")
            return

        self.results_proba = getattr(self, 'results_proba', {})

        def worker():
            total = len(todo)
            for idx, path in enumerate(todo):
                chord, conf, annotated = predict_from_image(path)
                self.results[path] = (chord, conf, annotated)

                # Store full proba for detail panel
                img_bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img_bgr is not None:
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    with mp_hands.Hands(static_image_mode=True, max_num_hands=1,
                                       min_detection_confidence=0.5) as h:
                        r = h.process(img_rgb)
                        if r.multi_hand_landmarks:
                            X = build_features(r.multi_hand_landmarks[0].landmark)
                            X_scaled = scaler.transform(X)
                            self.results_proba[path] = rf.predict_proba(X)[0]

                pct = (idx+1) / total * 100
                self.progress_var.set(pct)
                self.status_var.set(f"Processing {idx+1}/{total}: {os.path.basename(path)}")
                self.root.after(0, self._refresh_grid)
                self.root.after(0, self._update_summary)

            self.status_var.set(f"✅ Done — {total} images processed")
            self.root.after(0, self._refresh_grid)
            self.root.after(0, self._update_summary)

        threading.Thread(target=worker, daemon=True).start()

    def save_selected(self):
        if not self.selected_path:
            messagebox.showinfo("Info", "Select an image first.")
            return
        chord, conf, annotated = self.results.get(self.selected_path, (None, 0, None))
        if annotated is None:
            messagebox.showinfo("Info", "No result to save.")
            return
        out = os.path.join(BASE_DIR, f'result_{int(time.time())}.png')
        cv2.imwrite(out, annotated)
        messagebox.showinfo("Saved", f"Saved to:\n{out}")

    def export_csv(self):
        if not self.results:
            messagebox.showinfo("Info", "No results yet.")
            return
        out = os.path.join(BASE_DIR, 'batch_results.csv')
        with open(out, 'w', encoding='utf-8') as f:
            f.write("file,chord,confidence\n")
            for path, (chord, conf, _) in self.results.items():
                f.write(f"{os.path.basename(path)},{chord or 'no_hand'},{conf:.1f}\n")
        messagebox.showinfo("Exported", f"CSV saved to:\n{out}")

# ─── RUN ─────────────────────────────────────────────────
if __name__ == '__main__':
    root = tk.Tk()
    app  = MultiImageApp(root)
    root.mainloop()