"""PulpBrain v7: redesigned interface.

Same two functions as v6 (data management, prediction), same backend (database
ingestion, pre-trained models, Excel export), new front end: sidebar with a
workflow stepper, summary tiles, linked spectra / freeness plots, and an
quality-control report with per-sample breakdown and control charts.

Design rules (figure-style): data heaviest, frame lightest; one accent colour,
reserved for model output and the action that advances the workflow; measured
values and reference lines in grey; no grids, no coloured icons; every
element aligned to one left edge.

The backend is imported unchanged from GUI_v6_Facelift.py.
"""
import os
import re
import sys
from datetime import date

import numpy as np
import pandas as pd
from PyQt5.QtCore import Qt, QDate, QPointF, QRectF, QSize, QThreadPool, QCoreApplication
from PyQt5.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap, QPolygonF, QBrush
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QLineEdit, QStyledItemDelegate, QButtonGroup, QDateEdit, QFileDialog, QFrame, QGridLayout,
                             QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow, QScrollArea, QMessageBox,
                             QPushButton, QSizePolicy, QStackedWidget, QTableWidget, QTableWidgetItem,
                             QTabWidget, QTextEdit, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

try:
    import pulpbrain as backend            # public repository layout
except ImportError:
    import GUI_v6_Facelift as backend      # laboratory layout
# database, models, import/remove dialogs and prediction come from the backend module unchanged


def asset_path(name):
    """Logo files: assets/ in the public layout, the program folder in the laboratory layout."""
    f = getattr(backend, "asset", None)
    return f(name) if f else os.path.join(os.getcwd(), name)

# --------------------------------------------------------------------------- palette
INK, MUTED, SOFT = "#1F252B", "#6B7580", "#8A949C"
ACCENT, ACCENT_DARK, ACCENT_HOVER, ACCENT_TINT = "#4C628F", "#2F3F66", "#5C73A3", "#E8ECF4"
RULE, HAIRLINE, TINT = "#C9CFD6", "#EAEDF0", "#F5F6F8"
WARM = "#B5653F"  # high-side deviation
TRACE = "#B6C0D4"  # context traces: one gentle tone of the accent hue

QSS = f"""
QWidget {{ background: #FFFFFF; color: {INK}; }}
QLabel {{ background: transparent; }}
QLabel[role="title"] {{ font-size: 21pt; }}
QLabel[role="caption"] {{ color: {MUTED}; font-size: 11pt; }}
QLabel[role="value"] {{ font-size: 25pt; }}
QLabel[role="step"] {{ color: {MUTED}; }}
QLabel[role="num"], QFrame#card QLabel[role="num"] {{ background: {ACCENT_TINT}; color: {ACCENT}; border-radius: 13px; min-width: 26px; max-width: 26px;
                     min-height: 26px; max-height: 26px; qproperty-alignment: AlignCenter; }}
QLabel[role="path"] {{ color: {MUTED}; font-size: 11pt; }}
QFrame#sidebar {{ background: {TINT}; }}
QFrame#sidebar QWidget {{ background: transparent; }}
QFrame#card, QFrame#tile {{ background: {TINT}; border: none; border-radius: 10px; }}
QFrame#card QLabel, QFrame#tile QLabel {{ background: transparent; }}
QFrame#seg {{ background: {TINT}; border-radius: 8px; }}
QFrame#divider {{ background: {RULE}; max-width: 1px; min-width: 1px; }}
QPushButton {{ background: #FFFFFF; border: 1px solid {RULE}; border-radius: 6px; padding: 8px 16px; color: {INK}; }}
QPushButton:hover {{ background: {TINT}; }}
QPushButton:pressed {{ background: {HAIRLINE}; }}
QPushButton[role="primary"] {{ background: {ACCENT}; border: 1px solid {ACCENT}; color: #FFFFFF; }}
QPushButton[role="primary"]:hover {{ background: {ACCENT_HOVER}; border: 1px solid {ACCENT_HOVER}; }}
QPushButton[role="primary"]:disabled {{ background: {TRACE}; border: 1px solid {TRACE}; }}
QPushButton[role="nav"] {{ border: none; background: transparent; text-align: left; padding: 11px 14px;
                          border-radius: 8px; color: {MUTED}; }}
QPushButton[role="nav"]:hover {{ background: {HAIRLINE}; }}
QPushButton[role="nav"]:checked {{ background: {ACCENT_TINT}; color: {INK}; }}
QPushButton[role="seg"] {{ border: none; background: transparent; padding: 6px 16px; border-radius: 6px; color: {MUTED}; }}
QPushButton[role="seg"]:checked {{ background: #FFFFFF; color: {INK}; }}
QPushButton[role="chip"] {{ border: 1px solid {RULE}; background: #FFFFFF; padding: 4px 0; border-radius: 6px; color: {MUTED}; min-width: 44px; }}
QPushButton[role="chip"]:hover {{ background: {TINT}; }}
QPushButton[role="chip"]:checked {{ background: {ACCENT_TINT}; border: 1px solid {ACCENT}; color: {INK}; }}
QPushButton[role="segs"] {{ border: none; background: transparent; padding: 5px 9px; border-radius: 6px; color: {MUTED}; }}
QPushButton[role="segs"]:checked {{ background: #FFFFFF; color: {INK}; }}
QPushButton[role="help"] {{ border: 1px solid {RULE}; border-radius: 15px; min-width: 30px; max-width: 30px;
                           min-height: 30px; max-height: 30px; padding: 0; color: {MUTED}; }}
QDateEdit, QLineEdit {{ border: 1px solid {RULE}; border-radius: 6px; padding: 6px 10px; background: #FFFFFF;
                       selection-background-color: #DCE3F0; selection-color: {INK}; }}
QDateEdit::drop-down {{ border: none; width: 22px; }}
QTextEdit {{ border: none; border-radius: 8px; background: {TINT}; padding: 6px 10px; color: #3B434B; }}
QTabWidget::pane {{ border: none; border-top: 1px solid {HAIRLINE}; top: -1px; }}
QTabWidget::tab-bar {{ alignment: left; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 8px 2px; margin-right: 24px; border: none;
               border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {INK}; border-bottom: 2px solid {ACCENT}; }}
QAbstractScrollArea::corner {{ background: #FFFFFF; border: none; }}
QTableWidget {{ font-size: 12pt; border: none; background: #FFFFFF; gridline-color: transparent;
               selection-background-color: {ACCENT_TINT}; selection-color: {INK}; }}
QTableWidget::item {{ border-bottom: 1px solid {HAIRLINE}; padding: 0 6px; }}
QHeaderView {{ background: #FFFFFF; }}
QHeaderView::section {{ background: #FFFFFF; color: {MUTED}; border: none; border-bottom: 1px solid {SOFT};
                       padding: 4px 6px; font-size: 11pt; }}
QTableCornerButton::section {{ background: #FFFFFF; border: none; }}
QListWidget {{ border: none; background: #FFFFFF; outline: 0; }}
QListWidget::item {{ padding: 7px 8px; border-radius: 6px; }}
QListWidget::item:selected {{ background: {ACCENT_TINT}; color: {INK}; }}
QListWidget::item:hover:!selected {{ background: {TINT}; }}
QScrollBar:vertical {{ width: 10px; background: transparent; margin: 0; }}
QScrollBar:horizontal {{ height: 10px; background: transparent; margin: 0; }}
QScrollBar::handle {{ background: {RULE}; border-radius: 4px; min-height: 28px; min-width: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""


def apply_theme(app):
    app.setStyle("Fusion")
    app.setFont(QFont("Arial", 13))
    app.setStyleSheet(QSS)


# --------------------------------------------------------------------------- icons (drawn, monochrome)
def make_icon(kind, color=INK, size=20):
    """Line icons drawn with QPainter so they stay crisp and take the colour of their role."""
    k = 3  # supersample
    pm = QPixmap(size * k, size * k)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size * k / 20.0, size * k / 20.0)
    pen = QPen(QColor(color), 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    line = lambda x1, y1, x2, y2: p.drawLine(QPointF(x1, y1), QPointF(x2, y2))
    poly = lambda pts: p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in pts]))
    if kind == "database":
        p.drawEllipse(QRectF(4, 2.5, 12, 5))
        line(4, 5, 4, 15); line(16, 5, 16, 15)
        p.drawArc(QRectF(4, 5.5, 12, 5), 180 * 16, 180 * 16)
        p.drawArc(QRectF(4, 12.5, 12, 5), 180 * 16, 180 * 16)
    elif kind == "spectrum":
        poly([(2, 14), (5.5, 14), (7.5, 5), (10, 16), (12.5, 9), (14.5, 12.5), (18, 12.5)])
    elif kind == "target":
        p.drawEllipse(QRectF(3, 3, 14, 14)); p.drawEllipse(QRectF(6.5, 6.5, 7, 7))
        p.setBrush(QColor(color)); p.drawEllipse(QRectF(9, 9, 2, 2))
    elif kind == "plus":
        line(10, 4, 10, 16); line(4, 10, 16, 10)
    elif kind == "minus":
        line(4, 10, 16, 10)
    elif kind == "calendar":
        p.drawRoundedRect(QRectF(3, 4.5, 14, 12.5), 2, 2); line(3, 8.5, 17, 8.5); line(7, 2.5, 7, 6); line(13, 2.5, 13, 6)
    elif kind == "play":
        p.setBrush(QColor(color)); p.drawPolygon(QPolygonF([QPointF(6.5, 4), QPointF(16, 10), QPointF(6.5, 16)]))
    elif kind == "download":
        line(10, 3, 10, 12); poly([(6, 8.5), (10, 12.5), (14, 8.5)]); poly([(3.5, 13), (3.5, 16.5), (16.5, 16.5), (16.5, 13)])
    elif kind == "table":
        p.drawRoundedRect(QRectF(3, 4, 14, 12), 2, 2); line(3, 8, 17, 8); line(3, 12, 17, 12); line(8.5, 8, 8.5, 16)
    elif kind == "grid":
        for x in (3.5, 11):
            for y in (3.5, 11):
                p.drawRoundedRect(QRectF(x, y, 5.5, 5.5), 1.2, 1.2)
    elif kind == "check":
        poly([(4.5, 10.5), (8.5, 14.5), (15.5, 6)])
    elif kind == "samples":
        for i, x in enumerate((5, 10, 15)):
            line(x, 14, x, 14 - (4, 9, 6)[i])
        line(2.5, 16, 17.5, 16)
    elif kind == "rows":
        for y in (5, 10, 15):
            line(4, y, 16, y)
    elif kind == "period":
        line(3, 10, 17, 10); poly([(13.5, 6.5), (17, 10), (13.5, 13.5)]); line(3, 6, 3, 14)
    elif kind == "property":
        poly([(3, 15), (7, 9), (11, 12), (17, 4)])
    p.end()
    pm.setDevicePixelRatio(k)
    return QIcon(pm)


def pixmap_of(kind, color, size):
    return make_icon(kind, color, size).pixmap(size, size)


# --------------------------------------------------------------------------- small widgets
class Tile(QFrame):
    """Summary number with a symbol and a one-line caption."""
    def __init__(self, kind, caption):
        super().__init__()
        self.setObjectName("tile")
        v = QVBoxLayout(self); v.setContentsMargins(16, 12, 16, 12); v.setSpacing(2)
        top = QHBoxLayout(); top.setSpacing(8)
        ic = QLabel(); ic.setPixmap(pixmap_of(kind, MUTED, 16))
        cap = QLabel(caption); cap.setProperty("role", "caption")
        top.addWidget(ic); top.addWidget(cap); top.addStretch()
        self.value = QLabel("–"); self.value.setProperty("role", "value")
        v.addLayout(top); v.addWidget(self.value)

    def set(self, text):
        self.value.setText(str(text))


class Stepper(QWidget):
    """Vertical workflow tracker: filled circle = done, ringed = next."""
    ROW = 42

    def __init__(self, labels):
        super().__init__()
        self.labels, self.done = labels, [False] * len(labels)
        self.setFixedHeight(self.ROW * len(labels) + 6)

    def set_done(self, i, value=True):
        self.done[i] = value
        self.update()

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        nxt = next((i for i, d in enumerate(self.done) if not d), None)
        for i, label in enumerate(self.labels):
            cy, cx = 20 + i * self.ROW, 16
            if i < len(self.labels) - 1:
                p.setPen(QPen(QColor(ACCENT if self.done[i] else RULE), 1.6))
                p.drawLine(QPointF(cx, cy + 12), QPointF(cx, cy + self.ROW - 12))
            if self.done[i]:
                p.setPen(Qt.NoPen); p.setBrush(QColor(ACCENT)); p.drawEllipse(QPointF(cx, cy), 10, 10)
                p.setPen(QPen(QColor("white"), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)); p.setBrush(Qt.NoBrush)
                p.drawPolyline(QPolygonF([QPointF(cx - 4, cy), QPointF(cx - 1, cy + 3.2), QPointF(cx + 4.5, cy - 3)]))
            else:
                p.setPen(QPen(QColor(ACCENT if i == nxt else RULE), 1.8)); p.setBrush(QColor("white"))
                p.drawEllipse(QPointF(cx, cy), 10, 10)
                p.setPen(QColor(ACCENT if i == nxt else MUTED)); f = QFont("Arial", 11); p.setFont(f)
                p.drawText(QRectF(cx - 10, cy - 10, 20, 20), Qt.AlignCenter, str(i + 1))
            p.setPen(QColor(INK if (self.done[i] or i == nxt) else MUTED)); p.setFont(QFont("Arial", 12))
            p.drawText(QRectF(38, cy - 11, 170, 22), Qt.AlignVCenter | Qt.AlignLeft, label)


class PlotCanvas(FigureCanvas):
    def __init__(self, width=5, height=3):
        self.fig = Figure(figsize=(width, height), dpi=100, facecolor="white")  # explicit: a global rcParams figure.dpi would otherwise scale all text
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background: white;")


def style_axes(ax, small=False):
    """Frame lightest: bottom and left spines only, light grey, ~4 ticks, no grid."""
    fs = 6.5 if small else 8.5
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SOFT); ax.spines[side].set_linewidth(0.5)
    ax.tick_params(colors=SOFT, labelcolor=INK, labelsize=fs, length=2.5, width=0.5, pad=2)
    ax.xaxis.set_major_locator(MaxNLocator(3 if small else 4)); ax.yaxis.set_major_locator(MaxNLocator(3 if small else 4))
    ax.grid(False); ax.set_facecolor("white")


ACRONYMS = {"BL", "CSF", "TEA"}


def pretty(name):
    """Terse lowercase label; acronyms and colour-space names keep their case."""
    if name in ACRONYMS or "*" in name:
        return name
    if name.startswith("ZSBL"):
        return "ZSBL " + name[4:].lower()
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).replace("_", " ").lower()


def property_pairs(df):
    """(label, predicted column, measured column) for adjacent X / X_Measured columns."""
    cols = list(df.columns)
    out = []
    for i in range(1, len(cols) - 1):
        if cols[i + 1].endswith("_Measured") and not cols[i].endswith("_Measured"):
            out.append((pretty(cols[i + 1][: -len("_Measured")] if cols[i] == "Air" else cols[i]), cols[i], cols[i + 1]))
    return out


def parse_label(label):
    """'24-001-100' -> ('24-001', '100')"""
    sid, _, level = str(label).rpartition("-")
    return sid, level


class NumberDelegate(QStyledItemDelegate):
    """Right-aligned numbers with a fixed number of decimals per column.
    Display only: the stored values, sorting and exports are unchanged."""
    def __init__(self, decimals, parent=None):
        super().__init__(parent)
        self.decimals = decimals

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        v = index.data(Qt.EditRole)
        if isinstance(v, bool):
            return
        if isinstance(v, float):
            option.text = f"{v:.{self.decimals.get(index.column(), 4)}f}"
        if isinstance(v, (int, float)):
            option.displayAlignment = Qt.AlignRight | Qt.AlignVCenter


def style_table(table, df):
    """Light table: no grid, no row numbers, numbers right-aligned at a common decimal."""
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(32)
    table.setShowGrid(False)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setFocusPolicy(Qt.NoFocus)
    hdr = table.horizontalHeader()
    hdr.setHighlightSections(False)
    decimals = {}
    for j, col in enumerate(df.columns):
        series = df[col]
        if pd.api.types.is_float_dtype(series):
            d = 0
            for v in series.dropna().head(200):
                frac = f"{round(float(v), 6):.6f}".rstrip("0").split(".")[1]
                d = max(d, len(frac))
            decimals[j] = min(d, 4)
        item = table.horizontalHeaderItem(j)
        if item is not None:
            numeric = pd.api.types.is_numeric_dtype(series)
            item.setTextAlignment((Qt.AlignRight if numeric else Qt.AlignLeft) | Qt.AlignVCenter)
    table.setItemDelegate(NumberDelegate(decimals, table))
    table.resizeColumnsToContents()


def run_prediction():
    """Backend prediction without its blocking diagnostic plots.
    gui_prediction() calls plt.show() for the raw and corrected spectra, which opens windows that block
    until they are closed; the spectra are already plotted on the Data page."""
    import matplotlib.pyplot as plt
    real_show, plt.show = plt.show, (lambda *a, **k: None)
    try:
        return backend.gui_prediction()
    finally:
        plt.show = real_show
        plt.close("all")


def to_py(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, pd.Timestamp):
        return str(v)
    if hasattr(v, "item"):
        v = v.item()
    return None if (isinstance(v, float) and np.isnan(v)) else v


def fill_table(table, df):
    table.setSortingEnabled(False)
    table.clear()
    table.setRowCount(len(df)); table.setColumnCount(len(df.columns))
    table.setHorizontalHeaderLabels([str(c) for c in df.columns])
    for i, row in enumerate(df.itertuples(index=False)):
        for j, v in enumerate(row):
            it = QTableWidgetItem(); it.setData(Qt.EditRole, to_py(v)); table.setItem(i, j, it)
    style_table(table, df)
    table.setSortingEnabled(True)


def make_table():
    t = QTableWidget()
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    return t


def button(text, role="secondary", icon=None, icon_color=INK, min_w=0):
    b = QPushButton(text)
    b.setProperty("role", role)
    if icon:
        b.setIcon(make_icon(icon, "#FFFFFF" if role == "primary" else icon_color, 18)); b.setIconSize(QSize(18, 18))
    if min_w:
        b.setMinimumWidth(min_w)
    b.setCursor(Qt.PointingHandCursor)
    return b


def header(title, caption):
    box = QVBoxLayout(); box.setSpacing(2)
    t = QLabel(title); t.setProperty("role", "title")
    c = QLabel(caption); c.setProperty("role", "caption")
    box.addWidget(t); box.addWidget(c)
    return box


# --------------------------------------------------------------------------- main window
def step_card(num, title, caption_label, btn):
    """One numbered step: badge, title with a status line, action button."""
    card = QFrame(); card.setObjectName("card")
    h = QHBoxLayout(card); h.setContentsMargins(16, 14, 16, 14); h.setSpacing(14)
    badge = QLabel(str(num)); badge.setProperty("role", "num")
    col = QVBoxLayout(); col.setSpacing(2)
    t = QLabel(title); caption_label.setProperty("role", "path")
    col.addWidget(t); col.addWidget(caption_label)
    h.addWidget(badge); h.addLayout(col, 1); h.addWidget(btn)
    return card


class AddDialog7(backend.AddDialog):
    """Same import logic as v6 (folder, PulpEye file, write to database), new layout."""
    def init_ui(self):
        self.setWindowTitle("Add samples"); self.setMinimumWidth(660)
        v = QVBoxLayout(self); v.setContentsMargins(28, 24, 28, 24); v.setSpacing(14)
        v.addLayout(header("Add samples", "Import new Raman spectra and PulpEye data into the database"))
        v.addSpacing(4)
        self.output_text_1 = QLabel("No folder selected"); self.output_text_2 = QLabel("No file selected")
        b1 = button("Browse", "secondary", "database", min_w=120); b1.clicked.connect(self.get_directory_path)
        b2 = button("Browse", "secondary", "table", min_w=120); b2.clicked.connect(self.get_file_path)
        self.status3 = QLabel("Writes the new samples to the SQL database")
        b3 = button("Run", "primary", "play", min_w=120); b3.clicked.connect(self.append_data)
        v.addWidget(step_card(1, "Raman folder", self.output_text_1, b1))
        v.addWidget(step_card(2, "Master PulpEye file (.csv)", self.output_text_2, b2))
        v.addWidget(step_card(3, "Write to database", self.status3, b3))


class RemoveDialog7(backend.RemoveDialog):
    """Same removal logic as v6, new layout."""
    def init_ui(self):
        self.setWindowTitle("Remove sample"); self.setMinimumWidth(520)
        v = QVBoxLayout(self); v.setContentsMargins(28, 24, 28, 24); v.setSpacing(14)
        v.addLayout(header("Remove sample", "Deletes the sample from every table of the database"))
        v.addSpacing(4)
        row = QHBoxLayout(); row.setSpacing(10)
        prefix = QLabel("LR"); prefix.setProperty("role", "step"); prefix.setFont(QFont("Arial", 15))
        self.input_textbox = QLineEdit(); self.input_textbox.setPlaceholderText("sample number"); self.input_textbox.setMinimumHeight(40)
        self.remove_button = button("Remove", "primary", "minus", min_w=130); self.remove_button.clicked.connect(self.remove_query)
        row.addWidget(prefix); row.addWidget(self.input_textbox, 1); row.addWidget(self.remove_button)
        v.addLayout(row)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PulpBrain")
        self.resize(1360, 860)
        self.selected_pulpeye_data = self.selected_raman_data = self.results = None
        self.pairs = []
        self.threadpool = QThreadPool()

        root = QWidget(); lay = QHBoxLayout(root); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
        lay.addWidget(self.build_sidebar())
        self.pages = QStackedWidget()
        self.pages.addWidget(self.build_data_page())
        self.pages.addWidget(self.build_prediction_page())
        lay.addWidget(self.pages, 1)
        self.setCentralWidget(root)
        self.goto(0)

    # ---- sidebar
    def build_sidebar(self):
        side = QFrame(); side.setObjectName("sidebar"); side.setFixedWidth(250)
        v = QVBoxLayout(side); v.setContentsMargins(20, 26, 20, 22); v.setSpacing(4)
        word = QLabel("PulpBrain"); word.setFont(QFont("Arial", 20))
        sub = QLabel("Raman and fiber-metric\nquality prediction"); sub.setProperty("role", "caption")
        v.addWidget(word); v.addWidget(sub); v.addSpacing(26)

        self.nav = []
        for i, (text, kind) in enumerate([("Data", "database"), ("Prediction", "target")]):
            b = QPushButton("  " + text); b.setProperty("role", "nav"); b.setCheckable(True)
            b.setIconSize(QSize(20, 20)); b.setCursor(Qt.PointingHandCursor)
            b.setIcon(make_icon(kind, MUTED, 20)); b.setProperty("kind", kind)
            b.clicked.connect(lambda _, i=i: self.goto(i))
            self.nav.append(b); v.addWidget(b)

        v.addSpacing(30)
        lbl = QLabel("Workflow"); lbl.setProperty("role", "caption"); v.addWidget(lbl); v.addSpacing(6)
        self.stepper = Stepper(["Import samples", "Select samples", "Run prediction", "Save results"])
        v.addWidget(self.stepper)
        v.addStretch()

        logos = QHBoxLayout(); logos.setSpacing(14)
        for name in ("Canfor_logo.png", "UBC_logo.png"):
            l = QLabel(); l.setPixmap(QPixmap(asset_path(name)).scaledToHeight(34, Qt.SmoothTransformation))
            logos.addWidget(l)
        logos.addStretch()
        v.addLayout(logos)
        return side

    def goto(self, i):
        self.pages.setCurrentIndex(i)
        for j, b in enumerate(self.nav):
            b.setChecked(j == i)
            b.setIcon(make_icon(b.property("kind"), ACCENT if j == i else MUTED, 20))

    # ---- data page
    def build_data_page(self):
        page = QWidget(); v = QVBoxLayout(page); v.setContentsMargins(34, 28, 34, 22); v.setSpacing(16)

        top = QHBoxLayout()
        top.addLayout(header("Data", "Add instrument files, then choose the samples to predict"))
        top.addStretch()
        help_b = QPushButton("?"); help_b.setProperty("role", "help"); help_b.clicked.connect(self.show_help)
        top.addWidget(help_b, alignment=Qt.AlignTop)
        v.addLayout(top)

        # one card: edit samples | select by date
        card = QFrame(); card.setObjectName("card")
        c = QHBoxLayout(card); c.setContentsMargins(16, 12, 16, 12); c.setSpacing(10)
        self.add_btn = button("Add", "secondary", "plus", min_w=100); self.add_btn.clicked.connect(self.open_actions_dialog)
        self.rem_btn = button("Remove", "secondary", "minus", min_w=100); self.rem_btn.clicked.connect(self.open_remove_dialog)
        c.addWidget(self.add_btn); c.addWidget(self.rem_btn); c.addSpacing(10)
        div = QFrame(); div.setObjectName("divider"); div.setFixedHeight(28); c.addWidget(div); c.addSpacing(10)
        cal = QLabel(); cal.setPixmap(pixmap_of("calendar", MUTED, 20)); c.addWidget(cal)
        self.start_date_picker, self.end_date_picker = QDateEdit(), QDateEdit()
        for d in (self.start_date_picker, self.end_date_picker):
            d.setDate(QDate.currentDate()); d.setDisplayFormat("yyyy-MM-dd"); d.setCalendarPopup(True)
        fl, tl = QLabel("from"), QLabel("to"); fl.setProperty("role", "caption"); tl.setProperty("role", "caption")
        self.select_btn = button("Select samples", "primary", "check", min_w=150); self.select_btn.clicked.connect(self.pred_table)
        for w in (fl, self.start_date_picker, tl, self.end_date_picker):
            c.addWidget(w)
        c.addSpacing(6); c.addWidget(self.select_btn); c.addStretch()
        v.addWidget(card)

        # tiles
        tiles = QHBoxLayout(); tiles.setSpacing(14)
        self.t_samples, self.t_pe, self.t_ra, self.t_period = (Tile("samples", "samples"), Tile("rows", "PulpEye rows"),
                                                               Tile("spectrum", "Raman spectra"), Tile("period", "period"))
        self.t_period.value.setStyleSheet("font-size: 17pt;")  # a date span needs less size than a count
        for t in (self.t_samples, self.t_pe, self.t_ra, self.t_period):
            tiles.addWidget(t, 1)
        v.addLayout(tiles)

        # tables | plots
        body = QHBoxLayout(); body.setSpacing(24)
        self.datapan = QTabWidget()
        self.pe_table, self.ra_table = make_table(), make_table()
        self.datapan.addTab(self.pe_table, "PulpEye data"); self.datapan.addTab(self.ra_table, "Raman data")
        for t in (self.pe_table, self.ra_table):
            t.itemSelectionChanged.connect(self.draw_data_plots)
        body.addWidget(self.datapan, 11)

        plots = QVBoxLayout(); plots.setSpacing(6)
        self.spec_canvas, self.csf_canvas = PlotCanvas(), PlotCanvas()
        self.spec_ax = self.spec_canvas.fig.add_subplot(111); self.csf_ax = self.csf_canvas.fig.add_subplot(111)
        plots.addWidget(self.spec_canvas, 5); plots.addWidget(self.csf_canvas, 4)
        body.addLayout(plots, 9)
        v.addLayout(body, 1)
        self.draw_data_plots()

        # footer
        foot = QHBoxLayout(); foot.setSpacing(12)
        self.export_btn = button("Export data", "secondary", "download", min_w=130); self.export_btn.clicked.connect(self.export_data)
        self.final_output_text = QTextEdit(); self.final_output_text.setReadOnly(True); self.final_output_text.setFixedHeight(46)
        self.final_output_text.setPlaceholderText("Messages appear here")
        nxt = button("Next: prediction", "secondary", "target", ACCENT, min_w=170); nxt.clicked.connect(lambda: self.goto(1))
        foot.addWidget(self.export_btn); foot.addWidget(self.final_output_text, 1); foot.addWidget(nxt)
        v.addLayout(foot)
        return page

    def show_help(self):
        QMessageBox.information(self, "PulpBrain", "1  Import: Add new Raman and PulpEye files, or Remove a sample.\n"
                                "2  Select: choose a date range and press Select samples.\n"
                                "3  Predict: open Prediction and press Run prediction.\n"
                                "4  Save: export the predictions to Excel.")

    def selected_ids(self):
        t = self.datapan.currentWidget()
        if t is None or t.rowCount() == 0:
            return set()
        col = [t.horizontalHeaderItem(j).text() for j in range(t.columnCount())].index("SampleID")
        return {t.item(i.row(), col).text() for i in t.selectedIndexes() if t.item(i.row(), col)}

    def draw_data_plots(self):
        ids = self.selected_ids()
        # Raman spectra on a Raman-shift axis from the stored wavelength calibration
        ax = self.spec_ax; ax.clear(); style_axes(ax)
        ra = self.selected_raman_data
        if ra is not None and len(ra):
            cols = [c for c in ra.columns if c.startswith("Spectrum_")]
            Y = ra[cols].to_numpy(float); px = np.arange(len(cols))
            order = [False] * len(ra)
            for k in range(len(ra)):
                r = ra.iloc[k]
                wl = r.CCD_C0 + r.CCD_C1 * px + r.CCD_C2 * px ** 2 + r.CCD_C3 * px ** 3
                shift = 1e7 / float(r.LaserWavelength) - 1e7 / wl
                sel = r.SampleID in ids
                ax.plot(shift, Y[k], color=ACCENT if sel else TRACE, lw=1.1 if sel else 0.6, alpha=0.95 if sel else 0.55,
                        zorder=3 if sel else 2)
            live = np.where((Y > 0).any(axis=0))[0]  # trim the unilluminated pixels at the detector edge
            if len(live):
                r0 = ra.iloc[0]; wl0 = r0.CCD_C0 + r0.CCD_C1 * px + r0.CCD_C2 * px ** 2 + r0.CCD_C3 * px ** 3
                sh0 = 1e7 / float(r0.LaserWavelength) - 1e7 / wl0
                ax.set_xlim(sh0[live[0]], sh0[-1])
            ax.set_xlabel("Raman shift (cm$^{-1}$)", fontsize=8.5, color=INK); ax.set_ylabel("intensity (counts)", fontsize=8.5, color=INK)
        else:
            ax.text(0.5, 0.5, "spectra appear after Select samples", ha="center", va="center", color=MUTED, fontsize=9, transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("raman spectra" + (f" · {len(ids)} selected" if ids else ""), loc="left", fontsize=9, color=MUTED)
        self.spec_canvas.fig.subplots_adjust(left=0.13, right=0.955, top=0.88, bottom=0.2); self.spec_canvas.draw_idle()

        # freeness curves of the selected samples
        ax = self.csf_ax; ax.clear(); style_axes(ax)
        pe = self.selected_pulpeye_data
        if pe is not None and len(pe):
            d = pe[["SampleID", "Refining_Level", "CsfAvg"]].copy()
            d["Refining_Level"] = pd.to_numeric(d["Refining_Level"], errors="coerce")
            for sid, g in d.sort_values("Refining_Level").groupby("SampleID"):
                sel = sid in ids
                ax.plot(g["Refining_Level"], g["CsfAvg"], color=ACCENT if sel else TRACE, lw=1.1 if sel else 0.6,
                        alpha=0.95 if sel else 0.55, marker="o" if sel else None, ms=3.2, mec="white", mew=0.5, zorder=3 if sel else 2)
            ax.set_xlabel("refining level", fontsize=8.5, color=INK); ax.set_ylabel("CSF (mL)", fontsize=8.5, color=INK)
        else:
            ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("freeness curves", loc="left", fontsize=9, color=MUTED)
        self.csf_canvas.fig.subplots_adjust(left=0.13, right=0.955, top=0.86, bottom=0.22); self.csf_canvas.draw_idle()

    # ---- prediction page
    # ---- prediction page: report and quality control
    def build_prediction_page(self):
        page = QWidget(); v = QVBoxLayout(page); v.setContentsMargins(34, 28, 34, 22); v.setSpacing(16)
        top = QHBoxLayout()
        top.addLayout(header("Prediction report", "Predicted properties and quality-control flags for the selected samples"))
        top.addStretch()
        self.save_btn = button("Save results", "secondary", "download", min_w=140); self.save_btn.clicked.connect(self.save)
        self.run_btn = button("Run prediction", "primary", "play", min_w=170); self.run_btn.clicked.connect(self.perform_prediction)
        top.addWidget(self.save_btn); top.addSpacing(8); top.addWidget(self.run_btn)
        v.addLayout(top)

        tiles = QHBoxLayout(); tiles.setSpacing(14)
        self.p_n, self.p_ok, self.p_flag = Tile("samples", "samples predicted"), Tile("check", "within normal range"), Tile("property", "flagged for review")
        for t in (self.p_n, self.p_ok, self.p_flag):
            tiles.addWidget(t, 1)
        v.addLayout(tiles)

        bar = QHBoxLayout(); bar.setSpacing(14)
        seg = QFrame(); seg.setObjectName("seg"); sl = QHBoxLayout(seg); sl.setContentsMargins(4, 4, 4, 4); sl.setSpacing(2)
        self.seg_group = QButtonGroup(self); self.seg_group.setExclusive(True)
        for i, (text, kind) in enumerate([("Report", "grid"), ("Control chart", "property"), ("Sample", "samples"), ("Table", "table")]):
            b = QPushButton(" " + text); b.setProperty("role", "seg"); b.setCheckable(True); b.setIcon(make_icon(kind, MUTED, 16)); b.setIconSize(QSize(16, 16))
            self.seg_group.addButton(b, i); sl.addWidget(b)
        self.seg_group.button(0).setChecked(True)
        self.seg_group.buttonClicked[int].connect(lambda i: self.views.setCurrentIndex(i))
        bar.addWidget(seg); bar.addStretch()
        lv = QLabel("Refining level"); lv.setProperty("role", "caption"); bar.addWidget(lv)
        self.level_box = QWidget(); self.level_layout = QHBoxLayout(self.level_box); self.level_layout.setContentsMargins(0, 0, 0, 0); self.level_layout.setSpacing(6)
        self.level_group = QButtonGroup(self); self.level_group.setExclusive(True)
        self.level_group.buttonClicked.connect(self.refresh_views)
        bar.addWidget(self.level_box)
        v.addLayout(bar)

        self.views = QStackedWidget()
        # 0 report: deviation map + flagged list
        rep = QWidget(); rl = QHBoxLayout(rep); rl.setContentsMargins(0, 0, 0, 0); rl.setSpacing(20)
        self.rep_canvas = PlotCanvas(8, 6); self.rep_canvas.mpl_connect("button_press_event", self.report_click)
        sc_ = QScrollArea(); sc_.setWidgetResizable(True); sc_.setFrameShape(QFrame.NoFrame); sc_.setWidget(self.rep_canvas)
        rl.addWidget(sc_, 1)
        fl = QVBoxLayout(); fl.setSpacing(8)
        cap = QLabel("Flagged for review"); cap.setProperty("role", "caption")
        self.flag_list = QListWidget(); self.flag_list.setFixedWidth(290); self.flag_list.itemClicked.connect(self.flag_clicked)
        fl.addWidget(cap); fl.addWidget(self.flag_list, 1); rl.addLayout(fl)
        self.views.addWidget(rep)
        # 1 control chart: property list + chart
        cc = QWidget(); cl = QHBoxLayout(cc); cl.setContentsMargins(0, 0, 0, 0); cl.setSpacing(20)
        self.prop_list = QListWidget(); self.prop_list.setFixedWidth(210); self.prop_list.currentRowChanged.connect(self.draw_control)
        cl.addWidget(self.prop_list); self.ctl_canvas = PlotCanvas(8, 5); cl.addWidget(self.ctl_canvas, 1)
        self.views.addWidget(cc)
        # 2 sample breakdown, 3 table
        self.views.addWidget(self.build_sample_view())
        self.res_table = make_table(); self.res_table.cellDoubleClicked.connect(self.open_sample_from_row)
        self.views.addWidget(self.res_table)

        self.empty = QWidget(); el = QVBoxLayout(self.empty); el.addStretch()
        ic = QLabel(); ic.setPixmap(pixmap_of("target", RULE, 64)); ic.setAlignment(Qt.AlignCenter)
        msg = QLabel("No predictions yet"); msg.setAlignment(Qt.AlignCenter); msg.setFont(QFont("Arial", 15))
        hint = QLabel("Select samples on the Data page, then press Run prediction"); hint.setProperty("role", "caption"); hint.setAlignment(Qt.AlignCenter)
        el.addWidget(ic); el.addSpacing(8); el.addWidget(msg); el.addWidget(hint); el.addStretch()
        self.view_stack = QStackedWidget(); self.view_stack.addWidget(self.empty); self.view_stack.addWidget(self.views)
        v.addWidget(self.view_stack, 1)
        return page

    def current_level(self):
        b = self.level_group.checkedButton()
        return b.text() if b else None

    def fill_levels(self):
        levels = sorted(set(self.lev), key=lambda x: (int(re.match(r"\d+", x).group()) if re.match(r"\d+", x) else 0, x))
        while self.level_layout.count():
            b = self.level_layout.takeAt(0).widget(); self.level_group.removeButton(b); b.deleteLater()
        for i, lev in enumerate(levels):
            b = QPushButton(lev); b.setProperty("role", "chip"); b.setCheckable(True); b.setCursor(Qt.PointingHandCursor)
            self.level_group.addButton(b, i); self.level_layout.addWidget(b)
        self.level_group.button(levels.index("0") if "0" in levels else 0).setChecked(True)

    def refresh_views(self, *_):
        if self.results is None or self.current_level() is None:
            return
        m = self.lev.values == self.current_level()
        flagged = (self.z[m].abs() > 2).any(axis=1)
        self.p_n.set(int(m.sum())); self.p_ok.set(int(m.sum() - flagged.sum())); self.p_flag.set(int(flagged.sum()))
        fill_table(self.res_table, self.results[m].reset_index(drop=True))  # the table shows the selected level; Save results writes all rows
        self.draw_report(); self.draw_control(self.prop_list.currentRow()); self.draw_sample()

    def draw_report(self):
        lev = self.current_level(); m = self.lev.values == lev
        A = self.z[m].to_numpy(float); sids = self.sid[m].tolist()
        # flagged samples first (most flags, then largest deviation), so the report reads top-down by priority
        order = np.lexsort((-np.abs(A).max(axis=1), -(np.abs(A) > 2).sum(axis=1)))
        A = A[order]; self.rep_sids = [sids[i] for i in order]
        n = len(self.rep_sids); H = max(430, 14 * n + 180)
        self.rep_canvas.setMinimumHeight(H)
        fig = self.rep_canvas.fig; fig.clear(); ax = fig.add_subplot(111)
        cmap = LinearSegmentedColormap.from_list("dev", [ACCENT, "#F5F6F8", WARM])
        im = ax.imshow(A, cmap=cmap, vmin=-3, vmax=3, aspect="auto", interpolation="nearest")
        names = [p[0] for p in self.pairs]
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=55, ha="left", fontsize=7.5, color=INK); ax.xaxis.tick_top()
        ax.set_yticks(range(n)); ax.set_yticklabels(self.rep_sids, fontsize=7)
        flagged_row = (np.abs(A) > 2).any(axis=1)
        for lbl, fl in zip(ax.get_yticklabels(), flagged_row):
            lbl.set_color(INK if fl else MUTED); lbl.set_fontweight("bold" if fl else "normal")
        ax.tick_params(length=0, pad=3)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for y, x in zip(*np.where(np.abs(A) > 2)):
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, ec=INK, lw=0.9))
        cax = fig.add_axes([0.075, 1 - 32 / H, 0.2, 9 / H])  # colour scale pinned to the top of the (scrolling) map
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-3, 0, 3]); cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7, length=0, colors=INK); cb.ax.set_title("SD from mean", fontsize=7.5, color=MUTED, pad=3)
        fig.text(0.01, 14 / H, f"each cell: SD from the mean of samples at refining level {lev}  ·  outlined cells are beyond ±2 SD  ·  flagged samples first", fontsize=7.5, color=MUTED)
        right = 0.075 + (0.985 - 0.075) * min(1.0, 0.2 + 0.1 * len(names))  # narrower map when few properties are modelled
        fig.subplots_adjust(left=0.075, right=right, top=1 - 140 / H, bottom=40 / H)
        self.rep_canvas.draw_idle()
        # flagged list
        self.flag_list.clear()
        flags = sorted(((abs(A[i, j]), self.rep_sids[i], names[j], A[i, j]) for i, j in zip(*np.where(np.abs(A) > 2))), reverse=True)[:80]
        if not flags:
            it = QListWidgetItem("Nothing flagged at this level"); it.setFlags(Qt.NoItemFlags); self.flag_list.addItem(it)
        for _, sid, name, z in flags:
            it = QListWidgetItem(); it.setData(Qt.UserRole, sid); it.setSizeHint(QSize(260, 34))
            w = QWidget(); w.setStyleSheet("background: transparent;"); h = QHBoxLayout(w); h.setContentsMargins(6, 0, 6, 0); h.setSpacing(8)
            a = QLabel(sid); b = QLabel(name); b.setStyleSheet(f"color: {MUTED}; background: transparent;")
            c = QLabel(f"{z:+.1f}"); c.setStyleSheet(f"font-weight: bold; color: {ACCENT if z < 0 else WARM}; background: transparent;")
            a.setStyleSheet("background: transparent;"); h.addWidget(a); h.addWidget(b, 1); h.addWidget(c)
            self.flag_list.addItem(it); self.flag_list.setItemWidget(it, w)

    def report_click(self, event):
        if event.inaxes is None or event.ydata is None or not getattr(self, "rep_sids", None):
            return
        i = int(round(event.ydata))
        if 0 <= i < len(self.rep_sids):
            self.open_sample(self.rep_sids[i])

    def flag_clicked(self, item):
        sid = item.data(Qt.UserRole)
        if sid:
            self.open_sample(sid)

    def fill_property_list(self):
        self.prop_list.blockSignals(True); self.prop_list.clear()
        for label, pc, mc in self.pairs:
            it = QListWidgetItem(label); it.setData(Qt.UserRole, pc); self.prop_list.addItem(it)
        self.prop_list.blockSignals(False); self.prop_list.setCurrentRow(0)

    def draw_control(self, row):
        if self.results is None or row < 0 or self.current_level() is None:
            return
        pc = self.prop_list.item(row).data(Qt.UserRole); label = next(p[0] for p in self.pairs if p[1] == pc)
        m = self.lev.values == self.current_level()
        y = self.results.loc[m, pc].to_numpy(float); sids = self.sid[m].tolist(); x = np.arange(len(y))
        mean, sd = y.mean(), y.std(ddof=1); out = np.abs(y - mean) > 2 * sd
        fig = self.ctl_canvas.fig; fig.clear(); ax = fig.add_subplot(111); style_axes(ax)
        ax.axhspan(mean - sd, mean + sd, color="#E3E8F2", lw=0, zorder=0)
        ax.axhline(mean, color=SOFT, lw=0.8, zorder=1)
        for k in (-2, 2):
            ax.axhline(mean + k * sd, color=SOFT, lw=0.6, ls=(0, (4, 2.5)), zorder=1)
        ax.plot(x, y, color=TRACE, lw=0.7, zorder=2)
        ax.scatter(x[~out], y[~out], s=22, color=ACCENT, edgecolor="white", linewidth=0.5, zorder=3)
        ax.scatter(x[out], y[out], s=44, color=ACCENT, edgecolor=INK, linewidth=1.1, zorder=4)
        for i in np.where(out)[0]:
            ax.annotate(sids[i], (x[i], y[i]), xytext=(0, 8 if y[i] > mean else -13), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
        ax.set_xlim(-1, len(y)); xr = len(y) + 0.6
        for yy, txt in ((mean + 2 * sd, "+2 SD"), (mean, "mean"), (mean - 2 * sd, "−2 SD")):
            ax.text(xr, yy, txt, fontsize=8, color=MUTED, va="center", clip_on=False)
        ax.set_xlabel("samples in batch order", fontsize=9, color=INK); ax.set_ylabel(label, fontsize=9, color=INK)
        ax.set_title(f"{label} · refining level {self.current_level()}", loc="left", fontsize=11, color=INK, pad=8)
        fig.subplots_adjust(left=0.09, right=0.92, top=0.92, bottom=0.12)
        self.ctl_canvas.draw_idle()

    def build_sample_view(self):
        w = QWidget(); h = QHBoxLayout(w); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(20)
        left = QVBoxLayout(); left.setSpacing(8); left.setContentsMargins(0, 0, 0, 0)
        cap = QLabel("Sample"); cap.setProperty("role", "caption")
        self.sample_list = QListWidget(); self.sample_list.currentRowChanged.connect(self.draw_sample)
        sc = QLabel("Compare with"); sc.setProperty("role", "caption")
        scbox = QFrame(); scbox.setObjectName("seg"); sl = QHBoxLayout(scbox); sl.setContentsMargins(3, 3, 3, 3); sl.setSpacing(1)
        self.scope_group = QButtonGroup(self); self.scope_group.setExclusive(True)
        for i, text in enumerate(["same level", "all levels"]):
            b = QPushButton(text); b.setProperty("role", "segs"); b.setCheckable(True); self.scope_group.addButton(b, i); sl.addWidget(b)
        self.scope_group.button(0).setChecked(True)
        self.scope_group.buttonClicked.connect(self.draw_sample)
        left.addWidget(cap); left.addWidget(self.sample_list, 1); left.addSpacing(4); left.addWidget(sc); left.addWidget(scbox)
        left_w = QWidget(); left_w.setFixedWidth(230); left_w.setLayout(left); h.addWidget(left_w)

        right = QVBoxLayout(); right.setSpacing(10)
        tr = QHBoxLayout(); tr.setSpacing(12)
        self.s_id, self.s_out, self.s_top = Tile("samples", "sample · refining level"), Tile("property", "beyond ±2 SD"), Tile("target", "largest deviation")
        self.s_id.value.setStyleSheet("font-size: 20pt;"); self.s_top.value.setStyleSheet("font-size: 20pt;")
        for t in (self.s_id, self.s_out, self.s_top):
            tr.addWidget(t, 1)
        right.addLayout(tr)
        self.sample_canvas = PlotCanvas(9, 6); right.addWidget(self.sample_canvas, 1)
        h.addLayout(right, 1)
        return w

    def fill_samples(self):
        sids = list(dict.fromkeys(self.sid))
        self.sample_list.blockSignals(True); self.sample_list.clear()
        for s_ in sids:
            it = QListWidgetItem(s_); it.setData(Qt.UserRole, s_); self.sample_list.addItem(it)
        self.sample_list.blockSignals(False)
        self.sample_list.setCurrentRow(0)

    def draw_sample(self, *_):
        item = self.sample_list.currentItem()
        if self.results is None or item is None or self.current_level() is None:
            return
        sid, level = item.data(Qt.UserRole), self.current_level()
        self.sample_list.scrollToItem(item)
        fig = self.sample_canvas.fig; fig.clear()
        hit = self.results[(self.sid.values == sid) & (self.lev.values == level)]
        if hit.empty:
            fig.text(0.5, 0.5, f"no prediction for {sid} at refining level {level}", ha="center", color=MUTED, fontsize=10)
            self.s_id.set(f"{sid} · {level}"); self.s_out.set("–"); self.s_top.set("–"); self.sample_canvas.draw_idle(); return
        row = hit.iloc[0]
        cohort = self.results[self.lev.values == level] if self.scope_group.checkedId() == 0 else self.results
        order = list(self.pairs)
        half = (len(order) + 1) // 2
        X0, X1, zs, names, have_lab = 27.0, 58.0, [], [], False
        for c, chunk in enumerate(ch for ch in (order[:half], order[half:]) if ch):
            ax = fig.add_subplot(1, 2 if len(order) > 1 else 1, c + 1); ax.set_xlim(0, 100); ax.set_ylim(max(half, 12) - 0.35, -1.5); ax.axis("off")  # constant row pitch, even with few properties
            for x, txt, ha in ((0, "property", "left"), ((X0 + X1) / 2, "min to max", "center"), (62, "predicted", "left"), (100, "vs mean (SD)", "right")):
                ax.text(x, -1.05, txt, fontsize=8, color=MUTED, ha=ha, va="center")
            for i, (label, pc, mc) in enumerate(chunk):
                vals = cohort[pc].to_numpy(float); lo, hi, mean, sd = np.nanmin(vals), np.nanmax(vals), np.nanmean(vals), np.nanstd(vals, ddof=1)
                v, m = float(row[pc]), float(row[mc])
                pos = lambda t: X0 + (X1 - X0) * (np.clip((t - lo) / (hi - lo), -0.04, 1.04) if hi > lo else 0.5)
                z = (v - mean) / sd if sd > 0 else 0.0; zs.append(z); names.append(label)
                ax.text(0, i, label, fontsize=8.5, color=INK, va="center")
                ax.plot([X0, X1], [i, i], color=RULE, lw=1.4, solid_capstyle="round", zorder=1)
                a, b = pos(max(lo, mean - sd)), pos(min(hi, mean + sd))
                ax.add_patch(Rectangle((a, i - 0.22), b - a, 0.44, color="#D6DDEC", lw=0, zorder=2))
                ax.plot([pos(mean)] * 2, [i - 0.32, i + 0.32], color=SOFT, lw=1.0, zorder=3)
                if np.isfinite(m):
                    have_lab = True
                    ax.scatter([pos(m)], [i], s=26, facecolor="white", edgecolor=SOFT, linewidth=0.9, zorder=4)
                ax.scatter([pos(v)], [i], s=40, color=ACCENT, edgecolor="white", linewidth=0.6, zorder=5)
                ax.text(62, i, f"{v:.4g}", fontsize=9, color=INK, va="center")
                ax.text(100, i, f"{z:+.1f}", fontsize=9, ha="right", va="center", color=INK if abs(z) >= 2 else MUTED,
                        fontweight="bold" if abs(z) >= 2 else "normal")
        fig.subplots_adjust(left=0.01, right=0.995, top=0.99, bottom=0.07, wspace=0.07)
        key = [(0.012, "●", ACCENT, "predicted")]
        if have_lab:
            key.append((0.115, "○", SOFT, "laboratory"))
        key += [(0.225, "▬", "#D6DDEC", "mean ± 1 SD"), (0.36, "|", SOFT, "mean"), (0.43, "—", RULE, "cohort min to max")]
        for x, glyph, gcol, txt in key:
            fig.text(x, 0.025, glyph, color=gcol, fontsize=10, va="center"); fig.text(x + 0.016, 0.025, txt, color=MUTED, fontsize=8, va="center")
        zs = np.array(zs); k = int(np.argmax(np.abs(zs)))
        self.s_id.set(f"{sid} · {level}"); self.s_out.set(int((np.abs(zs) > 2).sum())); self.s_top.set(f"{names[k]} {zs[k]:+.1f} SD")
        self.sample_canvas.draw_idle()

    def open_sample(self, sid, level=None):
        for r in range(self.sample_list.count()):
            if self.sample_list.item(r).data(Qt.UserRole) == sid:
                self.sample_list.setCurrentRow(r)
        if level is not None:
            for b in self.level_group.buttons():
                if b.text() == level:
                    b.setChecked(True)
        self.seg_group.button(2).setChecked(True); self.views.setCurrentIndex(2); self.refresh_views()

    def open_sample_from_row(self, row, _col):
        it = self.res_table.item(row, 0)
        if it is not None:
            sid, level = parse_label(it.text()); self.open_sample(sid, level)

    def set_results(self, df):
        self.results = df.reset_index(drop=True)
        self.pairs = property_pairs(self.results)
        labels = self.results["LABELTEXT"].astype(str)
        self.sid = labels.map(lambda l: parse_label(l)[0]); self.lev = labels.map(lambda l: parse_label(l)[1])
        pcs = [p[1] for p in self.pairs]
        grp = self.results.groupby(self.lev.values)[pcs]
        sd = grp.transform("std").replace(0, np.nan)
        self.z = ((self.results[pcs] - grp.transform("mean")) / sd).fillna(0.0)
        self.fill_levels(); self.fill_property_list(); self.fill_samples()
        self.view_stack.setCurrentIndex(1)
        self.refresh_views()

    # ---- behaviour carried over from v6 (same backend calls)
    def open_actions_dialog(self):
        self.actions_dialog = AddDialog7(); self.actions_dialog.exec_()
        self.stepper.set_done(0, bool(self.actions_dialog.datadir and self.actions_dialog.pe_csvf))

    def open_remove_dialog(self):
        self.remove_dialog = RemoveDialog7(); self.remove_dialog.exec()

    def pred_table(self):
        start = self.start_date_picker.date().toString("yyyy-MM-dd") + " 00:00:00"
        end = self.end_date_picker.date().toString("yyyy-MM-dd") + " 23:59:59"
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.selected_pulpeye_data, self.selected_raman_data = backend.build_pred_table(start, end)
        finally:
            QApplication.restoreOverrideCursor()
        n = len(self.selected_raman_data)
        self.final_output_text.append(f"{n} samples between {start} and {end} are selected")
        fill_table(self.pe_table, self.selected_pulpeye_data)
        ra = self.selected_raman_data
        fill_table(self.ra_table, ra[[c for c in ra.columns if not c.startswith("Spectrum_")]])  # spectra are plotted, not listed
        self.t_samples.set(self.selected_pulpeye_data["SampleID"].nunique()); self.t_pe.set(len(self.selected_pulpeye_data))
        self.t_ra.set(len(ra)); self.t_period.set(f"{start[:7]} to {end[:7]}")
        self.stepper.set_done(1, True)
        self.draw_data_plots()

    def perform_prediction(self):
        QApplication.setOverrideCursor(Qt.WaitCursor); self.run_btn.setEnabled(False); QCoreApplication.processEvents()
        try:
            self.set_results(run_prediction())
        finally:
            QApplication.restoreOverrideCursor(); self.run_btn.setEnabled(True)
        self.stepper.set_done(2, True); self.goto(1)

    def _save_dialog(self, title, default):
        path, _ = QFileDialog.getSaveFileName(self, title, default, "Excel Files (*.xlsx);;All Files (*)")
        return path + ("" if path.endswith(".xlsx") or not path else ".xlsx")

    def save(self):
        if self.results is None:
            return
        stamp = date.today().strftime("%Y_%m_%d")
        path = self._save_dialog("Save File", f"Prediction_{stamp}.xlsx")
        if path:
            with pd.ExcelWriter(path) as w:
                self.results.to_excel(w, sheet_name="UBC_Predictions", index=False)
            self.stepper.set_done(3, True)
            QMessageBox.information(self, "Saved", f"File saved as {path} successfully")

    def export_data(self):
        if self.selected_pulpeye_data is None:
            return
        stamp = date.today().strftime("%Y_%m_%d")
        path = self._save_dialog("Export Data", f"Database_{stamp}.xlsx")
        if path:
            with pd.ExcelWriter(path) as w:
                self.selected_pulpeye_data.to_excel(w, sheet_name="PulpEye", index=False)
                self.selected_raman_data.to_excel(w, sheet_name="Raman", index=False)
            QMessageBox.information(self, "Saved", f"File saved as {path} successfully")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    apply_theme(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
