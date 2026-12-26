"""Draws every diagram in the lessons.

    uv run -m diagrams.draw

Each function below draws one SVG file, and its docstring says what the picture shows.
Colors mean the same thing throughout: blue is reading a prompt or doing math, orange is
writing or something new, green is work kept from before, and gray is waiting or overhead.
"""

import json
import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIDTH = 760
BLUE, ORANGE, GREEN, GRAY = "#257de0", "#f47230", "#00b894", "#c9c9c9"
PALE = {BLUE: "#e3effc", ORANGE: "#fde8dc", GREEN: "#d8f4ed", GRAY: "#f1f1f1"}
INK, SOFT, LINE = "#191919", "#5c5c5c", "#8a8a8a"


class Picture:
    def __init__(self, height):
        self.height, self.parts = height, []

    def text(self, x, y, words, size=14, color=INK, bold=False, anchor="start"):
        weight = ' font-weight="600"' if bold else ""
        self.parts.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}"'
                          f' text-anchor="{anchor}"{weight}>{escape(words)}</text>')

    def note(self, x, y, words, anchor="start"):
        self.text(x, y, words, 13, SOFT, anchor=anchor)

    def block(self, x, y, w, h, color, r=3, outline=None):
        edge = f' stroke="{outline}"' if outline else ""
        self.parts.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}"'
                          f' fill="{color}"{edge}/>')

    def box(self, x, y, w, h, title, under=None, color=GRAY):
        """A labeled step: pale fill, colored edge, one or two lines of text."""
        self.block(x, y, w, h, PALE[color], 6, LINE if color == GRAY else color)
        middle = y + h / 2 + 5
        self.text(x + w / 2, middle - (9 if under else 0), title, bold=True, anchor="middle")
        if under:
            self.note(x + w / 2, middle + 10, under, "middle")

    def path(self, d, color=LINE, width=1.5, arrow=True, dashed=False):
        end = ' marker-end="url(#tip)"' if arrow else ""
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width:g}"{dash}{end}/>')

    def arrow(self, x1, y1, x2, y2):
        self.path(f"M{x1:g} {y1:g}L{x2:g} {y2:g}")

    def span(self, x1, x2, y, words):
        """A bracket under a stretch of time, with its name below."""
        self.path(f"M{x1:g} {y - 6:g}V{y:g}H{x2:g}V{y - 6:g}", arrow=False)
        self.note((x1 + x2) / 2, y + 17, words, "middle")

    def cells(self, x, y, colors, size=22):
        for i, color in enumerate(colors):
            empty = color is None
            self.block(x + i * (size + 2), y, size, size, "#ffffff" if empty else color,
                       outline=GRAY if empty else None)

    def key(self, x, y, *items):
        """What each color means. Each item is (color, words, width to leave)."""
        for color, words, width in items:
            self.block(x, y - 11, 13, 13, color)
            self.note(x + 19, y, words)
            x += width

    def bars(self, rows, y, left, scale, color=BLUE, step=34):
        """Horizontal bars: (name, value, label)."""
        for i, (name, value, label) in enumerate(rows):
            top = y + i * step
            self.text(left - 12, top + 15, name, anchor="end")
            self.block(left, top, max(value * scale, 2), 20, color)
            self.text(left + value * scale + 8, top + 15, label, bold=True)

    def person(self, x, y, color, size=1.0):
        """A small figure standing on the line y."""
        self.parts.append(
            f'<g transform="translate({x:g} {y:g}) scale({size:g})" fill="{color}"><circle cx="0" cy="-25" r="6"/>'
            '<path d="M-9 0V-9A9 9 0 0 1 9 -9V0z"/></g>')

    def wheel(self, x, y, r=11):
        self.parts.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r}" fill="{INK}"/>'
                          f'<circle cx="{x:g}" cy="{y:g}" r="{r * 0.4:g}" fill="#ffffff"/>')

    def envelope(self, x, y, w, h, color):
        self.block(x, y, w, h, PALE[color], 2, color)
        self.path(f"M{x:g} {y:g}L{x + w / 2:g} {y + h * 0.55:g}L{x + w:g} {y:g}", color, arrow=False)

    def svg(self, description):
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {self.height}" width="{WIDTH}"'
            f' height="{self.height}" role="img" aria-label="{escape(description)}"'
            ' font-family="system-ui, -apple-system, Helvetica, Arial, sans-serif">\n'
            '<defs><marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7"'
            f' orient="auto"><path d="M0 0L8 4L0 8z" fill="{LINE}"/></marker></defs>\n'
            f'<rect width="{WIDTH}" height="{self.height}" rx="8" fill="#ffffff"/>\n'
            + "\n".join(self.parts) + "\n</svg>\n")


def saved(name):
    return [json.loads(line) for line in (ROOT / "results" / name).read_text().splitlines()]


# --- README and shared lessons ------------------------------------------------


def paths():
    """Everyone starts with two lessons, then picks Build, Tune or Operate."""
    p = Picture(250)
    p.box(20, 95, 150, 60, "Start here", "2 lessons", ORANGE)
    rows = [("Build", "Write GPU code", "Layers track", "3 lessons", "Your own kernel"),
            ("Tune", "Make it faster", "4 lessons", "The speedrun", "Your own record"),
            ("Operate", "Serve people", "7 lessons", "Final exercise", "Your own runbook")]
    for i, (name, goal, *steps) in enumerate(rows):
        y = 20 + i * 75
        p.path(f"M170 125H190V{y + 30}H212" if i != 1 else "M170 125H212")
        p.box(215, y, 135, 60, name, goal, BLUE)
        for j, step in enumerate(steps):
            x = 372 + j * 126
            p.arrow(x - 20, y + 30, x - 3, y + 30)
            p.box(x, y + 10, 104 if j < 2 else 126, 40, step, color=GRAY if j < 2 else GREEN)
    return p


def writing_loop():
    """Text becomes tokens, vectors and scores, one token is picked, and the loop repeats."""
    p = Picture(190)
    steps = [("Text", "The capital of…"), ("Tokens", "785, 6722, 315…"), ("Vectors", "1,024 numbers"),
             ("28 layers", "lesson 2"), ("Scores", "Paris 65.7%"), ("Pick one", "“ Paris”")]
    for i, (name, example) in enumerate(steps):
        x = 14 + i * 124
        p.box(x, 30, 100, 44, name, color=BLUE if i < 5 else ORANGE)
        p.note(x + 50, 95, example, "middle")
        if i:
            p.arrow(x - 23, 52, x - 3, 52)
    p.path("M684 106V140H64V106")
    p.text(374, 164, "Add it to the end of the text, and go round again", anchor="middle")
    return p


def cutting_text():
    """Text is cut into tiles called tokens, and each kind of tile has its own number."""
    p = Picture(205)
    p.text(30, 34, "The capital of France is", 18, bold=True)
    x = 30
    for word, number in (("The", 785), ("␣capital", 6722), ("␣of", 315), ("␣France", 9625), ("␣is", 374)):
        width = 30 + len(word) * 9
        p.block(x, 62, width, 38, PALE[BLUE], 6, BLUE)
        p.text(x + width / 2, 86, word, 15, bold=True, anchor="middle")
        p.note(x + width / 2, 118, str(number), "middle")
        x += width + 8
    p.path("M44 42V58")
    p.note(30, 146, "Common words are one tile.")
    p.note(30, 164, "The mark ␣ is a space: it belongs")
    p.note(30, 182, "to the word after it.")
    p.text(490, 34, "unbelievable", 18, bold=True)
    p.path("M504 42V58")
    x = 490
    for part in ("un", "belie", "vable"):
        width = 28 + len(part) * 9
        p.block(x, 62, width, 38, PALE[ORANGE], 6, ORANGE)
        p.text(x + width / 2, 86, part, 15, bold=True, anchor="middle")
        x += width + 8
    p.note(490, 146, "Rarer words are cut into pieces.")
    return p


def one_layer():
    """A layer adds the results of attention and the MLP to the vector as it passes through."""
    p = Picture(235)
    p.text(20, 30, "The token’s vector", bold=True)
    for start, plus in ((20, 338), (362, 668), (692, 738)):
        p.path(f"M{start} 60H{plus}", BLUE, 3, arrow=start == 692)
    for x, name, note, color in ((70, "Attention", "collects from earlier tokens", BLUE),
                                 (400, "MLP", "works on each token alone", BLUE)):
        end = x + 280
        p.path(f"M{x} 60V127")
        p.box(x - 30, 130, 80, 44, "Norm")
        p.arrow(x + 50, 152, x + 87, 152)
        p.box(x + 90, 130, 130, 44, name, color=color)
        p.path(f"M{x + 220} 152H{end}V75")
        p.parts.append(f'<circle cx="{end}" cy="60" r="12" fill="#ffffff" stroke="{BLUE}" stroke-width="2"/>')
        p.text(end, 65, "+", 16, bold=True, anchor="middle")
        p.note(x + 155, 196, note, "middle")
    p.note(740, 40, "to the next layer", "end")
    p.note(380, 224, "Each part adds to the vector. Nothing is replaced.", "middle")
    return p


def attention():
    """The word it gives 88% of its attention to cat, and cannot see the words after it."""
    p = Picture(225)
    words = ["The", "cat", "slept", "because", "it", "was", "tired"]
    shares = [3, 88, 6, 1, 2]
    at = [65 + i * 105 for i in range(7)]
    for i, share in enumerate(shares[:4]):
        lift = 128 - 30 * (4 - i)
        p.path(f"M{at[4]} 128C{at[4]} {lift - 20} {at[i]} {lift - 20} {at[i]} 128",
               ORANGE if share == 88 else GRAY, max(1.5, share / 8), arrow=False)
    for i, word in enumerate(words):
        p.box(at[i] - 42, 130, 84, 36, word, color=ORANGE if i in (1, 4) else GRAY)
        note = f"{shares[i]}%" if i < 5 else "can’t see"
        p.text(at[i], 188, note, bold=i == 1, color=INK if i < 5 else SOFT, anchor="middle")
    p.note(380, 214, "Where “it” looks. The percentages add up to 100.", "middle")
    return p


# --- Tune ---------------------------------------------------------------------


def amdahl():
    """Removing a part that takes 10% of the time gives 1.11x; removing half gives 2x."""
    p = Picture(170)
    p.key(200, 26, (BLUE, "Time that’s left", 150), (GRAY, "Removed completely", 200))
    for i, (name, share) in enumerate((("Before", 0), ("Remove a 10% part", 10), ("Remove a 50% part", 50))):
        y, left = 44 + i * 40, 400 * (100 - share) / 100
        p.text(188, y + 16, name, anchor="end")
        p.block(200, y, left - (2 if share else 0), 22, BLUE)
        if share:
            p.block(200 + left, y, 400 - left, 22, GRAY)
        p.text(612, y + 16, f"{100 / (100 - share):.2f}x faster" if share else "100%", bold=True)
    return p


def doorway():
    """Every weight must pass through memory's doorway for each word, so smaller weights get through sooner."""
    p = Picture(250)
    p.note(30, 26, "To write one word, all the weights have to come through the door.")
    for y, name, size, height, rate in ((44, "32-bit weights", "2.38 GB", 64, 243), (142, "8-bit weights", "0.63 GB", 17, 916)):
        p.text(30, y + 30, name, bold=True)
        p.note(30, y + 49, size)
        for i in range(6):  # same six crates, drawn to scale by area
            side = 40 if height == 64 else 20.6
            p.block(438 - (i + 1) * (side + 5), y + 70 - side, side, side, PALE[ORANGE], 2, ORANGE)
        p.block(442, y - 6, 12, 32, SOFT, 0)
        p.path(f"M150 {y + 71}H494", SOFT, 2, arrow=False)
        p.arrow(460, y + 50, 494, y + 50)
        p.text(510, y + 48, f"at most {rate} words a second", bold=True)
        p.note(510, y + 66, "tokens, to be exact")
    p.note(448, 238, "The door: 580 GB a second", "middle")
    return p


def reading_again():
    """Without a cache you reread the whole book to write each word; a bookmark and notes let you carry on."""
    p = Picture(218)
    for x, title, color, lines in (
            (20, "No cache", BLUE, ("“Next word? Let me read the", "whole book again first.”")),
            (400, "With a cache", GREEN, ("“Next word? I have my notes,", "so I only read the last one.”"))):
        p.text(x + 10, 30, title, bold=True)
        for side in (0, 1):  # an open book
            left = x + 10 + side * 72
            p.block(left, 46, 70, 92, PALE[GRAY], 4, LINE)
            for line in range(6):
                last = side == 1 and line == 5
                p.block(left + 10, 58 + line * 13, 32 if last else 50, 5, BLUE if color == BLUE or last else GRAY, 2)
        if color == GREEN:
            for i in range(3):  # sticky notes
                p.block(x + 148, 50 + i * 28, 34, 22, GREEN, 2)
            p.note(x + 192, 84, "Notes on every")
            p.note(x + 192, 102, "word so far")
        else:
            p.path(f"M{x + 118} 142C{x + 118} 164 {x + 40} 164 {x + 40} 142")
            p.note(x + 168, 84, "Back to page 1")
            p.note(x + 168, 102, "for every word")
        for i, line in enumerate(lines):
            p.text(x + 10, 184 + i * 18, line, 13)
    return p


def rulers():
    """Fewer bits means fewer marks on the ruler, so each weight moves further to reach one."""
    p = Picture(240)
    values = [0.07, 0.235, 0.41, 0.565, 0.70, 0.905]
    p.note(30, 26, "Six weights (circles), and the nearest mark each can be stored at (squares).")
    for y, name, steps, note in ((78, "8-bit", 256, "256 marks: hardly moves"), (172, "4-bit", 16, "16 marks: moves a lot")):
        p.text(30, y + 4, name, bold=True)
        p.note(30, y + 24, note.split(":")[0])
        left, wide = 130, 590
        p.path(f"M{left} {y + 14}H{left + wide}", INK, arrow=False)
        for i in range(steps):
            x = left + wide * i / (steps - 1)
            p.path(f"M{x:.1f} {y + 14}v{8 if steps == 256 else 14}", INK if steps == 16 else LINE, 0.7 if steps == 256 else 1.5, arrow=False)
        for value in values:
            x, kept = left + wide * value, left + wide * round(value * (steps - 1)) / (steps - 1)
            p.path(f"M{x:.1f} {y - 14}L{kept:.1f} {y + 7}", ORANGE, 2, arrow=False)
            p.parts.append(f'<circle cx="{x:.1f}" cy="{y - 17}" r="5" fill="{BLUE}"/>')
            p.block(kept - 5, y + 4, 10, 10, ORANGE, 1)
        p.note(left, y + 46, note.split(": ")[1].capitalize())
    return p


def kv_cache():
    """Without a cache every token is read again for each new word; with one, only the newest is."""
    p = Picture(245)
    p.key(100, 24, (BLUE, "Read now", 110), (GREEN, "Kept from before", 160))
    for x, title, cached in ((20, "Without a cache", False), (395, "With a cache", True)):
        p.text(x + 70, 56, title, bold=True)
        for step in range(4):
            y, tokens = 70 + step * 32, 5 + step
            p.note(x + 58, y + 16, f"Word {step + 1}", "end")
            old = tokens - 1 if cached and step else 0
            p.cells(x + 70, y, [GREEN] * old + [BLUE] * (tokens - old))
            p.text(x + 70 + tokens * 24 + 6, y + 16, str(tokens - old), bold=True)
        p.text(x + 70, 222, "26 tokens read" if not cached else "8 tokens read")
    return p


def spreading_types():
    """One 32-bit input to rope turns everything after it into 32-bit."""
    p = Picture(270)
    p.key(170, 26, (BLUE, "16-bit", 100), (ORANGE, "32-bit", 100))
    for y, title, fixed in ((85, "The mistake", False), (205, "The fix", True)):
        p.text(20, y + 27, title, bold=True)
        for i, name in enumerate(("Norm", "Rope", "Attention", "MLP")):
            x = 170 + i * 145
            wide = i and not fixed
            p.box(x, y, 110, 44, name, "32-bit out" if wide else "16-bit out", ORANGE if wide else BLUE)
            if i:
                p.arrow(x - 35, y + 22, x - 3, y + 22)
        p.path(f"M370 {y - 22}V{y - 3}")
        p.note(380, y - 14, "angles converted to 16-bit first" if fixed else "angles, still in 32-bit")
    return p


def letters():
    """Posting thousands of tiny letters takes far longer than sending the same words in fewer envelopes."""
    p = Picture(225)
    for x, title, count, note, color in ((30, "Before", 4187, "Thousands of tiny letters", ORANGE), (410, "After fast kernels", 1321, "Fewer envelopes, more in each", BLUE)):
        p.text(x, 30, title, bold=True)
        many = round(count / 50)
        across, w, h = (12, 23, 15) if x == 30 else (7, 40, 27)
        for i in range(many):
            p.envelope(x + i % across * (w + 4), 44 + i // across * (h + 4), w, h, color)
        p.text(x, 194 , f"{count:,} operations for each word", bold=True)
        p.note(x, 213, note)
    p.note(730, 194, "1 envelope = 50", "end")
    return p


def never_wait():
    """If Python describes the next step while the GPU works, the GPU never sits idle."""
    p = Picture(255)
    p.key(110, 24, (GRAY, "Python describes a step", 190), (BLUE, "GPU works on it", 140))
    for top, title in ((40, "Waiting for each token"), (145, "Never waiting")):
        p.text(20, top + 16, title, bold=True)
        p.note(98, top + 42, "Python", "end")
        p.note(98, top + 72, "GPU", "end")
        waiting = top == 40
        for i in range(4):
            python = 110 + i * (144 if waiting else 110)
            gpu = 150 + i * (144 if waiting else 110)
            p.block(python, top + 27, 38, 22, GRAY)
            p.block(gpu, top + 57, 108, 22, BLUE)
            if waiting and i:
                p.note(gpu - 18, top + 73, "idle", "middle")
        end = 150 + 3 * (144 if waiting else 110) + 108
        p.note(end + 8, top + 73, "done")
    return p


def room_to_grow():
    """Growing the cache copies every old token each time; leaving room means only writing the new one."""
    p = Picture(225)
    p.key(100, 24, (ORANGE, "Copied again", 125), (BLUE, "New", 70), (GREEN, "Left alone", 105))
    p.block(400, 13, 13, 13, "#ffffff", outline=GRAY)
    p.note(419, 24, "Empty, ready to use")
    for x, title, roomy in ((20, "A new array every time", False), (395, "Leave room", True)):
        p.text(x + 70, 56, title, bold=True)
        for step in range(4):
            y, tokens = 70 + step * 32, 5 + step
            p.note(x + 58, y + 16, f"Word {step + 1}", "end")
            row = [GREEN if roomy else ORANGE] * (tokens - 1) + [BLUE]
            p.cells(x + 70, y, row + ([None] * (10 - tokens) if roomy else []))
    p.note(380, 214, "With a 2,090-token document, that’s about half a gigabyte copied for every word.", "middle")
    return p


def journey():
    """Eight steps take the benchmark from 6.77 to 0.23 seconds."""
    names = {"001_last_logits": "Score only the last position", "solutions/002_kv_cache": "KV cache",
             "solutions/007_fast_attention": "Fast attention", "solutions/008_fast_norm_and_rope": "Fast norm and rope",
             "solutions/009_never_wait": "Never wait", "solutions/010_room_to_grow": "Room to grow",
             "solutions/011_all_together": "16-bit weights"}
    runs = [r for r in saved("runs.jsonl") if r["weights"] == "real"]
    rows = []
    for engine, name in names.items():
        run = next(r for r in runs if r["engine"] == engine)
        if not rows:
            rows.append(("Baseline", run["results"][run["against"]]["clock"]))
        rows.append((name, run["results"][engine]["clock"]))
    p = Picture(310)
    p.note(220, 24, "Seconds for both jobs. Shorter is better.")
    p.bars([(name, clock, f"{clock:.2f} s") for name, clock in rows], 38, 220, 66)
    return p


# --- Build and layers ---------------------------------------------------------


def threads():
    """The grid holds every thread; a threadgroup is 32 of them; each makes one output number."""
    p = Picture(220)
    p.text(110, 28, "Grid", bold=True, anchor="middle")
    for row in range(8):
        for column in range(10):
            p.block(30 + column * 16, 42 + row * 16, 14, 14, ORANGE if (row, column) == (2, 9) else PALE[BLUE], 2)
    p.note(110, 196, "6.3 million threads", "middle")
    p.path("M192 81H262")
    p.text(380, 28, "Threadgroup", bold=True, anchor="middle")
    p.block(268, 42, 224, 78, PALE[ORANGE], 6, ORANGE)
    for i in range(32):
        p.block(276 + i % 16 * 13, 56 + i // 16 * 26, 11, 20, BLUE if i == 31 else ORANGE, 2)
    p.note(380, 142, "32 threads, moving in step", "middle")
    p.note(380, 160, "(here, also one SIMD group)", "middle")
    p.path("M484 92H548")
    p.text(645, 28, "One thread", bold=True, anchor="middle")
    p.block(552, 42, 186, 78, PALE[BLUE], 6, BLUE)
    p.text(645, 74, "Row of x × row of", anchor="middle")
    p.text(645, 94, "weights, added up", anchor="middle")
    p.note(645, 142, "makes one output number", "middle")
    return p


def group_shapes():
    """In a wide group each thread needs its own row of weights; in a tall one, 32 threads share each row."""
    p = Picture(290)
    p.text(30, 28, "32 columns × 1 token", bold=True)
    p.cells(30, 42, [ORANGE] + [BLUE] * 31, 7)
    p.note(30, 76, "Reads 1 row of tokens and 32 rows of weights")
    p.text(30, 98, "to make 32 numbers")
    p.note(30, 134, "No two threads want the same weights.")
    p.text(400, 28, "8 columns × 32 tokens", bold=True)
    for row in range(32):
        p.cells(400, 42 + row * 7, [ORANGE] + [BLUE] * 7, 5)
    p.note(480, 60, "Reads 32 rows of tokens and")
    p.note(480, 78, "8 rows of weights")
    p.text(480, 100, "to make 256 numbers")
    p.note(480, 136, "All 32 orange threads want the")
    p.note(480, 154, "same row of weights.")
    return p


def blocks():
    """Making a 32 by 32 block uses every number that is read 32 times."""
    p = Picture(265)
    for x, title, many in ((20, "One number at a time", False), (400, "A block at a time", True)):
        p.text(x, 28, title, bold=True)
        size = 32 if many else 5
        p.block(x, 60, 120, 110, PALE[BLUE], 2)
        p.block(x, 80, 120, size, BLUE, 1)
        p.note(x + 60, 190, "tokens", "middle")
        p.text(x + 132, 121, "×", 18, anchor="middle")
        p.block(x + 146, 60, 60, 110, PALE[BLUE], 2)
        p.block(x + 156, 60, size, 110, BLUE, 1)
        p.note(x + 176, 190, "weights", "middle")
        p.text(x + 220, 121, "=", 18, anchor="middle")
        p.block(x + 236, 60, 60, 110, PALE[ORANGE], 2)
        p.block(x + 246, 80, size, size, ORANGE, 1)
        p.note(x + 266, 190, "answer", "middle")
        p.text(x, 224, "Read 64 rows, make 1,024 numbers" if many else "Read 2 rows, make 1 number")
        p.note(x, 245, "16 numbers for every row read" if many else "Half a number for every row read")
    return p


def meeting():
    """Sharing saves time if the chips meet once, but stopping after every step costs more than it saves."""
    p = Picture(280)
    p.key(140, 24, (BLUE, "GPU", 70), (GREEN, "Neural Engine", 130), (GRAY, "Stopping and joining", 160))
    p.text(20, 66, "GPU alone", bold=True)
    p.block(140, 50, 420, 22, BLUE)
    p.text(570, 66, "6.5 ms", bold=True)
    p.text(20, 118, "Meeting once", bold=True)
    p.block(140, 102, 367, 22, BLUE)
    p.block(140, 128, 180, 22, GREEN)
    p.text(518, 118, "5.7 ms", bold=True)
    p.text(20, 198, "Meeting after", bold=True)
    p.text(20, 217, "every step", bold=True)
    for i in range(8):
        x = 140 + i * 69.7
        p.block(x, 182, 45, 22, BLUE)
        p.block(x, 208, 22, 22, GREEN)
        p.block(x + 47, 182, 20.7, 48, GRAY)
    p.text(706, 198, "8.7 ms", bold=True)
    p.note(140, 262, "Bar lengths match the measured totals. How each step divides up is simplified.")
    return p


def stack():
    """MLX sits on Metal, which drives the GPU; Core ML is a separate path that picks the hardware."""
    p = Picture(330)
    p.box(290, 16, 180, 40, "Your Python code")
    for x, name, under, color in ((30, "NumPy", "array math", GRAY), (290, "MLX", "array math", BLUE),
                                  (550, "Core ML", "hand over a whole model", GREEN)):
        p.box(x, 96, 180, 54, name, under, color)
        p.path("M380 56V93" if x == 290 else f"M380 56V74H{x + 90}V93")
    p.box(290, 184, 180, 54, "Metal", "your GPU code", BLUE)
    p.arrow(380, 150, 380, 181)
    p.box(30, 272, 180, 40, "CPU")
    p.box(290, 272, 180, 40, "GPU", color=BLUE)
    p.box(550, 272, 180, 40, "Neural Engine", color=GREEN)
    p.arrow(120, 150, 120, 269)
    p.arrow(380, 238, 380, 269)
    p.arrow(640, 150, 640, 269)
    p.path("M570 150V255H440V269", dashed=True)
    p.path("M570 255H190V269", dashed=True)
    p.note(655, 204, "Apple picks:")
    p.note(655, 222, "any of three")
    return p


def overhead():
    """For one token, over half of MLX's time is overhead, yet it still finishes first."""
    output = [r["output"] for r in saved("checks.jsonl") if r["tool"] == "overhead"][0]
    found = re.findall(r"^([\w-]+) +\d+ ms +(up to )?([\d.]+) ms +([\d.]+) ms", output, re.M)
    names = {"numpy": "NumPy", "mlx": "MLX", "metal": "Our simple Metal", "coreml-cpu": "Core ML, CPU",
             "coreml-gpu": "Core ML, GPU*", "coreml-neural": "Core ML, Neural Engine*"}
    p = Picture(80 + len(found) * 34)
    p.key(210, 24, (GRAY, "Overhead", 100), (BLUE, "Math", 70))
    p.note(390, 24, "Time for 1 token. Shorter is better.")
    for i, (name, _, cost, total) in enumerate(found):
        y, cost, total = 40 + i * 34, float(cost) * 170, float(total) * 170
        p.text(198, y + 15, names[name], anchor="end")
        p.block(210, y, cost, 20, GRAY)
        p.block(212 + cost, y, total - cost - 2, 20, BLUE)
        p.text(218 + total, y + 15, f"{total / 170:.2f} ms", bold=True)
    p.note(210, 64 + len(found) * 34, "* The overhead shown is the most it could be.")
    return p


# --- Operate ------------------------------------------------------------------


def two_waits():
    """The first wait is silence while the prompt is read; the second is the gap between words."""
    p = Picture(170)
    p.text(30, 30, "You press Enter", bold=True)
    p.path("M31 38V52", arrow=False)
    p.block(30, 56, 260, 30, BLUE)
    p.text(160, 76, "Reading the prompt", color="#ffffff", anchor="middle")
    for i in range(11):
        p.block(294 + i * 40, 56, 24, 30, ORANGE)
    p.text(294, 30, "The first word appears", bold=True)
    p.path("M295 38V52", arrow=False)
    p.span(30, 288, 106, "First word: silence")
    p.span(294, 718, 106, "Writing speed: how fast the rest arrives")
    p.note(30, 158, "A longer prompt stretches the blue part. A bigger model or a crowd stretches both.")
    return p


def batching():
    """One at a time, people queue in silence; in a batch, everyone starts almost at once."""
    p = Picture(225)
    p.key(90, 24, (GRAY, "Waiting", 95), (ORANGE, "Getting an answer", 160))
    for x, title in ((20, "One at a time"), (395, "Batched")):
        p.text(x + 70, 56, title, bold=True)
        for i in range(4):
            y = 70 + i * 30
            p.note(x + 60, y + 15, f"Person {i + 1}", "end")
            if x == 20:
                if i:
                    p.block(x + 70, y, i * 66 - 2, 20, GRAY)
                p.block(x + 70 + i * 66, y, 64, 20, ORANGE)
            else:
                p.block(x + 70, y, 10, 20, GRAY)
                p.block(x + 82, y, 88, 20, ORANGE)
        p.path(f"M{x + 70} 200H{x + 335}")
        p.note(x + 335, 217, "time", "end")
    return p


def taxi_or_bus():
    """One at a time is a taxi: everyone else waits. Batching is a bus: the same trip carries them all."""
    p = Picture(255)
    p.text(30, 30, "One at a time: a taxi", bold=True)
    p.path("M30 160H345", INK, 2, arrow=False)
    p.block(50, 122, 104, 27, ORANGE, 8)
    p.block(70, 96, 62, 36, ORANGE, 10)
    p.block(78, 103, 46, 20, "#ffffff", 4)
    p.person(101, 123, INK, 0.62)
    p.wheel(76, 149)
    p.wheel(128, 149)
    for i in range(7):
        p.person(188 + i * 23, 160, LINE)
    p.note(30, 190, "1 rides. 7 wait for it to come back.")
    p.text(390, 30, "Batching: a bus", bold=True)
    p.path("M390 160H730", INK, 2, arrow=False)
    p.block(410, 76, 290, 72, GREEN, 10)
    for i in range(8):
        p.block(420 + i * 32, 86, 27, 30, "#ffffff", 3)
        p.person(433.5 + i * 32, 116, INK, 0.8)
    p.wheel(456, 149)
    p.wheel(650, 149)
    p.note(390, 190, "All 8 ride. It’s nearly the same trip.")
    p.note(380, 236, "The trip is reading the whole model from memory. You pay for it once, however many are on board.", "middle")
    return p


def memory_fixes():
    """Two settings take peak memory from 33.4 GB to 13.1, near the 9.9 GB we predicted."""
    p = Picture(170)
    p.note(230, 24, "Peak memory with 8 people. Shorter is better.")
    p.bars([("As it comes", 33.4, "33.4 GB"), ("Really copy saved chats", 24.7, "24.7 GB"),
            ("...and limit spare memory", 13.1, "13.1 GB")], 38, 230, 13)
    x = 230 + 9.9 * 13
    p.path(f"M{x:g} 32V142", SOFT, arrow=False, dashed=True)
    p.note(x, 160, "Predicted: 9.9 GB", "middle")
    return p


def bites():
    """Small bites of a long prompt pause everyone briefly; one giant bite freezes them for seconds."""
    p = Picture(235)
    p.key(170, 24, (BLUE, "Reading the book", 145), (ORANGE, "A token for everyone chatting", 200))
    rows = (("256 tokens", 14, 15, "0.24 s"), ("2,048 tokens", 46, 7, "0.51 s"), ("16,384 tokens", 390, 1, "3.71 s"))
    for i, (name, bite, count, freeze) in enumerate(rows):
        y = 58 + i * 50
        p.text(158, y + 17, name, anchor="end")
        x = 170
        for _ in range(count):
            p.block(x, y, 10, 24, ORANGE)
            p.block(x + 12, y, bite, 24, BLUE)
            x += bite + 14
        p.block(x, y, 10, 24, ORANGE)
        p.text(740, y + 17, freeze, bold=True, anchor="end")
    p.note(158, 44, "Size of each bite", "end")
    p.note(740, 44, "Longest freeze", "end")
    p.note(170, 222, "What the GPU does over time. A simplified picture, not drawn to scale.")
    return p


def small_shelf():
    """A shelf with 10 places cannot hold notes for 16 people, so yours are gone when you come back."""
    p = Picture(330)
    p.text(30, 28, "10 places for 16 people", bold=True)
    for i in range(10):
        p.block(30 + i * 36, 46, 30, 38, GREEN, 2)
        p.text(45 + i * 36, 70, str(i + 7), bold=True, anchor="middle")
    p.block(24, 86, 368, 6, SOFT, 1)
    for i in range(6):  # on the floor
        x = 58 + i * 58
        p.parts.append(f'<g transform="rotate({(-24, 14, -8, 22, -15, 9)[i]} {x} 134)">')
        p.block(x - 15, 115, 30, 38, ORANGE, 2)
        p.text(x, 139, str(i + 1), bold=True, anchor="middle")
        p.parts.append("</g>")
    p.person(450, 154, BLUE, 1.6)
    p.text(450, 146, "1", color="#ffffff", bold=True, anchor="middle")
    p.text(486, 66, "“I’m back! Where are my notes?”")
    p.note(486, 98, "On the floor. Person 1’s document is")
    p.note(486, 116, "read again from the start, and that")
    p.note(486, 134, "pushes out number 7’s, before 7 returns.")
    p.text(30, 206, "40 places for 16 people", bold=True)
    for i in range(20):
        full = i < 16
        p.block(30 + i * 35, 224, 29, 38, GREEN if full else "#ffffff", 2, None if full else GRAY)
        if full:
            p.text(44.5 + i * 35, 248, str(i + 1), bold=True, anchor="middle")
    p.block(24, 264, 706, 6, SOFT, 1)
    p.note(730, 288, "and 20 more places", "end")
    p.note(30, 288, "Everyone’s notes are waiting for them.")
    p.note(30, 316, "Requests that met the target: 2 of 32 with 10 places, all 32 with 40.")
    return p


def same_start():
    """A server can reuse a prompt only up to the first word that changed."""
    p = Picture(235)
    p.key(170, 24, (GREEN, "Kept from last time", 160), (BLUE, "Read again", 100))
    rows = (("Time at the top", [("Time", 60, BLUE), ("Instructions", 150, BLUE), ("Document", 260, BLUE), ("Question", 90, BLUE)]),
            ("Time at the end", [("Instructions", 150, GREEN), ("Document", 260, GREEN), ("Time", 60, BLUE), ("Question", 90, BLUE)]))
    for i, (title, parts) in enumerate(rows):
        y, x = 60 + i * 85, 170
        p.text(158, y + 24, title, bold=True, anchor="end")
        for name, width, color in parts:
            p.block(x, y, width - 2, 38, color)
            p.text(x + width / 2, y + 24, name, color="#ffffff" if color == BLUE else INK, anchor="middle")
            x += width
    p.note(170, 116, "The first thing changed, so nothing after it can be reused.")
    p.note(170, 201, "Everything before the change is reused.")
    return p


def thinking():
    """With 16 users the first word came after 0.55 seconds, but it was thinking; the answer took 8.5."""
    p = Picture(150)
    scale = 60
    p.key(60, 24, (GRAY, "Silence", 90), (BLUE, "Thinking", 95), (ORANGE, "The answer", 110))
    p.block(60, 44, 0.55 * scale - 2, 30, GRAY)
    p.block(60 + 0.55 * scale, 44, 7.95 * scale - 2, 30, BLUE)
    p.block(60 + 8.5 * scale, 44, 110, 30, ORANGE)
    p.path("M93 98V80")
    p.text(60, 114, "0.55 s: the clock says “first word”")
    p.path("M570 98V80")
    p.text(570, 114, "8.5 s: the answer starts", anchor="middle")
    return p


def overload():
    """Without a limit 69 of 100 people got a broken connection; with one, 68 were told to try again."""
    p = Picture(265)
    p.key(30, 24, (GREEN, "Answered", 100), (GRAY, "Told it’s busy", 120), (ORANGE, "Broken connection", 150))
    for x, title, good, color, note in ((30, "No limit", 31, ORANGE, "69 hung up on, with no explanation"),
                                        (400, "At most 32 at once", 32, GRAY, "68 told to try again")):
        p.text(x, 56, title, bold=True)
        for i in range(100):
            p.person(x + 8 + i % 20 * 16.5, 90 + i // 20 * 30, GREEN if i < good else color, 0.75)
        p.text(x, 236, f"{good} answered", bold=True)
        p.note(x, 254, note)
    return p


def trip():
    """Walking has no check-in, so it wins a short trip; the plane wins a long one, like the CPU and GPU."""
    p = Picture(240)
    p.key(210, 24, (GRAY, "Getting started (overhead)", 200), (BLUE, "Travelling (math)", 150))
    rows = (("Across the street", "a tiny job", (("On foot (CPU)", 4, 6), ("By plane (GPU)", 90, 2))),
            ("Across the world", "a huge job", (("On foot (CPU)", 4, 450), ("By plane (GPU)", 90, 20))))
    for i, (title, meaning, ways) in enumerate(rows):
        y = 46 + i * 92
        p.text(20, y + 24, title, bold=True)
        p.note(20, y + 43, meaning)
        for j, (name, start, travel) in enumerate(ways):
            top = y + j * 36
            p.text(248, top + 17, name, anchor="end")
            p.block(258, top + 2, start, 20, GRAY)
            p.block(260 + start, top + 2, travel, 20, BLUE)
            end = 260 + start + travel + 16
            if j == 0:
                p.person(end, top + 23, INK, 0.75)
            else:
                p.parts.append(f'<path transform="translate({end - 6:g} {top + 3})" fill="{INK}" d="M0 7'
                               'L3 7L6 10L12 10L8 1L11 1L18 10L25 10Q29 11.5 25 13L18 13L11 22L8 22L12 13L4 13z"/>')
            if i == j:
                p.text(end + 28 - 14 * (j == 0), top + 17, "gets there first", bold=True)
    p.note(258, 228, "Not to scale.")
    return p


PICTURES = [paths, cutting_text, writing_loop, one_layer, attention, doorway, amdahl, reading_again, kv_cache, rulers, spreading_types, letters, never_wait, room_to_grow,
            journey, threads, group_shapes, blocks, meeting, stack, trip, overhead, two_waits, batching, taxi_or_bus, memory_fixes,
            bites, small_shelf, same_start, thinking, overload]


def files():
    """Every picture, as {file name: contents}."""
    return {f"{draw.__name__}.svg": draw().svg(draw.__doc__) for draw in PICTURES}


if __name__ == "__main__":
    for name, contents in files().items():
        (ROOT / "diagrams" / name).write_text(contents)
    print(f"Drew {len(PICTURES)} pictures in diagrams/")
