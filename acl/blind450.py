"""Recompute the Non-Dev-450 comparisons (450 issues outside Dev-50). Pass --plot to redraw Figure 1 with ReportLab."""
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "inkling/results/swebench"
scores = defaultdict(dict)
seconds = defaultdict(float)
for group in ("baselines", "loopbridge"):
    with (DATA / f"swebench_per_item_{group}.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["in_dev50"] == "false":
                arm = row["arm"]
                scores[arm][row["instance_id"]] = int(row["resolved"])
                seconds[arm] += float(row["llm_seconds"])

ids = sorted(scores["orig_3_3"])
n = len(ids)
lb = [f"lb_4_1_stage2_s{s}" for s in (42, 43, 44)]
comparisons = ["distilled_1_1_35m", "orig_2_2", "orig_3_3", "orig_4_4"]
# A resampled unit contains all three evaluations of a given issue.
counts = [sum(scores[a][i] for a in lb) for i in ids]
deltas = {a: [k - 3 * scores[a][i] for i, k in zip(ids, counts)] for a in comparisons}
rng = random.Random(0)
samples = defaultdict(list)
for _ in range(5000):
    draw = rng.choices(range(n), k=n)
    for a, d in deltas.items():
        samples[a].append(100 * sum(d[j] for j in draw) / (3 * n))

# The mean of per-run time/solved ratios counts the cost of failed attempts.
points = {}
for label, runs in [("LoopBridge 4/1", lb), ("Stage 1", ["lb_4_1_stage1"]),
                    ("Distilled 1/1", [comparisons[0]])] + [
                        (f"{i}/{i}", [f"orig_{i}_{i}"]) for i in range(1, 5)]:
    rate = 100 * mean(mean(scores[a].values()) for a in runs)
    cost = mean(seconds[a] / sum(scores[a].values()) for a in runs)
    points[label] = cost, rate
    print(f"{label:16} {rate:.2f}%   {mean(seconds[a] for a in runs)/n:.2f} s/issue   {cost:.2f} s/solved")
print(f"Non-Dev-{n} (outside Dev-50)   difference (pp)   95% paired percentile CI (unadjusted)")
for a, d in deltas.items():
    q = quantiles(samples[a], n=1000, method="inclusive")
    print(f"{a:19} {100 * mean(d) / 3:+7.2f}          [{q[24]:+.2f}, {q[974]:+.2f}]")

pilot_path = DATA / "historical_pilot155_ids.json"
if pilot_path.exists():
    import json
    meta = json.loads(pilot_path.read_text(encoding="utf-8"))
    p155 = set(meta["historical_pilot155_instance_ids"])
    g3 = set(meta["gold_smoke_3_ids"])
    for tag, excl in [("Non-Dev-308 (excl. pilot155)", p155),
                      ("Non-Dev-447 (excl. gold3)", g3),
                      ("Non-Dev-306 (excl. both)", p155 | g3)]:
        sub = [i for i in ids if i not in excl]
        m = len(sub)
        d = [sum(scores[a][i] for a in lb) - 3 * scores["distilled_1_1_35m"][i] for i in sub]
        r0 = random.Random(0)
        bs = [100 * sum(d[j] for j in r0.choices(range(m), k=m)) / (3 * m) for _ in range(5000)]
        q = quantiles(bs, n=1000, method="inclusive")
        print(f"{tag:26} {100 * mean(d) / 3:+7.2f}          [{q[24]:+.2f}, {q[974]:+.2f}]  (N={m})")


def plot():
    import reportlab
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas

    for font in ("Vera", "VeraBd"):
        path = Path(reportlab.__file__).parent / "fonts" / f"{font}.ttf"
        pdfmetrics.registerFont(TTFont(font, str(path)))
    c = Canvas(str(HERE / "figures/blind450.pdf"), pagesize=(226, 141),
               initialFontName="Vera", invariant=True)
    c.setTitle("Resolution and cost on 450 issues outside Dev-50")
    c.setAuthor("")
    ink, red, blue = map(HexColor, ["#243346", "#C63D0D", "#1651AC"])

    def x(v):
        return 31 + (v - 125) * 190 / 240

    def y(v):
        return 30 + (v - 55) * 107 / 25

    c.setLineWidth(0.36)
    c.setStrokeColor(HexColor("#D6DDE3"))
    c.setFillColor(ink)
    c.setFont("Vera", 8)
    for t in range(55, 81, 5):
        c.line(31, y(t), 221, y(t))
        c.drawRightString(27, y(t)-2.8, str(t))
    for t in range(150, 351, 50):
        c.line(x(t), 30, x(t), 137)
        c.drawCentredString(x(t), 19, str(t))
    c.setFont("Vera", 8.7)
    c.drawCentredString(126, 4, "Model seconds per resolved issue")
    c.saveState()
    c.translate(8, 83.5)
    c.rotate(90)
    c.drawCentredString(0, 0, "Issues resolved (%)")
    c.restoreState()
    for name, dx, dy in [("1/1", 0, 6), ("2/2", 0, -12), ("3/3", 0, 6),
                         ("4/4", 0, 6), ("LoopBridge 4/1", 16, 8),
                         ("Distilled 1/1", 0, -13)]:
        cost, rate = points[name]
        u, v = x(cost), y(rate)
        c.setFont("VeraBd", 8.5)
        if name.startswith("Loop"):
            c.setFillColor(red)
            c.circle(u, v, 4.4, stroke=0, fill=1)
            c.setFillColor(HexColor("#FFFFFF"))
            c.circle(u, v, 1.7, stroke=0, fill=1)
            c.setFillColor(red)
        elif name.startswith("Dist"):
            c.setFillColor(blue)
            c.rect(u-3, v-3, 6, 6, stroke=0, fill=1)
        else:
            c.setFillColor(ink)
            c.circle(u, v, 2.8, stroke=0, fill=1)
        c.drawCentredString(u+dx, v+dy, name)
    c.save()


if "--plot" in sys.argv:
    plot()
