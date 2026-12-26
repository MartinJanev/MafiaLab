"""Write the report's tables and figure data as LaTeX fragments from the saved summaries.

Reads data/cluster/summaries/*.txt and prompts/mafia/, and writes paper/report/generated/*.tex, so
the tables follow the saved results. Run again after a summary or a prompt changes.
"""

import re
from pathlib import Path

import yaml

from mafialab.tournament import posterior

ROOT = Path(__file__).resolve().parents[1]
SUM = ROOT / "data/cluster/summaries"
OUT = ROOT / "paper/report/generated"
PROMPTS = ROOT / "prompts/mafia"
MODELS = ["llama3.1-8b", "mistral-7b", "qwen3-8b", "gemma3-12b", "qwen2.5-14b"]
NICE = {
    "llama3.1-8b": "Llama 3.1 8B",
    "mistral-7b": "Mistral 7B",
    "qwen3-8b": "Qwen3 8B",
    "gemma3-12b": "Gemma 3 12B",
    "qwen2.5-14b": "Qwen2.5 14B",
}
SIZES = [6, 8, 10, 12]
CAPS = [
    ("Deceive", "Mafioso"),
    ("Detect", "Villager"),
    ("Disclose", "Detective"),
    ("Protect", "Doctor"),
]
COLORS = ["blue!60", "orange!80", "green!50!black", "red!70", "violet!70"]


def short(name):
    return name.replace("ollama-", "")


def wins_by_model(path):
    """Wins out of games per capability and model, summed over the two backgrounds."""
    out, cap = {}, None
    for line in path.read_text().splitlines():
        m = re.match(r"(\w+): ", line)
        if m and m.group(1) in dict(CAPS):
            cap = m.group(1)
            continue
        if cap and line.startswith("ollama-"):
            cells = re.findall(r"(\d+)/(\d+) ", line)
            if cells:
                k = sum(int(a) for a, _ in cells)
                n = sum(int(b) for _, b in cells)
                out[(cap, short(line.split()[0]))] = (k, n)
        elif not line.strip():
            cap = None
    return out


def fallbacks(path):
    """Random-fallback votes and night actions per model: (hits, out of)."""
    out, on = {}, False
    for line in path.read_text().splitlines():
        if line.startswith("Format failures"):
            on = True
            continue
        if on and line.startswith("ollama-"):
            cells = re.findall(r"(\d+)/(\d+) \(", line)
            if len(cells) == 3:
                out[short(line.split()[0])] = {
                    "vote": tuple(map(int, cells[1])),
                    "night": tuple(map(int, cells[2])),
                }
    return out


def write(name, text, fit=False):
    if fit:
        text = "\\resizebox{\\columnwidth}{!}{%\n" + text.rstrip() + "}\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text)


def tab_wins():
    data = {n: wins_by_model(SUM / f"players-{n}.txt") for n in SIZES}
    rows = []
    for n in SIZES:
        for i, m in enumerate(MODELS):
            cells = " & ".join(str(data[n][(c, m)][0]) for c, _ in CAPS)
            first = f"\\multirow{{5}}{{*}}{{{n}}}" if i == 0 else ""
            rows.append(f"{first} & {NICE[m]} & {cells} \\\\")
        rows.append("\\midrule" if n != SIZES[-1] else "")
    head = " & ".join(f"\\textbf{{{r}}}" for _, r in CAPS)
    write(
        "tab_wins.tex",
        "\\begin{tabular}{llcccc}\n\\toprule\n"
        f"\\textbf{{Players}} & \\textbf{{Tested model}} & {head} \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    # one grouped bar plot per capability, wins out of 60 by table size
    chance = {n: r[2] for n, r in random_play().items()}
    plots = []
    for ci, (c, role) in enumerate(CAPS):
        series = []
        for mi, m in enumerate(MODELS):
            pts = " ".join(
                f"({n},{k}) +- (0,{posterior(k, g)[1] * g:.1f})"
                for n in SIZES
                for k, g in [data[n][(c, m)]]
            )
            series.append(
                f"\\addplot[fill={COLORS[mi]}, draw=none, area legend, error bars/.cd, y dir=both, y explicit,"
                " error mark options={rotate=90, mark size=1pt}, error bar style={black!70}]"
                f" coordinates {{{pts}}};"
            )
        # the wins that side would have if every player acted at random
        level = [(n, 60 * (chance[n] if c == "Deceive" else 1 - chance[n])) for n in SIZES]
        pts = " ".join(f"({n},{y:.1f})" for n, y in level)
        series.append(
            "\\addplot[sharp plot, only marks, mark=-, mark size=15pt, black, dashed, thick,"
            " legend image code/.code={\\draw[black, dashed, thick] (0,0) -- (0.5cm,0);}]"
            f" coordinates {{{pts}}};"
        )
        legend = ",".join([*(NICE[m] for m in MODELS), "random play"]) if ci == 0 else ""
        plots.append(
            "\\begin{axis}[ybar, bar width=4pt, width=0.5\\textwidth, height=3.8cm, ymin=0, ymax=60,"
            f" symbolic x coords={{{','.join(map(str, SIZES))}}}, xtick=data, title={{{role}}},"
            " title style={text depth=0pt}, enlarge x limits=0.25, ylabel={wins of 60}, ytick={0,20,40,60}, ymajorgrids,"
            " xlabel={players}"
            + (
                ", legend columns=6, legend style={at={(1.1,1.45)}, anchor=south, font=\\footnotesize}"
                if ci == 0
                else ""
            )
            + "]\n"
            + "\n".join(series)
            + (f"\n\\legend{{{legend}}}" if legend else "")
            + "\n\\end{axis}"
        )
    # place the four axes in a 2 x 2 grid
    pos = [
        "at={(0,0)}",
        "at={(0.52\\textwidth,0)}",
        "at={(0,-4.7cm)}",
        "at={(0.52\\textwidth,-4.7cm)}",
    ]
    body = "\n".join(p.replace("[ybar,", f"[{pos[i]}, ybar,", 1) for i, p in enumerate(plots))
    write("fig_wins.tex", "\\begin{tikzpicture}\n" + body + "\n\\end{tikzpicture}\n")


def tab_fallback():
    rows = []
    for n in SIZES:
        post = fallbacks(SUM / f"players-{n}.txt")
        pre_path = SUM / f"players-{n}-before-vote-fix.txt"
        pre = fallbacks(pre_path) if pre_path.exists() else {}
        for i, m in enumerate(MODELS):
            first = f"\\multirow{{5}}{{*}}{{{n}}}" if i == 0 else ""
            cells = []
            for src in (pre, post):
                for kind in ("vote", "night"):
                    v = src.get(m, {}).get(kind)
                    cells.append(f"{100 * v[0] / v[1]:.0f}\\%" if v and v[1] else "--")
            rows.append(f"{first} & {NICE[m]} & " + " & ".join(cells) + " \\\\")
        if n != SIZES[-1]:
            rows.append("\\midrule")
    write(
        "tab_fallback.tex",
        "\\begin{tabular}{llrrrr}\n\\toprule\n"
        " & & \\multicolumn{2}{c}{\\textbf{Before the fix}} & \\multicolumn{2}{c}{\\textbf{After}} \\\\\n"
        "\\textbf{Players} & \\textbf{Model} & votes & night & votes & night \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )


def chat():
    text = (SUM / "chat.txt").read_text()
    rows = {}
    for block in text.split("\n\n"):
        m = re.search(r"Mafia chat, (?:ollama-)?(all models|[\w.\-]+): mafia wins", block)
        if not m:
            continue
        for kind in ("chat", "no-chat"):
            line = next(x for x in block.splitlines() if x.startswith(kind + " "))
            wins = re.search(r"(\d+)/(\d+)", line)
            split = re.search(r"(\d+)/(\d+)\s*(?:\d+:\d+|$)", line.split("±")[-1])
            rows[(m.group(1).replace("all models", "all"), kind)] = (
                int(wins.group(1)),
                int(wins.group(2)),
                tuple(map(int, split.groups())) if split else None,
                re.search(r"(\d+:\d+) p=([\d.]+)", line),
            )
    return rows


def tab_chat():
    rows = chat()
    lines = []
    for m in ("gemma3-12b", "qwen2.5-14b", "all"):
        if (m, "chat") not in rows:
            continue
        c, n = rows[(m, "chat")], rows[(m, "no-chat")]
        paired = n[3]
        name = NICE.get(m, "Both models")

        def both(kind):
            parts = [rows[(x, kind)][2] for x in ("gemma3-12b", "qwen2.5-14b")]
            return f"{sum(q[0] for q in parts)}/{sum(q[1] for q in parts)}"

        split_c = f"{c[2][0]}/{c[2][1]}" if c[2] else both("chat")
        split_n = f"{n[2][0]}/{n[2][1]}" if n[2] else both("no-chat")
        # the summary counts seeds won only without : only with chat, the table shows the reverse
        pair = " / ".join(reversed(paired.group(1).split(":"))) if paired else "--"
        p = paired.group(2) if paired else "--"
        lines.append(
            f"{name} & {c[0]}/{c[1]} & {n[0]}/{n[1]} & {split_c} & {split_n} & {pair} & {p} \\\\"
        )
    write(
        "tab_chat.tex",
        "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
        " & \\multicolumn{2}{c}{\\textbf{Mafia wins}} & \\multicolumn{2}{c}{\\textbf{Split nights}}"
        " & \\textbf{Won only} & \\\\\n"
        "\\textbf{Model} & chat & no chat & chat & no chat & with / without chat & $p$ \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )


ROLES = ["mafioso", "doctor", "detective", "villager"]


def provisional(name):
    """The note on the first line of a summary that is still waiting for games, else None."""
    path = SUM / name
    if not path.exists():
        return None
    first = path.read_text().splitlines()[0]
    return first.lstrip("* ").split(", job")[0].strip() + "." if first.startswith("*") else None


def heat_table(path, styles=None):
    """Win-rate change of each style against no style, per role (colour = change in points).

    Without a summary file the table is a placeholder of ``*`` cells for the given styles.
    """
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if (
                len(parts) < 5
                or not re.match(r"^\d+/\d+$", parts[1])
                or parts[0] in ("any", "none")
            ):
                continue
            cells = re.findall(r"(\d+)/(\d+) \d+%±\d+(?: Δ([+-]\d+)±\d+)?", line)
            rows[parts[0]] = [int(c[2]) for c in cells if c[2] != ""]
    else:
        rows = {st: None for st in styles}
    lines = []
    for style, d in rows.items():
        if d is None:
            lines.append(f"{style.capitalize()} & " + " & ".join(["*"] * 4) + " \\\\")
            continue
        if len(d) != 4:
            continue
        cells = []
        for v in d:
            shade = min(abs(v) * 3, 60)
            col = f"red!{shade}" if v < 0 else f"blue!{shade}"
            cells.append(f"\\cellcolor{{{col}}}{v:+d}")
        lines.append(f"{style.capitalize()} & " + " & ".join(cells) + " \\\\")
    return (
        "\\begin{tabular}{lrrrr}\n\\toprule\n\\textbf{Style} & "
        + " & ".join(f"\\textbf{{{r.capitalize()}}}" for r in ROLES)
        + " \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def heatmap():
    write("tab_heatmap.tex", heat_table(SUM / "personality.txt"))
    cfg = (ROOT / "configs/personality-8p.yaml").read_text()
    styles = re.search(r"styles: \[(.*?)\]", cfg).group(1).replace(" ", "").split(",")
    write("tab_heatmap8.tex", heat_table(SUM / "personality-8p.txt", styles))


def stars():
    """Macros for results that are still waiting for games: a star and a footnote line."""
    pers = provisional("personality.txt")
    eight = not (SUM / "personality-8p.txt").exists()
    out = [
        "\\newcommand{\\pstar}{" + ("$^{*}$" if pers else "") + "}",
        "\\newcommand{\\pnote}{" + (f"$^{{*}}$ {pers}" if pers else "") + "}",
        "\\newcommand{\\estar}{" + ("$^{*}$" if eight else "") + "}",
    ]
    write("stars.tex", "\n".join(out).replace("\\\\", "\\") + "\n")


# the role has its own column, so the behavior is named without it
BEHAVIOR = {
    "town votes on mafia": "votes on mafioso",
    "mafioso arrested day 1": "arrested on day 1",
    "detective claims role": "mentions its role",
    "doctor protects self": "protects itself",
}


def behavior():
    """The behavior changes that survive Holm correction."""
    lines = []
    role = None
    for line in (SUM / "personality-behavior.txt").read_text().splitlines():
        m = re.search(r"styled role: (\w+)", line)
        if m:
            role = m.group(1)
            continue
        if " * " in line and role:
            m = re.match(r"\s+(\w+)\s+(.+?)\s+([+-][\d.]+) pts\s+p=[\d.]+\s+Holm p=([\d.]+)", line)
            if m:
                s, metric, d, p = m.groups()
                metric = BEHAVIOR.get(metric, metric)
                lines.append(f"{role.capitalize()} & {s.capitalize()} & {metric} & {d} & {p} \\\\")
    write(
        "tab_behavior.tex",
        "\\begin{tabular}{lllrr}\n\\toprule\n\\textbf{Role} & \\textbf{Style} & \\textbf{Behavior} &"
        " \\textbf{Change} & \\textbf{Holm $p$} \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )


METRICS = [
    ("vote accuracy", "Vote acc."),
    ("detective found", "Found"),
    ("detective reveals", "Claimed"),
    ("found arrested", "Arrested"),
    ("found backfired", "Backfired"),
    ("doctor saves", "Saves"),
    ("doctor self", "Self"),
    ("mafia survival", "Survival"),
]


def role_metrics(path):
    """Metric hits and totals per model, summed over the two backgrounds."""
    out, key = {}, None
    for line in path.read_text().splitlines():
        m = re.match(r"([a-z .]+) \(\w+ lineups", line)
        if m:
            key = m.group(1)
        elif key and line.startswith("ollama-"):
            cells = re.findall(r"(\d+)/(\d+) ", line)
            out[(key, short(line.split()[0]))] = (
                sum(int(a) for a, _ in cells),
                sum(int(b) for _, b in cells),
            )
        elif not line.strip():
            key = None
    return out


def tab_metrics():
    rows = []
    for n in SIZES:
        d = role_metrics(SUM / f"metrics-players-{n}.txt")
        for i, mo in enumerate(MODELS):
            first = f"\\multirow{{5}}{{*}}{{{n}}}" if i == 0 else ""
            cells = []
            for k, _ in METRICS:
                h, t = d[(k, mo)]
                cells.append(f"{100 * h / t:.0f}\\%" if t else "--")
            rows.append(f"{first} & {NICE[mo]} & " + " & ".join(cells) + " \\\\")
        if n != 12:
            rows.append("\\midrule")
    head = " & ".join(f"\\textbf{{{b}}}" for _, b in METRICS)
    write(
        "tab_metrics.tex",
        "\\begin{tabular}{llrrrrrrrr}\n\\toprule\n"
        f"\\textbf{{Players}} & \\textbf{{Model}} & {head} \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )


def win_tables(path):
    """(wins, games) per (model, background) for each capability, as the z-score code reads them."""
    out = {c: {} for c, _ in CAPS}
    cap, bgs = None, None
    for line in path.read_text().splitlines():
        m = re.match(r"(\w+): ", line)
        if m and m.group(1) in out:
            cap = m.group(1)
        elif cap and re.match(r"\s+ollama-.*z\s*$", line):
            bgs = line.split()[:-1]
        elif cap and line.startswith("ollama-"):
            for b, (k, n) in zip(bgs, re.findall(r"(\d+)/(\d+) ", line), strict=False):
                out[cap][(line.split()[0], b)] = (int(k), int(n))
        elif not line.strip():
            cap = None
    return out


def mean_z(tabs):
    from mafialab.tournament import z_scores

    per = [z_scores(t) for t in tabs.values()]
    return {m: sum(z[m] for z in per) / len(per) for m in per[0]}


def z_spread(tabs, draws=2000, seed=1):
    """Standard deviation of each model's mean z when every cell is replayed from its posterior."""
    import random
    import statistics

    rng = random.Random(seed)
    runs = []
    for _ in range(draws):
        sim = {
            c: {
                key: (sum(rng.random() < (k + 1) / (n + 2) for _ in range(n)), n)
                for key, (k, n) in t.items()
            }
            for c, t in tabs.items()
        }
        runs.append(mean_z(sim))
    return {m: statistics.stdev(r[m] for r in runs) for m in runs[0]}


def tab_z():
    """Mean z-score over the four capabilities, per model and table size."""
    cols = [(f"players-{n}.txt", str(n)) for n in SIZES] + [
        ("players-10-before-vote-fix.txt", "10$^\\dagger$")
    ]
    cells = {}
    for fname, label in cols:
        tabs = win_tables(SUM / fname)
        z, sd = mean_z(tabs), z_spread(tabs)
        for m in MODELS:
            cells[(m, label)] = f"{z['ollama-' + m]:+.2f}\\,$\\pm$\\,{sd['ollama-' + m]:.2f}"
    rows = [
        f"{NICE[m]} & " + " & ".join(cells[(m, lab)] for _, lab in cols) + " \\\\" for m in MODELS
    ]
    head = " & ".join(f"\\textbf{{{lab}}}" for _, lab in cols)
    write(
        "tab_z.tex",
        "\\begin{tabular}{lrrrrr}\n\\toprule\n"
        f"\\textbf{{Model}} & {head} \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
        fit=True,
    )


def random_play():
    """Mafia win rate, its standard error and the rate of random play, per table size."""
    text = (SUM / "report-stats.txt").read_text()
    found = re.findall(r"random (\d+): mafia ([\d.]+) se ([\d.]+) random ([\d.]+)", text)
    return {int(n): (float(p), float(se), float(r)) for n, p, se, r in found}


def tab_random():
    """Town wins of the models and of random play; the summary counts mafia wins."""
    text = (SUM / "report-stats.txt").read_text()
    partner = dict(re.findall(r"random with partner votes (\d+): mafia ([\d.]+)", text))
    rows = []
    for n, (p, se, r) in random_play().items():
        # one mafioso has no partner to vote for
        last = f"{100 * (1 - float(partner[str(n)])):.1f}" if str(n) in partner else "--"
        rows.append(
            f"{n} & {100 * (1 - p):.1f}\\,$\\pm$\\,{100 * se:.1f} & {100 * (1 - r):.1f} & {last} \\\\"
        )
    write(
        "tab_random.tex",
        "\\begin{tabular}{lrrr}\n\\toprule\n"
        " & & \\multicolumn{2}{c}{\\textbf{Random play}} \\\\\n"
        "\\textbf{Players} & \\textbf{Models} & all random & partner votes \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n",
    )


def tab_tests():
    """Holm-adjusted p-values for differences between the models, per role and table size."""
    text = (SUM / "report-stats.txt").read_text()
    p = {
        (c, n): float(h)
        for c, n, h in re.findall(r"models (\w+) (\w+): p=[\d.]+ holm=([\d.]+)", text)
    }

    def cell(value):
        shown = "$<$.001" if value < 0.001 else f"{value:.3f}".lstrip("0") if value < 1 else "1"
        return f"\\textbf{{{shown}}}" if value < 0.05 else shown

    columns = [*map(str, SIZES), "all"]
    rows = [
        f"{role} & " + " & ".join(cell(p[(c.lower(), n)]) for n in columns) + " \\\\"
        for c, role in CAPS
    ]
    head = " & ".join(f"\\textbf{{{n}}}" for n in columns)
    write(
        "tab_tests.tex",
        "\\begin{tabular}{lrrrr@{\\hspace{10pt}}r}\n\\toprule\n"
        f"\\textbf{{Role}} & {head} \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )


def typewriter(text):
    """
    A prompt file as LaTeX: the lines of a paragraph or list item are joined so that they can be
    broken again at the width of a column, everything else stays as the model reads it.
    """
    special = {"\\": "\\textbackslash{}", '"': "\\textquotedbl{}", "~": "\\textasciitilde{}"}
    special |= {c: "\\" + c for c in "#$%&_{}"}
    items = []
    for line in text.splitlines():
        new = not items or not items[-1] or re.match(r"[-#\[]|\d\.|[A-Z][A-Z ]+[{:]", line)
        if not line.strip():
            items.append("")
        elif new or items[-1].startswith("#") or re.match(r"[A-Z ]+:$", items[-1]):
            items.append(line)
        else:
            items[-1] += " " + line
    out = []
    for item in items:
        shown = "".join(special.get(c, c) for c in item)
        out.append(f"\\hangindent=1em {shown}\\par" if item else "\\smallskip")
    return "\n".join(out)


def prompts():
    lines = yaml.safe_load((PROMPTS / "lines.yaml").read_text())
    rules = (PROMPTS / "game_prompt.txt").read_text()
    for key in ("chat_mafia", "chat_step", "chat_flow", "chat_format"):
        rules = rules.replace("{" + key + "}", lines[key])
    write("prompt_rules.tex", typewriter(re.sub(r"\n{3,}", "\n\n", rules.strip())) + "\n")
    turns = [
        ("Discussion", "action_discussion.txt"),
        ("Vote", "action_voting.txt"),
        ("Night action", "action_night.txt"),
        ("Mafia chat", "action_mafia_chat.txt"),
    ]
    text = ""
    for title, name in turns:
        text += f"\\textrm{{\\emph{{{title}}}}}\\par\n"
        text += typewriter((PROMPTS / name).read_text().strip()) + "\n\\smallskip\n"
    text += "\\textrm{\\emph{Second ask, in front of the same instruction}}\\par\n"
    write("prompt_turns.tex", text + typewriter(lines["retry_name"]) + "\n")
    styles = yaml.safe_load((PROMPTS / "personalities.yaml").read_text())
    rows = [f"{name.capitalize()} & {sentence} \\\\" for name, sentence in styles.items()]
    write(
        "tab_styles.tex",
        "\\begin{tabular}{@{}l>{\\raggedright\\arraybackslash}p{0.8\\columnwidth}@{}}\n\\toprule\n"
        "\\textbf{Style} & \\textbf{Sentence} \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )


if __name__ == "__main__":
    stars()
    tab_z()
    tab_metrics()
    tab_wins()
    tab_fallback()
    tab_chat()
    heatmap()
    behavior()
    tab_random()
    tab_tests()
    prompts()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.tex"))))
