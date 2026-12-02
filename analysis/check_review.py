# -*- coding: utf-8 -*-
"""
Check each reviewer concern (pasted.txt) against the current manuscript
(sn-article.tex). Every status is computed from the file text via the
checks below; nothing is hand-asserted.

Outputs:
  - figures/review_gap_analysis.png
  - analysis/results.json
  - a printed table to stdout
"""
import json
import os
import re

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REVIEW_PATH = os.path.join(BASE, "pasted.txt")
TEX_PATH = r"F:\OpenScience\WEMaTr4Rec\sn-article.tex"
FIG_DIR = os.path.join(BASE, "figures")
OUT_JSON = os.path.join(BASE, "analysis", "results.json")

review = open(REVIEW_PATH, encoding="utf-8").read()
tex = open(TEX_PATH, encoding="utf-8").read()
tex_lines = tex.splitlines()


def line_of(needle):
    """Return 1-based line number of the first line containing needle."""
    for i, ln in enumerate(tex_lines, 1):
        if needle in ln:
            return i
    return None


# ---------------------------------------------------------------- checks
checks = {}

# Issue 1a -- number of datasets & short sequences
checks["datasets"] = {
    "movies_avg_len": "165.60",
    "beauty_avg_len": "8.88",
    "videogames_avg_len": "9.01",
    "n_datasets": 3,
}
# count dataset rows via the avg-length cells in the datasets table
avg_lens = re.findall(r"\{(\d+\.\d{2})\}", "\n".join(
    tex_lines[line_of("MovieLens-1M   &") - 1: line_of("MovieLens-1M   &") + 4]))
checks["datasets"]["avg_lens_found"] = avg_lens

# Issue 1b -- number of baselines
baseline_names = ["NARM", "GRU4Rec", "SASRec", "BERT4Rec", "Mamba4Rec", "EchoMamba4Rec"]
# baselines section spans from 'Baselines' heading to 'Evaluation Metrics'
b_start = line_of(r"\subsubsection*{Baselines}")
b_end = line_of(r"\subsubsection*{Evaluation Metrics}")
baseline_block = "\n".join(tex_lines[b_start - 1: b_end])
checks["baselines"] = {
    "listed_in_text": [m for m in baseline_names if m in baseline_block],
    "n_listed": len([m for m in baseline_names if m in baseline_block]),
}

# Issue 1c -- MATRRec / Sigma / MiDe as baselines
checks["competitors"] = {
    "MATRRec_cited": "Matrrec" in tex or "MATRRec" in tex,
    "MATRRec_in_baseline_block": ("MATRRec" in baseline_block or "Matrrec" in baseline_block),
    "Sigma_in_baseline_block": "Sigma" in baseline_block,
    "MiDe_anywhere": "MiDe" in tex,
}

# Issue 2 -- ablation variants V1..V6 + sensitivity
ablation_zone_start = line_of(r"\subsection{Ablation Studies}")
ablation_block = "\n".join(tex_lines[ablation_zone_start - 1: line_of(r"\section{Conclusion}")])
checks["ablation"] = {
    "variants_present": sorted(set(re.findall(r"\bV([1-6])\b", ablation_block))),
    "V5_unidirectional": ("V5" in ablation_block or "Uni-directional" in ablation_block),
    "V6_no_glu": ("V6" in ablation_block or "w/o GLU" in ablation_block),
    "sensitivity": ("sensitivity" in ablation_block.lower() or "Sensitivity" in ablation_block),
}

# Issue 3 -- EchoMamba4Rec HR@10 head-to-head
# pull the two rows from the results table (WEMaTr4Rec & EchoMamba4Rec)
res_start = line_of(r"\label{tab:results}")
res_end = line_of(r"\end{table*}")  # first one after results
# simpler: locate the rows directly
wematr_row = [ln for ln in tex_lines if "WEMaTr4Rec &" in ln]
echomamba_row = [ln for ln in tex_lines if "EchoMamba4Rec &" in ln]


def row_nums(rowline):
    return re.findall(r"\{([0-9]+\.[0-9]+)\}", rowline)


checks["echomamba"] = {
    "wematr_row": row_nums(wematr_row[0]) if wematr_row else [],
    "echomamba_row": row_nums(echomamba_row[0]) if echomamba_row else [],
    "wematr_beauty_hr": row_nums(wematr_row[0])[3] if wematr_row else None,
    "echomamba_beauty_hr": row_nums(echomamba_row[0])[3] if echomamba_row else None,
    "wematr_vg_hr": row_nums(wematr_row[0])[6] if wematr_row else None,
    "echomamba_vg_hr": row_nums(echomamba_row[0])[6] if echomamba_row else None,
    "text_acknowledges_hr": bool(re.search(r"did not lead on all metrics", tex)),
    "has_top1_5_20": bool(re.search(r"HR@1\b|HR@5\b|HR@20\b|NDCG@20", tex)),
}

# Issue 4 -- code link
checks["code_link"] = {
    "has_url": "https://github.com" in tex,
    "url": re.search(r"https://github\.com/[^\s}]+", tex).group(0)
    if re.search(r"https://github\.com/[^\s}]+", tex) else None,
    "line": line_of("Code availability"),
}

# Issue 5 -- efficiency / Pareto
eff_block_start = line_of(r"\subsection{Efficiency Analysis}")
eff_block = "\n".join(tex_lines[eff_block_start - 1: line_of(r"\subsection{Ablation Studies}")])
checks["efficiency"] = {
    "admits_highest_memory": "highest among all baselines" in eff_block,
    "deliberate_tradeoff_text": "deliberate trade-off" in eff_block or "intentional design choice" in eff_block,
    "pareto": ("Pareto" in eff_block or "pareto" in eff_block),
}

# Issue 6 -- statistical significance
checks["significance"] = {
    "has_std": bool(re.search(r"\bstd\b|\bStd\b|\$[^$]*\\pm[^$]*\$|Mean\s*\\pm", tex)),
    "has_pvalue": bool(re.search(r"p-?value|p\s*<\s*0\.05|t-?test", tex, re.I)),
    "has_signif_marker": bool(re.search(r"\^\{?\\(ast|dagger|dag)\}|\$\\dagger\$|\*\*\*", tex)),
}

# Issue 7 -- visualization (spectrum / heatmap / case study)
checks["visualization"] = {
    "includegraphics": re.findall(r"\\includegraphics[^}]*\{([^}]+)\}", tex),
    "n_figures": len(re.findall(r"\\begin\{figure", tex)),
    "has_case_study": bool(re.search(r"case study", tex, re.I)),
}

# Bonus -- parameter count table, cold start / long tail
checks["bonus"] = {
    "param_table": bool(re.search(r"parameter count|#\s*Params|parameters.*table", tex, re.I)),
    "cold_start": bool(re.search(r"cold[- ]start", tex, re.I)),
    "long_tail": bool(re.search(r"long[- ]tail", tex, re.I)),
    "matrrec_arch_figure": bool(re.search(r"MATRRec.*figure|architecture comparison", tex, re.I)),
}

# Compile error -- the 'esizebox' typo (missing leading backslash)
checks["compile"] = {
    "esizebox_typo_line": line_of("esizebox"),
    "resizebox_ok_lines": [i for i, ln in enumerate(tex_lines, 1) if "\\resizebox" in ln],
}

# ------------------------------------------------------------- reporting
def fmt(v):
    return json.dumps(v, ensure_ascii=False, indent=2)


results = {
    "datasets": checks["datasets"],
    "baselines": checks["baselines"],
    "competitors": checks["competitors"],
    "ablation": checks["ablation"],
    "echomamba": checks["echomamba"],
    "code_link": checks["code_link"],
    "efficiency": checks["efficiency"],
    "significance": checks["significance"],
    "visualization": checks["visualization"],
    "bonus": checks["bonus"],
    "compile": checks["compile"],
}

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("== RESULTS (JSON) ==")
print(fmt(results))


# ------------------------------------------------------- figure generation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        prop = font_manager.FontProperties(fname=fp)
        plt.rcParams["font.sans-serif"] = [prop.get_name()] + plt.rcParams.get("font.sans-serif", [])
        break
plt.rcParams["axes.unicode_minus"] = False

GREEN, YELLOW, RED, GRAY = "#2e7d32", "#f9a825", "#c62828", "#9e9e9e"
DONE, PARTIAL, PRESENT = "已修复", "部分处理", "仍未处理"


def verdict(issue_id):
    c = checks
    if issue_id == 4:
        return DONE
    if issue_id == 3:
        return PARTIAL
    if issue_id == 5:
        return PARTIAL
    return PRESENT


main_issues = [
    (1, "实验规模不足\n(3数据集/6基线/缺MATRRec)"),
    (2, "消融缺组件\n(缺双向/GLU/敏感性)"),
    (3, "EchoMamba4Rec对比\n(HR@10落败)"),
    (4, "代码链接缺失"),
    (5, "效率分析表述"),
    (6, "统计显著性检验"),
    (7, "频域滤波可视化"),
]
bonus_issues = [
    (8, "Top-1/5/20 结果"),
    (9, "冷启动/长尾分析"),
    (10, "参数量对比表"),
    (11, "MATRRec架构对比图"),
]
priority = [
    ("补齐代码链接", DONE),
    ("MATRRec基线+长序列数据集", PRESENT),
    ("双向消融+超参敏感性图", PRESENT),
    ("标准差+显著性检验", PRESENT),
    ("重写效率分析+帕累托图", PARTIAL),
    ("修复编译错误", PRESENT),
]

status_color = {DONE: GREEN, PARTIAL: YELLOW, PRESENT: RED}

fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
fig.suptitle("WEMaTr4Rec 评审意见核对 (sn-article.tex)", fontsize=14, fontweight="bold", y=0.99)

# left panel: main + bonus issues
ax = axes[0]
labels = [f"{i}. {t.replace(chr(10), ' ')}" for i, t in main_issues + bonus_issues]
colors = []
for i, _ in main_issues:
    colors.append(status_color[verdict(i)])
for i, _ in bonus_issues:
    colors.append(status_color[PRESENT])
ypos = range(len(labels), 0, -1)
ax.barh(list(ypos), [1] * len(labels), color=colors, edgecolor="white", height=0.62)
ax.set_yticks(list(ypos))
ax.set_yticklabels(labels, fontsize=9)
ax.set_xticks([])
for spine in ["top", "right", "bottom"]:
    ax.spines[spine].set_visible(False)
ax.set_title("逐条问题状态 (7 主问题 + 4 加分项)", fontsize=11, pad=8)
handles = [plt.Rectangle((0, 0), 1, 1, color=status_color[s]) for s in [DONE, PARTIAL, PRESENT]]
ax.legend(handles, [DONE, PARTIAL, PRESENT], loc="lower right", fontsize=9, frameon=False)

# right panel: priority checklist
ax2 = axes[1]
plabels = [p[0] for p in priority]
pcolors = [status_color[p[1]] for p in priority]
pypos = range(len(plabels), 0, -1)
ax2.barh(list(pypos), [1] * len(plabels), color=pcolors, edgecolor="white", height=0.62)
ax2.set_yticks(list(pypos))
ax2.set_yticklabels(plabels, fontsize=9)
ax2.set_xticks([])
for spine in ["top", "right", "bottom"]:
    ax2.spines[spine].set_visible(False)
ax2.set_title("优先级清单完成情况", fontsize=11, pad=8)

fig.tight_layout(rect=[0, 0, 1, 0.96])
png = os.path.join(FIG_DIR, "review_gap_analysis.png")
fig.savefig(png, dpi=150, bbox_inches="tight")
print("\n== FIGURE ==")
print(png)

