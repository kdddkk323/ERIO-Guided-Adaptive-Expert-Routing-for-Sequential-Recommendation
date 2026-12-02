# -*- coding: utf-8 -*-
"""Convert ERIO-ABSM.tex (IEEEtran) -> ERIO-ABSM-wsdm.tex (acmart sigconf, WSDM format)."""
src = r"F:\OpenScience\sessions\2026-08-16-2244\deliverables\ERIO-ABSM.tex"
dst = r"F:\OpenScience\sessions\2026-08-16-2244\deliverables\ERIO-ABSM-wsdm.tex"

t = open(src, encoding="utf-8").read()

# 1. header
header = r"""\documentclass[sigconf,anonymous,review]{acmart}
\AtBeginDocument{\settopmatter{printacmref=false}}
\setcopyright{none}
\usepackage{amsmath}
\usepackage{amsthm}
\usepackage{booktabs}
\usepackage{url}
\usepackage{graphicx}
\graphicspath{{figures/}}
\usepackage{tikz}
\usetikzlibrary{shapes.geometric, arrows.meta, positioning, fit}
\usepackage{xcolor}
\newtheorem{definition}{Definition}
\newtheorem{axiom}{Axiom}

\title{ERIO-Guided Adaptive Expert Routing for Sequential Recommendation}

\begin{document}

\begin{abstract}
"""
# extract the abstract body (between \begin{abstract} and \end{abstract})
import re
m = re.search(r"\\begin\{abstract\}\n(.*?)\\end\{abstract\}", t, re.S)
abstract = m.group(1)
body_start = m.end()
kw = re.search(r"\\begin\{IEEEkeywords\}\n(.*?)\\end\{IEEEkeywords\}", t, re.S)
keywords = kw.group(1).strip().replace("\n", " ")

out = header + abstract + r"""
\end{abstract}

\keywords{""" + keywords + r"""}

\maketitle
"""

# 2. body: skip the old preamble + abstract + keywords, keep from first \section onward
sec = re.search(r"(\\section\{Introduction\})", t[body_start:], re.S)
body = t[body_start:][sec.start():]

# 3. remove IEEE-specific \markboth and anything after \end{document}
body = re.sub(r"\\markboth\{.*?\}\{\}", "", body, flags=re.S)
# keep thebibliography and \end{document}
body = body.replace("\\begin{thebibliography}{9}", "\\begin{thebibliography}{9}")

out += body
open(dst, "w", encoding="utf-8").write(out)
print("written", dst, len(out), "chars")
