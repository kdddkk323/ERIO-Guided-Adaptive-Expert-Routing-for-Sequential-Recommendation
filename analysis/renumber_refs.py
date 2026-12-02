# -*- coding: utf-8 -*-
"""Renumber \bibitem entries by order of first citation in the body text,
and verify no undefined/missing citations.

Usage: renumber_refs.py <file.tex>
"""
import re
import sys

path = sys.argv[1]
t = open(path, encoding="utf-8").read()

# split body vs bibliography
m = re.search(r"\\begin\{thebibliography\}", t)
body = t[:m.start()]
bib = t[m.start():]

# citation order from body
cite_pat = re.compile(r"\\cite\{([^}]*)\}")
order = []
for mm in cite_pat.finditer(body):
    for k in mm.group(1).split(","):
        k = k.strip()
        if k and k not in order:
            order.append(k)

# parse bibitems: each \bibitem{key} ... up to next \bibitem
bibitems = {}
rest = bib
items = []
pos = 0
# find all \bibitem{key}
for bm in re.finditer(r"\\bibitem\{([^}]*)\}", bib):
    key = bm.group(1)
    start = bm.end()
    nxt = re.search(r"\\bibitem\{", bib[start:])
    end = bib.find("\\bibitem{", start)
    # find the END of this entry: next \bibitem or end of thebibliography
    end = re.search(r"\\bibitem\{", bib[start:])
    endpos = bib.find("\\bibitem{", start)
    if endpos == -1:
        endpos = bib.find("\\end{thebibliography}")
    entry = bib[bm.start():endpos]
    bibitems[key] = entry

# check
cited = set(order)
defined = set(bibitems.keys())
uncited = defined - cited
missing = cited - defined
print("cited keys:", len(cited))
print("defined keys:", len(defined))
print("uncited (in bib but never cited):", sorted(uncited) if uncited else "none")
print("missing (cited but no bibitem):", sorted(missing) if missing else "none")

# rebuild bibliography in citation order (uncited appended at end)
reordered = []
for k in order:
    reordered.append(bibitems[k])
for k in sorted(uncited):
    reordered.append(bibitems[k])

new_bib = "\\begin{thebibliography}{" + str(len(order) + len(uncited)) + "}\n" \
          + "\n".join(reordered) + "\n\\end{thebibliography}\n"
# preserve everything AFTER the bibliography (e.g. \end{document})
tail_start = bib.find("\\end{thebibliography}")
tail = bib[tail_start + len("\\end{thebibliography}"):]
out = t[:m.start()] + new_bib + tail
open(path, "w", encoding="utf-8").write(out)
print("renumbered ->", path)
