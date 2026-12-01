"""Build the arXiv preprint from the single source latex/main.tex (the ACL-style source, compiled with tectonic).

Changes: preprint option, author, figure paths, code URL at the end of the abstract.
Output: arxiv/main.tex, arxiv/main.pdf, arxiv/main.bbl, arxiv/arxiv.tar.gz (main.tex, main.bbl, acl.sty, acl_natbib.bst,
figs/*.pdf) and arxiv/ARXIV_SUBMISSION.md (metadata with the abstract as plain text). Needs tectonic and pdfinfo.

usage: python paper/build_arxiv.py
"""
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

P = Path(__file__).resolve().parent
SRC, OUT = P / "latex", P / "arxiv"
URL = "https://github.com/yanghu819/loopbridge"

SUBS = [
    (r"\usepackage[review]{acl}", r"\usepackage[preprint]{acl}"),
    (r"\author{Anonymous ACL submission}", r"\author{Yang Hu}"),
    ("{../figs/", "{figs/"),
    ("\\end{abstract}", f"Code, results and per-item outputs: \\url{{{URL}}}.\n\\end{{abstract}}"),
    ("in the anonymous supplementary material", f"at \\url{{{URL}}}"),
]


def main():
    tex = "\\ifx\\XeTeXrevision\\undefined\\pdfoutput=1\\fi\n" + (SRC / "main.tex").read_text()
    for a, b in SUBS:
        assert a in tex, f"pattern not found in latex/main.tex: {a[:60]}"
        tex = tex.replace(a, b)
    # PDF metadata (title, author) for the public build only; the review build stays without it
    title = re.search(r"\\title\{([^}]*)\}", tex).group(1)
    assert tex.count("\\begin{document}") == 1
    tex = tex.replace("\\begin{document}",
                      f"\\hypersetup{{pdftitle={{{title}}},pdfauthor={{Yang Hu}}}}\n\\begin{{document}}")
    # generated table rows (paper_figs.py tab_*.tex) are inlined so the arXiv source is one file
    tex = re.sub(r"\\csname @@input\\endcsname \.\./figs/(\S+\.tex)",
                 lambda m: (P / "figs" / m.group(1)).read_text().strip(), tex)
    # the arXiv source is public: no trailing LaTeX comments, and only the figures the paper uses (old figure files in
    # paper/figs, e.g. removed results, must not ship)
    tex = "\n".join(re.sub(r"(?<!\\)\s+%\s.*$", "", line) for line in tex.splitlines()) + "\n"
    OUT.mkdir(exist_ok=True)
    shutil.rmtree(OUT / "figs", ignore_errors=True)
    (OUT / "figs").mkdir()
    (OUT / "main.tex").write_text(tex)
    for f in ("acl.sty", "acl_natbib.bst", "references.bib"):
        shutil.copy(SRC / f, OUT / f)
    used = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figs/([^}]+)\}", tex)))
    figs = [P / "figs" / u for u in used]
    for f in figs:
        shutil.copy(f, OUT / "figs" / f.name)
    n_figs = len(re.findall(r"\\begin\{figure\*?\}", tex))   # figure environments (one is pseudocode, no image)
    subprocess.run(["tectonic", "-X", "compile", "--keep-intermediates", "main.tex"], cwd=OUT, check=True)
    with tarfile.open(OUT / "arxiv.tar.gz", "w:gz") as t:
        for f in ("main.tex", "main.bbl", "acl.sty", "acl_natbib.bst"):
            t.add(OUT / f, arcname=f)
        for f in figs:
            t.add(OUT / "figs" / f.name, arcname=f"figs/{f.name}")
    pages = re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(OUT / "main.pdf")], capture_output=True,
                                                          text=True).stdout).group(1)
    abstract = tex[tex.index("\\begin{abstract}") + 16:tex.index("\\end{abstract}")]
    (OUT / "ARXIV_SUBMISSION.md").write_text(SUBMISSION.format(title=title, pages=pages, figs=n_figs, url=URL, abstract=plain(abstract)))
    print("wrote", OUT / "arxiv.tar.gz", (OUT / "arxiv.tar.gz").stat().st_size, "bytes;", pages, "pages")


def plain(t):
    """LaTeX abstract -> arXiv plain text."""
    t = re.sub(r"Code, results and per-item outputs: \\url\{[^}]*\}\.", "", t)
    t = re.sub(r"(\d)\$\\times\$([A-Za-z0-9])", r"\1x\2", t)
    t = re.sub(r"\$([0-9.]+)\\times\$", r"\1x", t)
    t = re.sub(r"\$([0-9.]+)\$--\$([0-9.]+)\\times\$", r"\1-\2x", t)
    t = re.sub(r"\$(\d)\\times(\d)\$", r"\1x\2", t)
    t = re.sub(r"\\(?:emph|texttt)\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\$([+-]?[0-9.]+)\^\{\\ast\}\$", r"\1*", t)
    t = re.sub(r"\$([+-]?[0-9.]+)\^\\ast\$", r"\1*", t)
    t = re.sub(r"\$([<>])([0-9.]+)\\%\$", r"\1\2%", t)
    t = re.sub(r"\$([+-]?[0-9.]+)\\%\$", r"\1%", t)
    t = re.sub(r"\$([+-]?[0-9.]+)\$", r"\1", t)
    t = re.sub(r"\$([a-z]/[a-z])\$", r"\1", t)
    t = re.sub(r"\$([a-z])\$", r"\1", t)
    t = re.sub(r"\$(\([a-z],\s*[a-z]\))\$", r"\1", t)        # $(m,n)$
    t = re.sub(r"\$([a-z])\s*\{?\\ge\}?\s*([a-z0-9]+)\$", r"\1 >= \2", t)
    t = re.sub(r"\$([a-z])\s*\{?\\le\}?\s*([a-z0-9]+)\$", r"\1 <= \2", t)
    t = re.sub(r"\$([a-z])\s*\{?([<>=])\}?\s*10\^\{([^}]+)\}\$", r"\1 \2 10^\3", t)
    t = re.sub(r"\$([A-Za-z])\s*\{?([<>=])\}?\s*([A-Za-z0-9.]+)\$", r"\1 \2 \3", t)   # $n<m$, $r{=}0$, $N{=}830$
    t = t.replace(r"$\tau^2$", "tau^2").replace(r"\#", "#").replace(r"\_", "_")
    t = re.sub(r"vs\.\\\s+", "vs. ", t).replace("\\%", "%")
    t = t.replace("---", " - ").replace("--", "-").replace("~", " ")
    assert "\\" not in t and "$" not in t, t
    return " ".join(t.split()) + f" Code: {URL}"


SUBMISSION = """# arXiv submission (generated by paper/build_arxiv.py; fill in at https://arxiv.org/submit)

Upload: paper/arxiv/arxiv.tar.gz (main.tex + main.bbl + acl.sty + acl_natbib.bst + figs/). Built and checked with
tectonic; arXiv compiles it with pdflatex from the included main.bbl (check its preview PDF after upload).

Title:
{title}

Authors:
Yang Hu

Primary category: cs.CL (Computation and Language)
Cross-list: cs.LG (Machine Learning)

Comments:
{pages} pages, {figs} figures. Code, per-item results and a script that recomputes every number: {url}

License: CC BY 4.0

Abstract (plain text):
{abstract}
"""


if __name__ == "__main__":
    main()
    # the published copies: paper/loopbridge.pdf and paper/ARXIV_SUBMISSION.md
    shutil.copy(OUT / "main.pdf", P / "loopbridge.pdf")
    shutil.copy(OUT / "ARXIV_SUBMISSION.md", P / "ARXIV_SUBMISSION.md")
