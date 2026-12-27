"""Build the three paper pages: reports/paper{1,2,3}_*.html.

Usage: python -m src.eval.paper_pages
Each page lives in its own module (src/eval/pages/paper1.py, paper2.py, paper3.py); shared helpers are in
src/eval/pages/common.py. Numbers are read from results/summary.csv and the run folders.
"""
from src.core import Paths
from src.eval.pages import paper1, paper2, paper3
from src.eval.pages.common import (CROPS, CSS, PAGES, Results, cards, esc, kpis, our_setup_block,  # noqa: F401
                                   page, pipeline, table, ul)


def main():
    paths = Paths()
    r = Results(paths)
    out = paths.root / "reports"
    for key, mod in (("paper1_tinysiamese", paper1), ("paper2", paper2), ("paper3_enh_pretrain", paper3)):
        (out / PAGES[key]).write_text(mod.build(r, paths))
        print(out / PAGES[key])


if __name__ == "__main__":
    main()
