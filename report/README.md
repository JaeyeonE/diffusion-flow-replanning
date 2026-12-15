# Report

[Read the final report](../docs/AI50201_UJUMONJI_Final_Project_Report.pdf). The [LaTeX source](paper/main.tex) and its figure PDFs are in [`paper/`](paper/).

To render the figures from the archived analysis, install the `report` extra and run the following from the repository root.

```bash
python -m pip install -e '.[report]'
python report/paper/make_figure.py --output-dir runs/report-figures
```

To build the paper with a TeX distribution that provides `latexmk` and BibTeX, run `latexmk -pdf main.tex` from `report/paper/`.
