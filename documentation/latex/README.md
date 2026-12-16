# LaTeX sources

`official/` is the five-page course report. `detailed/` is the same report with the technical supplement.

- `main.tex` uses `icml_layout.tex`, which follows the ICML 2026 formatting rules (6.75 x 9 in text block, two columns, 10 pt Times on 11 pt leading). Compile with `latexmk -pdf main.tex`.
- `official_template.tex` uses the official ICML 2026 style kit instead. Download https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip, put `icml2026.sty`, `icml2026.bst`, `algorithm.sty`, `algorithmic.sty` and `fancyhdr.sty` next to it, and compile it twice with `pdflatex`.
- The `*_table.tex` files are written by `code/generate_latex_tables.py`. Figures come from `code/reproduce_results.py` and `code/plot_development_diagnostics.py`.
