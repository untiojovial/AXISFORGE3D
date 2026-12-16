#!/bin/bash
# Build the upload package for the International Journal of Intelligent Robotics and Applications (Springer).
#
#   publication/ijira/make_package.sh TEMPLATE_DIR OUT_DIR
#
# TEMPLATE_DIR holds sn-jnl.cls and sn-mathphys-num.bst from Springer Nature's LaTeX author support package
# (content 18782940 v12; not redistributed in this repository). The sources are those of
# publication/intelligent_service_robotics; tables and figures must already be generated (see its README).
#
# OUT_DIR receives:
#   single_anonymized/   manuscript.pdf, ESM_1.pdf, latex_source.zip (with the template, the .bbl and every figure)
#   double_anonymized/   manuscript_anonymous.pdf, ESM_1_anonymous.pdf, title_page.pdf (no source: the LaTeX source
#                        holds the author block, so it is sent only after acceptance or if the editor asks)
#   ethics_statement.pdf, cover_letter.md, SHA256SUMS
set -euo pipefail
TPL=$(cd "$1" && pwd); OUT=$(mkdir -p "$2" && cd "$2" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd); SRC=$HERE/../intelligent_service_robotics
WORK=$(mktemp -d)
cp -r "$SRC"/. "$WORK"/
cp "$TPL"/sn-jnl.cls "$TPL"/sn-mathphys-num.bst "$WORK"/
cd "$WORK"
build() { for i in 1 2 3; do pdflatex -interaction=nonstopmode -no-shell-escape "$1" >/dev/null 2>&1 || true; [ $i = 1 ] && bibtex "$1" >/dev/null 2>&1 || true; done; }
for d in supplementary main supplementary_anonymous main_anonymous; do rm -f $d.aux $d.bbl $d.out; build $d; done
pdflatex -interaction=nonstopmode title_page >/dev/null 2>&1; pdflatex -interaction=nonstopmode title_page >/dev/null 2>&1
pdflatex -interaction=nonstopmode irb_statement >/dev/null 2>&1
for d in supplementary main supplementary_anonymous main_anonymous; do
  if grep -q '^!' $d.log; then echo "LaTeX error in $d"; grep -A3 '^!' $d.log | head; exit 1; fi
  if grep -qE 'Reference .* undefined|Citation .* undefined' $d.log; then echo "undefined reference in $d"; exit 1; fi
done
mkdir -p "$OUT"/single_anonymized "$OUT"/double_anonymized
cp main.pdf "$OUT"/single_anonymized/manuscript.pdf
cp supplementary.pdf "$OUT"/single_anonymized/ESM_1.pdf
cp main_anonymous.pdf "$OUT"/double_anonymized/manuscript_anonymous.pdf
cp supplementary_anonymous.pdf "$OUT"/double_anonymized/ESM_1_anonymous.pdf
cp title_page.pdf "$OUT"/double_anonymized/title_page.pdf
cp irb_statement.pdf "$OUT"/ethics_statement.pdf
cp "$HERE"/cover_letter.md "$OUT"/cover_letter.md
# LaTeX source: what the article needs to compile, nothing else (no editorial records, no repository files)
mkdir -p src/figures src/tables
cp main.tex confirmation.tex confirmation_x.tex discussion.tex conclusion.tex references.bib main.bbl sn-jnl.cls sn-mathphys-num.bst src/
cp supplementary.aux src/  # cross-references to Online Resource 1 (xr); remove if the editor builds the ESM separately
for f in $(grep -ho '\\input{tables/[^}]*}' main.tex confirmation.tex confirmation_x.tex | sed 's/\\input{//; s/}//'); do cp "$f.tex" src/tables/; done
for f in $(grep -ho 'includegraphics\(\[[^]]*\]\)\?{figures/[^}]*}' main.tex confirmation.tex confirmation_x.tex | sed 's/.*{//; s/}//'); do cp "$f" src/figures/; done
(cd src && zip -qr "$OUT"/single_anonymized/latex_source.zip .)
(cd src && pdflatex -interaction=nonstopmode main >/dev/null 2>&1 && pdflatex -interaction=nonstopmode main >/dev/null 2>&1; if grep -q '^!' main.log; then echo "source zip does not compile on its own"; exit 1; fi)
(cd "$OUT" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
rm -rf "$WORK"
echo "package written to $OUT"; cat "$OUT"/SHA256SUMS
