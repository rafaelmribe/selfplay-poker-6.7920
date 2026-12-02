#!/bin/bash
# Builds slides.pdf from deck.tex (cover + 2 lightning-talk slides + 10-slide appendix, per the course template).
set -e
cd "$(dirname "$0")"
for pass in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error deck.tex > /dev/null; done
mv deck.pdf slides.pdf
rm -f *.aux *.log *.nav *.out *.snm *.toc
echo "built slides.pdf ($(pdfinfo slides.pdf 2>/dev/null | awk '/Pages/{print $2}') pages)"
