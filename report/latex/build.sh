#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs
pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=outputs main.tex > outputs/build_pass1.log
biber --input-directory=outputs --output-directory=outputs main > outputs/biber.log
pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=outputs main.tex > outputs/build_pass2.log
pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=outputs main.tex > outputs/build_pass3.log
cp outputs/main.pdf outputs/RecycleVision_Rapport_Serif.pdf
pdfinfo outputs/RecycleVision_Rapport_Serif.pdf | grep -E 'Pages:|Page size:'
