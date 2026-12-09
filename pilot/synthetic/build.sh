#!/bin/sh
# Rebuild the synthetic test inputs in pilot/scans/. Needs typst; run from anywhere.
set -e
cd "$(dirname "$0")"
mkdir -p build ../masters
typst compile --ppi 200 0000-synthetic.typ ../scans/0000-synthetic.png
cp ../scans/0000-synthetic.png build/0000.png
typst compile --ppi 300 0001a-satz.typ build/0001a.png
typst compile --ppi 300 0001b-uebung.typ build/0001b.png
uv run python -c "from PIL import Image; Image.open('build/0001b.png').rotate(90, expand=True).save('build/0001b-sideways.png')"
typst compile --ppi 300 0001c-automat.typ build/0001c.png
uv run python -c "from PIL import Image; Image.open('build/0001c.png').rotate(-90, expand=True).save('build/0001c-sideways.png')"
typst compile 0001-multipage.typ ../scans/0001-multipage.pdf
typst compile --ppi 400 0000-synthetic.typ ../masters/0002-master.png
rm -r build
