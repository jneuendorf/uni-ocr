// Multi-page PDF test: page 1 = one full-page scan, page 2 = two scans, the second stored
// sideways and rotated back by the PDF (like a landscape scan in a portrait PDF).
// Built by build.sh; inputs are PNGs at 200/300 ppi so the pipeline can recover the resolution.
#set page(width: auto, height: auto, margin: 0pt)
#image("build/0000.png", width: 1165in / 200)
#pagebreak()
#set page(margin: 10mm)
#image("build/0001a.png", width: 120mm)
#v(8mm)
#rotate(90deg, reflow: true, image("build/0001b-sideways.png", height: 120mm))
