// Multi-page PDF test, built by build.sh from PNGs at 200/300 ppi:
// page 1: one upright full-page scan
// page 2: two scans, both sideways in opposite directions: the first is turned by the PDF
//         (pixels upright), the second has its pixels stored sideways (e.g. a phone photo)
// page 3: a landscape sheet whose pixels are stored sideways, so the whole page reads sideways
#set page(width: auto, height: auto, margin: 0pt)
#image("build/0000.png", width: 1165in / 200)
#pagebreak()
#set page(margin: 10mm)
#rotate(90deg, reflow: true, image("build/0001a.png", width: 120mm))
#v(8mm)
#image("build/0001b-sideways.png", height: 120mm)
#pagebreak()
#set page(margin: 0pt)
#image("build/0001c-sideways.png", height: 180mm)
