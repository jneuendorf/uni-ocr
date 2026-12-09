// Snippet for the multi-page PDF test (page 3): a landscape sheet with a simple diagram,
// stored sideways like a landscape page fed through a portrait scanner.
#set page(width: 180mm, height: auto, margin: 10mm)
#set text(lang: "de", size: 11pt)

*Beispiel (DFA).* Der Automat $A$ akzeptiert genau die Wörter über ${a, b}$ mit einer geraden Anzahl
von $a$. Zustand $q_0$ ist Start- und Endzustand.

#let state(x, label, final: false) = place(dx: x - 8mm, dy: 12mm, circle(radius: 8mm, stroke: 0.8pt,
  inset: 0pt, align(center + horizon, if final { circle(radius: 6.5mm, stroke: 0.8pt,
  align(center + horizon, label)) } else { label })))
#let arrow(x1, y1, x2, y2) = {
  place(line(start: (x1, y1), end: (x2, y2), stroke: 0.8pt))
  let s = if x2 > x1 { -1 } else { 1 }
  place(polygon(fill: black, (x2, y2), (x2 + s * 2.5mm, y2 - 1.2mm), (x2 + s * 2.5mm, y2 + 1.2mm)))
}
#box(width: 120mm, height: 40mm, {
  arrow(10mm, 20mm, 32mm, 20mm)
  state(40mm, $q_0$, final: true)
  state(100mm, $q_1$)
  arrow(48mm, 16mm, 92mm, 16mm)
  arrow(92mm, 24mm, 48mm, 24mm)
  place(dx: 69mm, dy: 9mm, $a$)
  place(dx: 69mm, dy: 26mm, $a$)
  place(dx: 38mm, dy: 30mm, $b$)
  place(dx: 98mm, dy: 30mm, $b$)
})
