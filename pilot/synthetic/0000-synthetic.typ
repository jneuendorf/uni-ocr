// Synthetic smoke-test page for the pilot harness (printed, not handwritten).
#set page(width: 148mm, height: auto, margin: 12mm)
#set text(lang: "de", size: 11pt)

= Folgen und Reihen

Eine Folge $(a_n)$ heißt *konvergent* gegen $a$, wenn für jedes $epsilon > 0$ ein $N$ existiert mit

$ |a_n - a| < epsilon quad "für alle" n >= N. $

Satz (Weierstraß): Jede beschränkte, monotone Folge ist konvergent. Die geometrische Reihe erfüllt für $|q| < 1$:

$ sum_(k=0)^infinity q^k = 1 / (1 - q) $

```python
def summe(n):
    return sum(range(n + 1))
```
