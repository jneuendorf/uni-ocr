# Folgen und Reihen

Eine Folge $(a_n)$ heißt **konvergent** gegen $a$, wenn für jedes $\epsilon > 0$ ein $N$ existiert mit

$$|a_n - a| < \epsilon \quad \text{für alle } n \geq N.$$

Satz (Weierstraß): Jede beschränkte, monotone Folge ist konvergent. Die geometrische Reihe erfüllt für $|q| < 1$:

$$\sum_{k=0}^{\infty} q^k = \frac{1}{1 - q}$$

```python
def summe(n):
    return sum(range(n + 1))
```
