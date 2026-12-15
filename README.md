# Two-layer beam with a weak interface: creep damage and time to failure

Supplementary code for the article "Moment closure of the long-term strength problem for a two-layer beam with a weak interface" (K. A. Khvostunkov; submitted to *International Journal of Damage Mechanics*).

The model: a two-layer beam in three-point bending, scalar damage of each layer (Kachanov–Rabotnov kinetics), interface that is ideal, rigid-plastic (Kelly–Tyson), elastic (Cox–Newmark type) or elastic-plastic. The output is the dimensionless time to failure of the mid-section, t* = B1·κ0^n·t (the first layer's kinetic coefficient B1, the initial curvature κ0 of the ideal undamaged beam).

## Files

| File | Purpose |
|---|---|
| `beam_ep.py` | Beam model with ideal, elastic and elastic-plastic interface (moment closure along the span). Class `Beam`. |
| `kt_direct.py` | Direct fibre solver for the Kelly–Tyson regime and the ideal interface (2000 cells per layer). Functions `kt_time`, `ideal_time`. |
| `fe2d.py` | 2D plane-stress finite-element model of half the beam with shear springs at the layer boundary (ideal, elastic, elastic-plastic interface). |
| `fe_run.py` | Driver for the finite-element check; writes the damage and kinematics history to `fe_<tag>.json`. |

## Requirements

Python 3, NumPy, SciPy.

## Default parameters

n = 3, η = h1/b = 0.2, E1/E2 = 380/210, ω* = 0.99. Notation: `g` = B2/B1, `Bl` = βL/2 (dimensionless interface stiffness), `Theta` = Θ = τy/τ_ideal (bond degree).

## Usage

```python
from kt_direct import kt_time, ideal_time
t, layer, min_dxi = kt_time(Th=0.5, g=100)   # Kelly–Tyson regime, t* = 0.0274
t_id, layer_id = ideal_time(g=100)           # ideal interface, t* = 0.590
```

`kt_time` returns the time to failure, the governing layer (1 = lower, 2 = upper) and the minimum of ξ2 − ξ1 (the Kelly–Tyson closure applies while it is positive).

```python
from beam_ep import Beam
r = Beam(g=100, Bl=60, Theta=0.5).run()      # elastic-plastic interface
print(r['t'], r['layer'])
```

`Theta=1e9` gives an elastic interface; a very large `Bl` approaches the ideal interface.

```
python fe_run.py <tag> <Bl> <g> <Theta>
python fe_run.py ep60_05 60 100 0.5
```

`Bl <= 0` is the ideal interface, `Theta >= 1e8` an elastic one. The run takes from seconds to a few minutes and writes `fe_<tag>.json`.

## Reference values

| Case | t* |
|---|---|
| Kelly–Tyson, n = 3, g = 1, Θ = 0.8 | 8.364 |
| Kelly–Tyson, n = 3, g = 100, Θ = 0.5 | 0.0274 |
| Kelly–Tyson, n = 10, g = 100, Θ = 0.5 | 0.7845 |
| Ideal interface, n = 3, g = 1 / 100 | 6.194 / 0.590 |
| Elastic interface, g = 100, βL/2 = 20 | 0.3550 |
| Elastic-plastic, g = 100, βL/2 = 60, Θ = 1 | 0.4468 |

## Citation

To be added after publication (DOI).

## License

See `LICENSE`.


