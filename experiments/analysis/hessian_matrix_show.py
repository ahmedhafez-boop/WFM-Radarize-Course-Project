from pathlib import Path as _Path
import sys as _sys

_REPO_ROOT = _Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / 'src'
_EXPERIMENT_DIRS = (
    _REPO_ROOT / 'experiments' / 'pipeline',
    _REPO_ROOT / 'experiments' / 'rotation',
    _REPO_ROOT / 'experiments' / 'rotation' / 'temporal',
    _REPO_ROOT / 'experiments' / 'finetuning',
    _REPO_ROOT / 'experiments' / 'mapping',
    _REPO_ROOT / 'experiments' / 'evaluation',
)
for _path in (_REPO_ROOT, _SRC_ROOT, *_EXPERIMENT_DIRS):
    if str(_path) not in _sys.path:
        _sys.path.insert(0, str(_path))

import numpy as np

# Define a 2D loss surface function (a combination of a bowl and a saddle shape)
# f(x, y) = 0.5 * (x^2 - y^2) + 0.1 * x^4 + 0.1 * y^4
# Let's pick a test point, say (1.5, -1.0), to compute concrete numbers for the visualization
x_val, y_val = 1.5, -1.0

# Function value
z_val = 0.5 * (x_val**2 - y_val**2) + 0.1 * x_val**4 + 0.1 * y_val**4

# Gradient: [df/dx, df/dy]
# df/dx = x + 0.4 * x^3
# df/dy = -y + 0.4 * y^3
df_dx = x_val + 0.4 * (x_val**3)
df_dy = -y_val + 0.4 * (y_val**3)

# Hessian matrix elements:
# d2f/dx2 = 1 + 1.2 * x^2
# d2f/dy2 = -1 + 1.2 * y^2
# d2f/dxdy = 0
h11 = 1.0 + 1.2 * (x_val**2)
h22 = -1.0 + 1.2 * (y_val**2)
h12 = 0.0
h21 = 0.0

print(f"Point: ({x_val}, {y_val})")
print(f"Loss value z: {z_val}")
print(f"Gradient: [{df_dx}, {df_dy}]")
print(f"Hessian: [[{h11}, {h12}], [{h21}, {h22}]]")
