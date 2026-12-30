# G_x and conjugate points — visualizer

**Go to https://cconn30.github.io/gx-visualizer/ to access the visualizer.**

Interactive page for the Monard–Qi disks (D_R, g_κ), g_κ = (1+κr²)² dr² + r² dθ² (see [this paper](https://arxiv.org/abs/2510.09518)) to supplement my current study of transport twistor space techniques to show that disks with conjugate points have nonzero (0,1)-Dolbeault cohomology.
This visualizer shows the curves G_x ⊂ 𝒢 = [−R,R]_p × S¹_ϑ of geodesics through a point x, and that
G_x, G_y are tangent at γ iff x, y are conjugate along γ (κ u_x u_y = −(1+κp²)).

- `index.html` — the visualizer (self-contained; open in a browser). AI assisted
- `test_formulas.py` - numerical tests of the formulas behind the visualizer (i.e., the formulas derived in my notes working with these objects). Non-AI assisted.

## Running the tests in Python
The tests require Python 3 with numpy and scipy. This script prints the results of three checks:

1. **Geodesics.** The formula z(u)=e^{iϑ}(u − ip)e^{iκpu} agrees with a numerical solution of the geodesic equations. Expected error is around 5e-4 due to sampling sizes.
2. **The curve G_x.** The geodesic labeled g_x(α) passes through x. Expected error is around 1e-15 due to rounding.
3. **Conjugate points.** In one example, geodesics leaving x refocus at the point y with κ u_x u_y = −(1+κp²). Their distance from y shrinks quadratically with respect to the angle of rotation.