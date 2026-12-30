# Counting saddle points with the argument principle

Follow a circle in the complex plane and its image under the derivative
$\Phi'$. The winding number around zero estimates the number of zeros minus
the number of poles inside the original circle. A zero of $\Phi'$ is a
saddle candidate.

Run the demo locally with Node.js and npm. From the repository root, run

```bash
cd argument-principle-viz
npm ci
npm run dev
```

Open the local URL printed by Vite. Change the radius and watch the winding
number as the contour passes a zero or pole. A sampled curve can miss fast
changes near the origin. A contour through a zero or pole makes the count
undefined.

Use `npm run build` for a static build. The [React component](src/ArgumentPrincipleViz.jsx)
contains the numerical calculations and both canvases. For interval-based
checks, see the [saddle audit](../phasecraft/experiments/bm24_saddle_audit_p1/).
