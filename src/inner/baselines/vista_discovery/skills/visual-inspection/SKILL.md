---
name: visual-inspection
description: VISTA's method - look at the rendered solution, inspect regions closely, and read exact pixels before concluding anything from the picture.
---

# Visual inspection (VISTA)

The render shows what the current program actually produced. Use it before you conclude:

1. `view_solution` to see the whole solution.
2. `inspect` to enlarge regions where something may be wrong or improvable.
3. `read_pixels` when you need exact colours rather than an impression.

State what the picture shows that the numbers do not, then decide the next edit. Geometry
errors - an overlap, an element out of bounds, a wasted gap - are often visible in the
render and invisible in a single score.
