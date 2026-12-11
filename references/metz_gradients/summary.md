# Gradients are not all you need

Source: Metz et al., arXiv 2111.05803

What it does

Why gradients through long unrolls and contacts fail.

Details, copied from the old README

- Metz et al., "Gradients are not all you need" (arXiv 2111.05803, HTML): chaos failure traced "to the spectrum of the Jacobian"; contact: "sharp changes in object velocity before and after a contact"; Brax Ant, 400 steps: "exponential growth in gradient variance as unroll length increases", "Long truncations uniformly fail to optimize"; truncation of about 10 steps helped but is biased; black-box estimators have "less pathological variance". Gradient clipping failed.

For our design

Bears on training through an engine.

How much was read

HTML (5 Dec 2026).
