# Sharp features with sine networks and waves (2410.12725)

DeepSDF's setting (one list per shape, fitted), 585K numbers against 1.84M, 12 h against 30 h for 1,000 shapes. No code found. Loss: L1 with a cut, list pull 1e-4, plus squared (slope minus true normal), weight 1; all their variants have it.

CD x1e3, mean / median:

| | 100 shapes | 1,000 shapes |
|---|---|---|
| DeepSDF | .2076 / .0432 | .1037 / .0422 |
| sine | .2056 / .0875 | .1541 / .0336 |
| waves + sine | .1284 / .0508 | .0493 / .0249 |
| waves + tanh(beta sin) | .1142 / .0474 | .0523 / .0197 |

The gain is the waves. The normals' gain is shown by pictures only. A hash grid is good on one shape and fails on the whole set.

Read: TeX tables.
