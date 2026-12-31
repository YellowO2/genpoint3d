# Shape from front and back

Question: on pictures and things never seen, does marking a thing's shape apart from its place, and marking which way its surface faces, give better whole shapes than marking each point's depth?

- rebuild.py: no training. Are true normals of the front and back enough to rebuild a shape, or is thickness needed? Pictures: local/show/front_back/
- truth.py, notes.py: 2,000 taught and 200 unseen pictures of scanned things with their true front and back, and frozen Pi4 notes
- train.py: Pi4's own point head, taught four ways with everything else equal: usual, usual + normals, apart, apart + normals. The back counts half

Pass mark, written before the run (1 Jan 2027): the overlap of the whole shape on unseen things beats usual, picture by picture, by over twice the spread, in both seeds; place not worse; floor not more bent than usual. Any of the three that passes is kept.

The front and back depth of each pixel is how this test says a shape. It is not a decision on what the final model outputs.

## Results

778 unseen things in 200 unseen pictures. Overlap is of the whole shape, after its place is put right.

| Marking | Overlap, seed 0 / 1 | Floor bend, seed 0 / 1 |
|---|---|---|
| usual | .345 / .338 | .039 / .039 |
| usual + normals | .447 / .450 | .036 / .036 |
| apart | .394 / .405 | .030 / .029 |
| apart + normals | .468 / .471 | .029 / .029 |

- apart + normals passes. Place against usual +.005 (.003) and +.002 (.003): not better, no clear harm
- doubt (sureness of front, back and place), 1,200 steps, one seed: overlap +.011 (.003). Doubt was first read in the wrong unit (of size) and then in the loss's own (log distance), where the least sure fifth of backs is 2.6 times as wrong as the surest. Inside one thing it hardly knows where it is wrong (.06)
- doubt, 4,000 steps: overlap .485, place .141 to .119, inside one thing .12 for the back
- rebuild.py: true normals alone 35 to 96% overlap, with thickness 97 to 100%
- left: spikes at outlines, where a thing's edge is pulled to what is behind it; blurred pictures; pixels of each thing are given when scoring
