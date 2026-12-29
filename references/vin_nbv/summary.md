# VIN-NBV (2505.06219)

What it does: picks the next camera from 120 candidates by guessing how much better the shape would get.

- The guess is taught from the true gain, no play at all. One of 15 steps, each scaled within its own turn; saying the gain as a plain number did not carry over to new shapes.
- Input: what is built so far drawn from the candidate, with the empty pixels marked.
- Chamfer cm at 20 views: .20; taught by play for coverage (GenNBV) .33; evenly spread .41; random .48.
- About 24 hours on four A6000.

Broke: true depth given, no real pictures, fixed 20 views.

For us: with known truth, choosing the view needs no play.

Read: by a reading agent in full.
