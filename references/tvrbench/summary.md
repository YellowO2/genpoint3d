# TVRBench, Where to Look (2606.01247)

What it does: walks a camera around a room until its view is the same as a given photo, and says stop. Qwen3.5-9B.

- Sees: the view now and the target. One of 9 fixed moves each turn (.25 m, turn 45, tilt 30, stop), 30 or 40 turns at most.
- Memory, untrained 27B, exact / within 1 m: view now only 7.2 / 35.0; last 5 moves 7.8 / 41.0; last 3 views and moves 6.6 / 49.8; everything 3.2 / 35.4.
- Memory, taught 9B, exact: moves only 46.8 after showing, 64.8 after play; last 3 views 53.0, then 77.0. People 93.0.
- Stop is one of the moves. Untrained models stop wrongly over 75% of the time in 11 of 15 settings; after being shown shortest paths 0 to 2%.
- Teaching: 1,600 shortest paths (20,735 turns, 3 passes), then play (GRPO), 25 rounds x 32 places x 8 tries = 6,400 plays. Reward 1 only for stopping in exactly the right place.
- Rewarding single turns on the recorded paths, without real play, made it worse: 44.2 to 26.2.

Broke: 76 of the 115 left-over failures run out of turns over 1 m away. Machine and hours not said.

Code: github.com/aim-uofa/TVRBench (not checked).

For us: the same as our snapping and nudging, and the cleanest numbers on memory, stopping, and showing before play.

Read: by a reading agent in full; the scores checked by me.
