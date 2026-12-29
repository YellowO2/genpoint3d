# ViewSuite, Planning with the Views (2605.29563)

What it does: a 7B model flies a camera to a hidden target view in at most 10 turns.

- Sees: view now with its camera numbers, the target, the first view, one from above, and all earlier turns.
- 12 fixed moves (.5 m, 30 degrees), several in one turn; the last answer is a camera in plain numbers.
- Score: untrained 2.5; play alone 3.2 (PPO), 5.2 (GRPO), since the reward almost never comes; lessons from random wandering 13.0; own play, joined into a map of which view leads to which, shortest paths taught, three times over 12.0, 27.9, 47.8.
- Snapping matters: without it 47.8 falls to 19.6.
- 8 GPUs, kind and hours not said.

Code: github.com/mll-lab-nu/viewagent (not checked).

For us: play from nothing fails; shortest ways worked out over its own play is what works.

Read: by a reading agent in full; the main scores checked by me.
