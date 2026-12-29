# AlphaStar Unplugged (2308.03526)

What it does: StarCraft II from recorded games only.

- One action said in 7 parts, one after another: which move, when to act next, queued, repeat, which units (pointed at, up to 64), target unit, place on the map.
- Memory: none 84% against the built-in bot, LSTM 70, Transformer 85 (89 with twice the data). Feeding the place of its last action caused overfitting.
- Copying 88%, then fine-tuned 95, then with a value guess 98. A value taught on the recorded games stayed steady; one taught on its own changing play blew up.
- 2.8 million games.

Code: github.com/deepmind/alphastar.

For us: move, then which, then where, one after another with pointing, is the standard.

Read: action heads, value part and main results, by a reading agent.
