# A Recipe for Training Neural Networks (Karpathy, 2019)

Source: karpathy.github.io/2019/04/25/recipe/ (blog post, read whole, text in source/page.txt)

What it does

A process for training a new net: become one with the data, build the train and eval skeleton with dumb baselines, overfit, regularize, tune, then squeeze out the last gains. Build from simple to complex, with one checked hypothesis per step, because "Neural net training fails silently" (section 2 of the intro).

Rules, by stage

Design-stage runs (skeleton and overfit, sections 2 and 3):
- Fix the random seed.
- Turn off data augmentation: "just another opportunity to introduce some dumb bug" (section 2).
- Check the loss at init against its known value, e.g. -log(1/n_classes) for a softmax.
- Init the last layer well: set the bias to the target mean or the class prior, to avoid "hockey stick" loss curves.
- Run an input-independent baseline (inputs set to zero). It must do worse.
- Overfit one batch of a few examples down to the lowest loss, and plot label and prediction together until they line up. "If they do not, there is a bug somewhere".
- Visualize exactly what goes into the net, right before y_hat = model(x).
- Visualize the predictions on one fixed batch over training. Jitter shows a learning rate that is too high.
- Use the gradient to check dependencies: a loss on example i should give gradient only on input i, and at time t only from times before t.
- "Don't be a hero": copy the simplest architecture of the most related paper first.
- Adam at 3e-4 is safe early on.
- Complexify only one thing at a time, and check that each one helps.
- Learning-rate decay: "I always disable learning rate decays entirely (I use a constant LR) and tune this all the way at the very end" (section 3). Decay defaults copied from another domain can quietly drive the LR to zero.

Regularize stage, after the overfit (section 4): more data, augmentation, simulated data, pretraining, smaller inputs, smaller model, dropout, weight decay, early stopping on val, and a larger model stopped early.

Final run (sections 5 and 6):
- Random search over hyperparameters rather than a grid.
- Ensembles.
- Train long: "networks keep training for unintuitively long time".
- LR decay is tuned at this stage.

What it means for us
- It backs our constant LR during design-stage runs. Decay belongs to the final run.
- At the one-clip overfit stage it asks for:
  - a fixed batch with no augmentation;
  - weight decay off, since regularizing comes after the overfit;
  - a check of the loss at init;
  - a picture of prediction against label (our show.py).
- It asks for one added part at a time.
