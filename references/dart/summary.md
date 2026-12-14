# DART: Noise Injection for Robust Imitation Learning (1703.09327)

Read method, algorithm, MuJoCo experiments (Section results). No code.

Off-policy method: inject noise into the supervisor's (here: the true) actions while collecting demonstrations, so the visited states look like the learner's own error states. Noise covariance is fitted to the learner's measured error: Sigma_hat = mean of (learner action - supervisor action) outer products on the supervisor's trajectories, then rescaled so total deviation matches alpha, a guess of the final learner error (shrinkage; Sigma = alpha / (T tr Sigma_hat) * Sigma_hat). Algorithm 1: collect N noisy demos, train, re-estimate noise, collect N more, aggregate data, repeat K iterations (K=2 in the human study).
Numbers (Fig mujoco): DART matches DAgger on Walker, Hopper, Half-Cheetah, Humanoid; on Humanoid 3x less compute than DAgger and only 5% reward drop during collection vs over 80% for DAgger. Isotropic Gaussian noise with untuned level "does not perform well". Human study: DART alpha=3 79% success.
Quote: "the noise should approximate the error of the trained robot's policy".

For us: cheap alternative to rollouts, noise on the previous pose with covariance equal to our measured one-step pose error (rotation and translation separately), refit occasionally. We already add noise; the new part is matching its scale and direction to the learner's own error. Caveat: it matches one-step error, not the correlated error that builds up over a clip.
