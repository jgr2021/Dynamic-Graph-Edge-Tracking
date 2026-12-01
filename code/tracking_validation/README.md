# Reproduce the convergence and noise experiments

From the repository's `code` directory, use the Python environment described in its README. Each command accepts the code directory as its final argument. The checked scripts also run in the manuscript workspace with the original benchmark output directory in place of the code directory.

1. Generate the 24 historical trajectories with the synthetic benchmark command in `code/README.md` if they are not already present. Only the convergence replay needs those archived trajectories.
2. Run `python tracking_validation/round8/experiments/convergence.py .` to check exact enumeration, the per-coordinate ELBO gain, the archived 30-sweep readouts and the 300-sweep sensitivity. The driver uses the published singleton implementation. Each extended optimization has the same incoming prior as its original 30-sweep block.
3. Run `python tracking_validation/round8/experiments/confirmation.py .` then `python tracking_validation/round8/experiments/summarize.py` for the independent cohort. The latter accepts no argument.
4. Run `python tracking_validation/round8/experiments/noise_followup.py .` then `python tracking_validation/round8/experiments/summarize_noise.py` for the disjoint variance-estimation cohort.
5. Run `python tracking_validation/round8/experiments/pilot_factors.py .` for the paired probe-count and weight-grid sensitivity on the five historical 20-node draws.

The two protocol files record the specifications used before generating the corresponding cohorts. The drivers write JSON outputs next to themselves. The reference results ZIP contains the per-trajectory and per-capped-block records and summaries. Wall times depend on the host. Delays are capped at 12 blocks, conditional on the link being estimated present before the event. Graph seeds are the independent units. Further probing cannot be interpreted as a cost-free improvement in estimation.
