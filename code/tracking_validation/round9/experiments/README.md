# Noise correlation and edge tracking

From the repository's code directory run the following commands using the numerical environment in code/README.md. The two cohorts are distinct and their results are summarized separately. Dependencies include the round8 confirmation driver and round6 matched methods in code/tracking_validation.
    
    python tracking_validation/round9/experiments/noise_stress.py .
    python tracking_validation/round9/experiments/summarize_stress.py
    python tracking_validation/round9/experiments/contrast_trial.py .
    python tracking_validation/round9/experiments/summarize_contrast.py

The two dated protocol files accompany the experiment drivers. reference_results.zip contains per-trajectory outcomes and aggregate results for both cohorts. Delay is capped at 12 blocks, including missed events. Error labelled post or post_rmse is the mean of per-trajectory edge RMSE after the switch. Eight graph seeds, not the 16 stable/outage conditions, are the independent units in each cohort. All observations are synthetic.
