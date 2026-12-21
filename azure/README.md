# Proposed Azure ML v2 workflow

These examples are design references. Substitute your own private storage name, approved environment, input version, identity and CPU cluster. The pipeline uses a Linux environment with curl and requirements-build.txt. Allow public report downloads only during controlled build or stage approved copies privately.

1. Connect storage.yml using managed identity and register input.yml for each month. Require policy-year uniqueness, source reconciliation and cutoff sign-off.
2. Run train.yml against a versioned archive. Compare a challenger on the same holdout and register only the approved bundle with model.yml.
3. Use component.yml inside score.yml. schedule.yml illustrates a monthly trigger. Replace the fixed example snapshot version each cycle. A batch endpoint definition is included for on-demand invocation. It still requires a deployment and scoring adapter before use.
4. Persist scores and join delayed labels by policy, vintage and model version. review.yml is a business control configuration. Pause optional activity on schema failure or unacceptable outcome changes. Resolve data issues before retraining.
5. Keep the prior approved registry version, replay immutable inputs and compare record counts, checksums and calls before restoring service. Prevent duplicate contact by checking the assignment ledger.

[Batch endpoint schema](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-endpoint-batch) · [Monitoring schedules](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-monitor) · [Schedule schema](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-schedule) · [Command jobs](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-command)

No cloud execution, accessibility certification, regulatory approval or validation against proprietary Canadian data is implied.
