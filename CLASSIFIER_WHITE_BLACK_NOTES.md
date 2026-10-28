# White-vs-black jersey classifier patch

This patch updates the team colour defaults to off-white (`#F5F5F5`) and near-black (`#161616`) and adds a neutral-kit classification branch that compares median torso brightness. Previously, the saturation filter rejected most white/black jersey pixels, so the classifier often returned `Unknown` or misassigned neutral kits.

## Apply
1. Back up the current repository.
2. Merge `app.py` and `src/tracking/tracker.py` from this patch into the project.
3. Keep the existing model weights.
4. Restart Streamlit and rerun the same match clip; existing output is not retroactively relabelled.
5. Verify a sample of close, distant, shadowed, and overlapping players. If the video has strong lighting variation, increase the number of `Unknown` labels rather than forcing uncertain classifications.

This remains a heuristic based on central torso brightness, not a trained jersey classifier. Dark shadows on white kits, highlights on black kits, shirts with large white/black panels, and detector boxes that include background can still cause errors. The selected colours should be adjusted if the kits are not near-white and near-black in the actual footage.
