# Attention compression and quantization

Explore how numerical precision and compressed attention affect model outputs under feedback. The research code includes numerical checks and examples.

Use a separate Python environment and install dependencies with `python -m pip install -r requirements.txt`.

This source selection excludes the original data, credentials and model weights. Some experiments require additional local inputs.

## Feedback experiment

Run `python run_demo.py` and `python -m pytest -q` after installing pytest. Two initially identical keys are quantized independently. Earlier outputs guide the final query. At dimension 4096 the resulting absolute error is 0.08309. A bound derived for a fixed query gives 0.02472. The independent audit gives an upper bound of 0.09329 for this example.

The construction illustrates why the choice of query matters. It uses two keys on a CPU. The byte counts omit model values, buffers and fallback storage. They cannot establish an end-to-end memory saving for a deployed model.
