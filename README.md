# Attention compression and quantization

I started with two identical keys and rounded each one separately. I then used earlier outputs to choose the next query. The error grew larger than the estimate I would have used if I’d chosen the query in advance.

Use a separate Python environment and install dependencies with `python -m pip install -r requirements.txt`.

The [demo](run_demo.py) creates both keys from scratch and runs on a CPU. It needs no training data or model download.

## Feedback experiment

Run `python run_demo.py` and `python -m pytest -q` after installing pytest. Two initially identical keys are quantized independently. Earlier outputs guide the final query. At dimension 4096 the resulting absolute error is 0.08309. A bound derived for a fixed query gives 0.02472. The independent audit gives an upper bound of 0.09329 for this example.

The construction illustrates why the choice of query matters. It uses two keys on a CPU. The byte counts omit model values, buffers and fallback storage. They cannot establish an end-to-end memory saving for a deployed model.
