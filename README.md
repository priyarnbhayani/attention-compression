# Attention compression and quantization

I wanted to know whether a rounding error in attention could affect later queries. I started with two identical keys, rounded each independently and used the model’s earlier outputs to choose the final query.

Use a separate Python environment and install dependencies with `python -m pip install -r requirements.txt`.

The [demo](run_demo.py) creates both keys from scratch and runs on a CPU. It needs no training data or model download.

## Feedback experiment

Run `python run_demo.py` to reproduce the experiment. With pytest installed, run `python -m pytest -q` for the tests.

At dimension 4096, the absolute error was 0.08309. The bound for a query fixed in advance was 0.02472. That bound assumes the query is independent of the rounding errors. Here the query depends on earlier outputs, so the assumption no longer holds. The independent audit gave an upper bound of 0.09329.

The memory figures leave out values, buffers and fallback storage, so they don’t tell us how much memory a full model would save.
