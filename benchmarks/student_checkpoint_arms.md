# Lag-Llama and Toto 1.0 one-step arms

Both adapters score the Student-t parameters returned by the pinned checkpoint on the observed scale. Lag-Llama has a single component. Toto has 24. The log density uses the native mixture weights. Quantiles invert the mixture CDF and CRPS uses its first absolute moment. Toto's float32 head occasionally returns exactly two degrees of freedom for a positive-weight component. Such a row has infinite standard deviation and finite log density and CRPS.

The benchmark passes changes without timestamps. The explicitly named `Lag-Llama(relative-calendar)` arm anchors the first value of each retained history at 2000-01-03, advances at the corpus frequency (business day, week, month or hour), and uses the checkpoint's six calendar features. The trained lag indices stay fixed across frequencies. History before each 128-value context is masked. Calendar phase relative to the original series is unknown.

The following installs the CPU inference dependencies used for the smoke run on Linux with Python 3.12. The two upstream packages pin incompatible training stacks, so install just their inference dependencies in this environment.

```sh
python3.12 -m venv .venv-student-heads
. .venv-student-heads/bin/activate
python -m pip install 'torch==2.7.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'numpy==1.26.4' 'pandas==2.1.4' scipy 'gluonts==0.14.4' 'lightning==2.4.0' 'huggingface-hub==0.34.6' safetensors 'rotary-embedding-torch==0.8.6' 'beartype==0.18.5' jaxtyping
python -m pip install --no-deps 'lag-llama @ git+https://github.com/time-series-foundation-models/lag-llama.git@df7531a83a19b3c6a0222d703ca9bf59ef7a6ab9' 'toto-ts @ git+https://github.com/DataDog/toto.git@1d3e1c97ccf615016d38fe910602c905ae31fbb7'
PYTHONPATH=src FM_DEVICE=cpu ARM_CORPUS=m4-hourly ARM_MAX=1 ARM_H=1 \
  ARM_METHODS='Lag-Llama(relative-calendar),Toto-1.0-native' PRED_OUT=/tmp/student-checkpoints.csv \
  python benchmarks/run_arm.py
```
