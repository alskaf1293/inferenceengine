# Millidge CartPole

[Julia reference](DeepActiveInference/active_inference.jl) · [Python runner](python_rtl/run_cartpole_millidge_bp.py)

Install the dependencies in a Python environment:

```sh
python -m pip install -r requirements.txt
```

## 1. Raw-observation baseline

```sh
python python_rtl/run_cartpole_millidge_bp.py --seed 42
```

The policy reads the four CartPole observations directly. The value network
learns from a replay minibatch of up to 200 transitions once per episode.
The policy updates from episode histories every five episodes, and the
target value network copies the value weights every 50 episodes.

The historical task ladder (`f3c30f6:TASK_LADDER.md`) reported a mean
training return of 500 over the final 50 of 15,000 episodes.

## 2. Encoder/decoder

```sh
python python_rtl/run_cartpole_millidge_bp.py --seed 42 --autoencoder \
  --out-csv runs/cartpole_observer.csv
```

The optional autoencoder reconstructs the current and next observations in the
same replay minibatch. It has its own optimizer and logs reconstruction loss
to the CSV. The policy and value networks still use raw observations. The
next experiment is to train the controller on the encoder output.

## 3. AVG stabilizers

Add and test these after the encoded controller learns from scratch.
