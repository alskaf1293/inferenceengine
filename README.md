# CartPole SAC and SAC+AE

Run raw and encoded control with the same interaction budget and seed:

```sh
.venv/bin/python python_rtl/main.py --steps 50000 --seed 42
.venv/bin/python python_rtl/main.py --autoencoder --steps 50000 --seed 42
```

Both start with 1,000 random transitions, then train twin critics on replay
batches of 128. The actor, entropy temperature, and target networks update
every two steps. In the encoded run, critic error and reconstruction train
the encoder. The actor reads the latent with its gradient detached.

The encoded run starts with fresh weights. Pass
`--encoder-checkpoint cartpole_autoencoder.pt` to initialize it from the
historical autoencoder. The two commands write per-episode training returns
to separate CSVs under `runs/`.
