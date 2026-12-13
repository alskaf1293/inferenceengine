# CartPole with a learned encoder

Seed 42 finished at **500 over the last 50 episodes**, after dips during
training. A fresh actor and critic read the latent directly. The encoder
learns from critic error and reconstruction. The actor loss and critic
target both include entropy.

With the dependencies in `requirements.txt` installed, run from the repo root:

```sh
python python_rtl/main.py --seed 42 --episodes 15000 \
  --encoder-checkpoint cartpole_autoencoder.pt --autoencoder \
  --out-csv runs/cartpole_entropy_actor_critic.csv
```

Keep `cartpole_autoencoder.pt` as the starting checkpoint. The run writes
`cartpole_autoencoder_adapted.pt` with the encoder and decoder only.

This is the Millidge-style CartPole runner with SAC+AE-style encoder
training. CartPole supplies the next observation. The learned transition
model and Millidge's transition KL are still missing.