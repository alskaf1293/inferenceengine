import csv
import json
import os

import numpy as np
import torch


class TrainingDiagnostics:
    def __init__(self, out_csv, latent_distributions):
        self.probe_path = out_csv + ".probes.csv"
        self.live_path = out_csv + ".live.json"
        self.latent_distributions = latent_distributions
        self.probe_states = None
        self.previous_latents = None
        self.frames = []

    def trace_updates(self, out_csv, policy_net, critic_net, device, **optimizers):
        states = torch.tensor(
            [[0, 0, angle, speed]
                for angle in (-0.08, 0.08)
                for speed in (-0.5, 0.5)],
            dtype=torch.float32,
            device=device,
        )
        path = out_csv + ".updates.csv"
        with open(path, "w", newline="") as file:
            csv.writer(file).writerow([
                "episode", "update", "probe", "angle", "angular_vel",
                "p_right_before", "p_right_after", "q_gap_before", "q_gap_after",
            ])

        @torch.no_grad()
        def read_probes():
            p_right = policy_net(states).softmax(dim=1)[:, 1].tolist()
            q = critic_net(states)
            return p_right, (q[:, 1] - q[:, 0]).tolist()

        def attach(name, optimizer):
            before = None

            def before_step(_optimizer, _args, _kwargs):
                nonlocal before
                before = read_probes()

            def after_step(_optimizer, _args, _kwargs):
                p_before, q_before = before
                p_after, q_after = read_probes()
                with open(path, "a", newline="") as file:
                    writer = csv.writer(file)
                    for i, state in enumerate(states.tolist()):
                        writer.writerow([
                            self.episode, name, i, state[2], state[3],
                            p_before[i], p_after[i], q_before[i], q_after[i],
                        ])

            optimizer.register_step_pre_hook(before_step)
            optimizer.register_step_post_hook(after_step)

        for name, optimizer in optimizers.items():
            attach(name, optimizer)

    def start_episode(self, episode):
        self.episode = episode
        self.frames = []
        return episode == 1 or episode % 50 == 0

    @torch.no_grad()
    def capture_step(self, observer, transition, critic, state, next_state,
                     probabilities, action, terminated):
        next_tensor = torch.as_tensor(next_state, device=state.device).unsqueeze(0)
        action_tensor = torch.tensor([action], device=state.device)
        posterior, prior = self.latent_distributions(
            observer, transition, state, next_tensor, action_tensor
        )
        self.frames.append({
            "state": next_state.tolist(),
            "predicted": observer.decoder(prior.mean)[0].tolist(),
            "probabilities": probabilities.tolist(),
            "scores": critic(state)[0].tolist(),
            "action": action,
            "latent_kl": torch.distributions.kl_divergence(posterior, prior).sum().item(),
            "terminated": bool(terminated),
        })

    @torch.no_grad()
    def record_probes(self, episode, states, encoder, actor, critic, device):
        if self.probe_states is None:
            self.probe_states = torch.as_tensor(
                np.asarray(states, dtype=np.float32), device=device
            )
        if episode != 1 and episode % 50 != 0:
            return

        latents = encoder(self.probe_states)
        if self.previous_latents is not None:
            drift = (latents - self.previous_latents).abs().mean().item()
            print(f"Episode {episode}, encoder drift: {drift:.6f}")
        self.previous_latents = latents

        probabilities = actor(self.probe_states).softmax(dim=1)
        scores = critic(self.probe_states)
        with open(self.probe_path, "w" if episode == 1 else "a", newline="") as file:
            writer = csv.writer(file)
            if episode == 1:
                writer.writerow([
                    "episode", "probe", "cart_pos", "cart_vel", "angle",
                    "angular_vel", "p_right", "q_left", "q_right",
                    "q_right_minus_left",
                ])
            for index, (state, p, q) in enumerate(zip(
                self.probe_states.tolist(), probabilities.tolist(), scores.tolist()
            )):
                writer.writerow([episode, index, *state, p[1], q[0], q[1], q[1] - q[0]])

    def publish_episode(self, episode):
        temp_path = self.live_path + ".tmp"
        with open(temp_path, "w") as file:
            json.dump({"episode": episode, "frames": self.frames}, file)
        os.replace(temp_path, self.live_path)

def load_autoencoder_checkpoint(path, observer, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    weights = checkpoint.get("observer", checkpoint)
    weights.setdefault("posterior_log_std", torch.zeros_like(observer.posterior_log_std))
    observer.load_state_dict(weights)
    return checkpoint


def restore_training_models(checkpoint, actor, critic, transition, target_critic):
    if "observer" in checkpoint:
        actor[1].load_state_dict(checkpoint["actor"])
        critic[1].load_state_dict(checkpoint["critic"])
        transition.load_state_dict(checkpoint["transition"])
        target_critic.load_state_dict(checkpoint["target_critic"])


def save_checkpoints(out_csv, observer, actor, critic, transition,
                     target_critic, loaded_autoencoder):
    if transition is not None:
        path = out_csv + ".models.pt"
        torch.save({
            "observer": observer.state_dict(),
            "actor": actor[1].state_dict(),
            "critic": critic[1].state_dict(),
            "transition": transition.state_dict(),
            "target_critic": target_critic.state_dict(),
        }, path + ".tmp")
        os.replace(path + ".tmp", path)

    if observer is not None:
        if loaded_autoencoder:
            torch.save(observer.state_dict(), "cartpole_autoencoder_adapted.pt")
        else:
            torch.save(observer.encoder.state_dict(), "cartpole_encoder.pt")
            torch.save(observer.state_dict(), "cartpole_autoencoder.pt")
