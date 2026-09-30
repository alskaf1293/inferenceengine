# Proofs and Equivalence Boundaries

This document states the mathematical link from an entropy-regularized RL
learner to an RL-equivalent active-inference learner and then to a neuron-local
online inference engine. It separates proved transformations from empirical
claims about the present Walker2d implementation.

## 1. RL and Active-Inference Objective Equivalence

Consider a discounted maximum-entropy RL problem with reward `r(s,a)`,
discount `0 < gamma < 1`, and temperature `alpha > 0`. Its soft action value
satisfies

\[
Q^*(s,a)
=r(s,a)+\gamma\mathbb E_{s'\sim T(\cdot\mid s,a)}V^*(s'),
\]

where

\[
V^*(s)=\alpha\log\int_{\mathcal A}
\exp\!\left(Q^*(s,a)/\alpha\right)da.
\]

Encode reward as an active-inference preference

\[
P(o)\propto\exp(r(o)/\alpha),
\]

and define expected free energy by

\[
G(s,a)=-Q(s,a)/\alpha.
\]

When epistemic terms are absent, negligible, or represented as the same
intrinsic reward in both formulations, the active-inference action posterior is

\[
Q_{\mathrm{AIF}}(a\mid s)
\propto\exp[-G(s,a)]
=\exp[Q_{\mathrm{RL}}(s,a)/\alpha].
\]

After normalization, this is exactly the maximum-entropy RL policy.

### Theorem 1: optimal-policy equivalence

Assume identical dynamics, reward-derived preferences, discount, temperature,
function capacity, and correctly solved fixed-point equations. Under the
mapping \(G=-Q/\alpha\), the RL and active-inference formulations induce the
same action distribution at every state.

**Proof.** Substituting \(G=-Q/\alpha\) into the active-inference action
posterior gives the unnormalized maximum-entropy RL policy. Both normalize by
the same partition function over actions, so their normalized policies are
identical. Their Bellman/EFE fixed points correspond under the same affine
mapping. Therefore their optimal action distributions are identical.
\(\square\)

### Corollary 1: gait representability

Any Walker2d or HalfCheetah gait represented by the matched entropy-regularized
RL policy class has a corresponding active-inference solution under
\(G=-Q/\alpha\). Thus the AIF formulation is not intrinsically unable to
represent an RL gait.

This is a solution-class result. It does not guarantee convergence from every
initialization or under an arbitrary optimizer.

## 2. Replay and Distributed Neural Reactivation

Let

\[
x=(s,a,r,s',d)
\]

contain all information consumed by one reference RL-equivalent AIF update,
including any discount or terminal indicator. Let \(\mu\) be the reference
replay-sampling distribution, and let

\[
u_\theta(x)\in\mathbb R^p
\]

be the complete reference parameter increment before multiplication by the
learning rate. It may include encoder, decoder, transition, policy,
\(G=-Q/\alpha\), target-state, and declared optimizer-state updates.

Let \(E(x)=z\) be a distributed neural activity code. Let the recurrent neural
dynamics have stationary activity distribution \(\nu\), and let
\(\widetilde u_\theta(z)\) be the update produced by local predictive-coding
and synaptic dynamics during neural reactivation.

### Theorem 2: exact expected-update equivalence

Assume:

1. **Update sufficiency:**
   \(u_\theta(x)=\widetilde u_\theta(E(x))\) for \(\mu\)-almost every \(x\).
2. **Distribution equivalence:** \(\nu=E_\#\mu\), the pushforward of the
   replay distribution through the neural encoder.
3. **Local transport equivalence:** predictive-coding settling, quantization,
   and synaptic arithmetic introduce zero declared update error.

Then

\[
\mathbb E_{z\sim\nu}[\widetilde u_\theta(z)]
=
\mathbb E_{x\sim\mu}[u_\theta(x)].
\]

**Proof.** Distribution equivalence and the definition of a pushforward
measure give

\[
\int\widetilde u_\theta(z)d\nu(z)
=
\int\widetilde u_\theta(E(x))d\mu(x).
\]

Update sufficiency replaces the right-hand integrand with \(u_\theta(x)\).
Local transport equivalence identifies the physical synaptic update with that
mathematical update. The expected increments are therefore equal.
\(\square\)

This theorem shows that a centralized, addressable replay buffer is not
mathematically essential. Its essential contribution is an update-sufficient
information representation and a sampling distribution. Distributed neural
reactivation can replace replay when it preserves both.

### Proposition 1: necessary information condition

If \(E(x_1)=E(x_2)\) but \(u_\theta(x_1)\ne u_\theta(x_2)\), no deterministic
code-local rule can reproduce both reference updates exactly.

**Proof.** A deterministic function has one output for one input. The shared
code would require that output to equal two different update vectors, which is
a contradiction. \(\square\)

This explains the failed coarse Walker assembly experiment: distinct gait,
fall, and recovery states collided in one neural code despite requiring
different policy and (G) updates.

### Proposition 1a: exact finite-code capacity lower bound

Let a finite replay support contain \(N\) transitions whose required updates
\(u_\theta(x_i)\) are pairwise distinct. If a deterministic recurrent code has
only \(M\) distinguishable activity states and must reproduce every update
state-for-state, then \(M\ge N\).

**Proof.** If \(M<N\), the pigeonhole principle gives two transitions
\(x_i\ne x_j\) with the same code. Their updates are distinct by assumption,
contradicting Proposition 1. \(\square\)

Consequently, exact state-for-state replay equivalence and useful compression
cannot both be guaranteed for an arbitrary experience support. Compression is
possible only when the update map has redundancy: several transitions must
share the same update-sufficient code, or a learned generator must reproduce
their distinct codes and sampling probabilities without loss. The finite
Hadamard construction satisfies exactness by using at least one independent
code state per support element; it does not prove compressed recurrence.

For continuous-valued transitions the same boundary is an information-rate
condition. A fixed-width recurrent state can reproduce an unbounded stream
exactly only when the stream lies in a finitely representable deterministic
dynamical family. Unpredictable transition residuals require additional state
or an approximation tolerance.

### Theorem 3: approximate update bound

Suppose code-local update error is at most \(\epsilon_{\mathrm{code}}\), local
predictive-coding/fixed-point error is at most
\(\epsilon_{\mathrm{local}}\), and the code-local update is
\(L_z\)-Lipschitz. Then

\[
\left\|
\mathbb E_\mu[u_\theta]
-\mathbb E_\nu[\widetilde u_\theta]
\right\|
\le
\epsilon_{\mathrm{code}}
+L_zW_1(E_\#\mu,\nu)
+\epsilon_{\mathrm{local}}.
\]

**Proof.** Add and subtract the expected local update under \(E_\#\mu\).
Apply the triangle inequality to separate code, distribution, and local
transport error. Apply the Kantorovich-Rubinstein inequality to the
distribution term. \(\square\)

If the update norm is bounded by \(B\), the distribution term can instead be
bounded by

\[
2B\,\mathrm{TV}(E_\#\mu,\nu).
\]

### Corollary 2: finite-training parameter divergence

If the parameter-update map is \(L_\theta\)-Lipschitz and the per-update
reactivation mismatch is bounded by \(\epsilon\), then after \(K\) updates of
size \(\eta\),

\[
\|\theta_K^{\mathrm{react}}-\theta_K^{\mathrm{replay}}\|
\le
\eta\epsilon\sum_{j=0}^{K-1}(1+\eta L_\theta)^j.
\]

**Proof.** One update satisfies

\[
e_{k+1}\le(1+\eta L_\theta)e_k+\eta\epsilon.
\]

Expanding this recurrence from \(e_0=0\) gives the stated geometric sum.
\(\square\)

### Proposition 2: exact geometric averaging of historical updates

Let the instantaneous local update at physical step \(t\) be \(u_t\), and let
each synapse maintain

\[
e_t=(1-\beta)u_t+\beta e_{t-1},\qquad 0\le\beta<1,
\]

with \(e_{-1}=0\). Then

\[
e_t=(1-\beta)\sum_{k=0}^{t}\beta^k u_{t-k}.
\]

Thus \(e_t\) is exactly the geometrically weighted mean of the update vectors
that were computed when those activities were originally experienced, with
the missing pre-history mass equal to \(\beta^{t+1}\).

**Proof.** Repeatedly substitute the recurrence:

\[
e_t=(1-\beta)u_t+\beta(1-\beta)u_{t-1}+\cdots
+\beta^t(1-\beta)u_0.
\]

This is the stated geometrically weighted expectation. \(\square\)

This construction requires one decaying state per synapse and no transition
store. It is **not generally equivalent to standard replay**. Replay preserves
old update-sufficient neural data and recomputes
\(u_{\theta_t}(x_{t-k})\) using the current parameters, whereas this trace
retains stale \(u_{\theta_{t-k}}(x_{t-k})\). The two coincide only when the
update is independent of parameter drift or when an explicit error bound makes
the stale-update difference negligible. Therefore eligibility/EMA state alone
does not satisfy Theorem 2 for nonlinear Walker learning; distributed activity
must preserve enough information to recompute updates under current weights.

## 3. End-to-End Transformation

Combining Theorems 1 and 2 gives the intended construction:

```text
entropy-regularized RL learner
-> substitute G = -Q / alpha
-> RL-equivalent five-role AIF learner
-> encode every update-sufficient variable in distributed neural activity
-> match the replay update distribution through autonomous reactivation
-> replace gradient transport with equivalent local predictive coding
-> neuron-local online inference engine
```

### Theorem 4: conditional learning-process equivalence

Suppose the RL/AIF mapping in Theorem 1 holds and the local engine satisfies
Theorem 2 at every parameter state encountered during learning. Then the local
engine has the same expected parameter-update field as the RL-equivalent AIF
learner. Consequently, they share stationary points of that update field.

If, more strongly, neural reactivation is coupled sample-for-sample to the
reference update sequence and local transport is exact, both systems produce
the same parameter trajectory from the same initialization.

**Proof.** Theorem 1 identifies the RL and AIF policy/value objectives.
Theorem 2 equates the expected parameter increment at each common parameter
state. Zeros of the same expected-update field are shared stationary points.
Under samplewise coupling, induction applies: equal initial parameters and
equal updates imply equal parameters after every step. \(\square\)

### Corollary 3: conditional gait-learning equivalence

Under Theorem 4's conditions, any gait learned by the matched RL-equivalent AIF
process is learnable by the transformed local engine. Under samplewise exact
equivalence, it learns the same gait along the same parameter trajectory.

This is the precise meaning of the claim that the online inference engine can
learn RL gaits. It is conditional on update sufficiency, reactivation-
distribution equivalence, local update equivalence, adequate capacity, and the
same exploration/data support. It is not a universal convergence theorem for
all environments or initializations.

## 4. Bounded Online Adaptation

These guarantees use costs, so smaller values are preferred. Let

\[
M=(\mathcal S,\mathcal A,T,c,\gamma),\qquad 0<\gamma<1,
\]

with soft value and dynamics-conditioned Bellman/EFE operator

\[
V_G(s)=-\alpha\log\int_{\mathcal A}\exp[-G(s,a)/\alpha]da,
\]

\[
(\mathcal B_TG)(s,a)=c(s,a)+\gamma
\mathbb E_{s'\sim T(\cdot\mid s,a)}V_G(s').
\]

For finite actions, replace the integral by a sum.

### Theorem 5: updated-dynamics G convergence

Soft value is non-expansive in the supremum norm, therefore

\[
\|\mathcal B_TG_1-\mathcal B_TG_2\|_\infty
\le\gamma\|G_1-G_2\|_\infty.
\]

Banach's fixed-point theorem gives a unique `G` fixed point for fixed `T` and
geometric convergence under exact repeated updates. If each local/hardware
iteration has operator error at most \(\epsilon_{op}\), then

\[
\|G_k-G_T^*\|_\infty\le
\gamma^k\|G_0-G_T^*\|_\infty+
\frac{1-\gamma^k}{1-\gamma}\epsilon_{op}.
\]

One backup does not generally produce the updated fixed point; the required
settling ticks and measured operator error are part of the hardware contract.

### Theorem 6: transition error bounds G error

If learned dynamics \(\widehat T\) have uniform candidate-wide total-variation
error at most \(\epsilon_T\), immediate-cost error is at most
\(\epsilon_c\), and soft values are bounded by \(V_{max}\), then

\[
\|G_T^*-G_{\widehat T}^*\|_\infty\le
\frac{\epsilon_c+2\gamma V_{max}\epsilon_T}{1-\gamma}.
\]

This follows by adding and subtracting
\(\mathcal B_TG_{\widehat T}^*\), applying contraction, and rearranging. The
required model error is over candidate actions, not merely executed actions.

### Lemma 1: Bellman residual certificate

If \(\|G-\mathcal B_TG\|_\infty\le\epsilon_B\), contraction gives

\[
\|G-G_T^*\|_\infty\le\frac{\epsilon_B}{1-\gamma}.
\]

Weight movement or declining executed-action prediction loss alone is not an
accuracy certificate.

### Theorem 7: action-regret bound

If \(\|G-G_T^*\|_\infty\le\epsilon_G\) and selected action \(\hat a\)
satisfies

\[
G(s,\hat a)\le\min_aG(s,a)+\epsilon_A,
\]

then its one-step score regret under \(G_T^*\) is at most
\(2\epsilon_G+\epsilon_A\). Repeating the bound over visited states gives
discounted score regret at most

\[
\frac{2\epsilon_G+\epsilon_A}{1-\gamma}.
\]

An environment-return statement additionally requires that the declared `G`
fixed point equals the task's regularized cost-to-go.

### Proposition 3: recoverability envelope

Let \(\mathcal S_{safe}\) be invariant under the exact updated-dynamics
controller, with exact successors at least margin \(m\) from its boundary. If

\[
\epsilon_x+L_a\epsilon_a<m,
\]

where \(\epsilon_x\) bounds successor prediction error and \(L_a\epsilon_a\)
bounds action-induced successor error, the approximate engine remains inside
\(\mathcal S_{safe}\) by induction. Adaptation must also converge before the
recoverability window closes.

No universal guarantee exists for unobservable or uncontrollable shifts. If
two terrains have identical observation histories but disjoint safe-action
sets, a controller using only that history must emit the same action
distribution and cannot be safe on both.

Together these results define the bounded Moravec claim: over a declared,
observable, controllable, representable, and recoverable perturbation set,
measure \(\epsilon_T\), \(\epsilon_B\), \(\epsilon_{op}\),
\(\epsilon_A\), and the safety margin. Hardware parallelism can reduce time
to the required residual tolerance; it does not remove any error term.

## 5. Current Evidence Boundary

### Established

- The RL/AIF objective, target, gradient, and parameter-update mapping passes
  the executable equivalence audit.
- The controlled distributed-reactivation audit achieves zero expected-update
  error when Theorem 2's premises hold.
- A replay-based RL-equivalent AIF learner acquired a Walker2d gait.
- The acquired five-role state transfers to the local inference engine; five
  1,000-step evaluations produced mean return `5372.45`.
- The mixed-fixed online engine continuously calibrated and recovered from a
  bounded perturbation: failure at step `2576`, stable recovery at step `2693`,
  with no deployment replay, reset, autograd, RL controller, or action remap.
- Audited predictive-coding/fixed-point software and RTL primitives match their
  declared reference updates within the recorded tolerances.
- A capacity-32 real-Walker distributed circuit reconstructs update-sufficient
  activity and current-weight transition/twin-G/policy updates to numerical
  precision, and its integrated local engine recovers all six withheld poses.

### Not Yet Established

- The capacity-32 Walker circuit has not yet been scaled to match the complete
  acquisition replay support and minibatch/update schedule of the 500k-step
  reference learner.
- Replay-free Walker gait acquisition from neutral initialization has not yet
  been demonstrated in the complete local engine.
- The present online engine has not demonstrated robust superiority to a
  matched clean-successful frozen engine across the held-out rough-terrain
  envelope.
- Therefore the current evidence proves the finite-support transformation and
  local deployment/recovery path, not replay-equivalent Walker acquisition
  from neutral parameters at full reference scale.

### Constructive Walker reactivation audit

For a finite replay support of size \(N\), choose orthonormal distributed
neural phases \(z_1,\ldots,z_N\). Let update-sufficient activity be \(x_i\).
The synaptic decoder

\[
D=\sum_i x_i z_i^T
\]

is written by local post-times-pre products and satisfies \(Dz_i=x_i\). The
fixed recurrent oscillator

\[
R=\sum_i z_{i+1}z_i^T
\]

satisfies \(Rz_i=z_{i+1}\), autonomously traversing the replay support with a
uniform stationary distribution. Feeding \(Dz_i\) through the current
networks computes \(u_{\theta_t}(x_i)\), exactly matching current-weight replay.

The real-Walker capacity-32 audit instantiates this construction with maximum
activity error `5.68e-14`, maximum current-weight sample-update error
`2.25e-12`, and expected transition/twin-G/policy update error `1.14e-13`.
The construction scales mathematically with \(N\); its neural/synaptic cost
also scales with the declared replay support and must be included in hardware
costing.

## 6. Required Completion Test

The end-to-end Walker claim is accepted only when one fixed implementation
passes all of the following:

1. Its neural code predicts every five-role reference update within a declared
   tolerance.
2. Its autonomous recurrent activity matches the reference update distribution
   within a declared statistical distance.
3. Its local predictive-coding updates satisfy the resulting parameter-error
   bound throughout acquisition.
4. It learns a Walker gait from the same initialization and data support as the
   reference learner without an addressable replay store or sampler.
5. The learned gait passes fixed-seed behavioral thresholds.
6. The deployed engine retains the gait and adapts online under a predeclared
   bounded OOD perturbation.

Passing these gates would experimentally instantiate the transformation proved
conditionally above.
