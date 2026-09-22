# Moravec Hardware Mode

This is an explicitly augmented hardware mode. It does not weaken or replace
the canonical Millidge Algorithm 1 contract in `ARCHITECTURE_GUARDRAILS.md`.
Results from this mode must be labeled `moravec_hardware_augmented`, never
`strict_algorithm1`.

## Required Mechanism

```text
current online belief state
-> fixed-width parallel local action candidates
-> online G scores each candidate
-> fixed comparator tree selects the lowest-energy candidate
-> selected action is emitted
-> realized transition and environment reward update the five roles online
-> finite local G eligibility assigns recent temporal credit
-> Q/policy amortizes successful inferred actions online
-> error-driven precision broadens or narrows candidate inference
-> continuously decaying success state modulates plasticity
-> repeat with the same mechanism every timestep
```

The finite eligibility and success state are part of the proposed neuron-local
state. The accepted deployment/adaptation mode does not retain an addressable
set of past transitions and does not sample replay minibatches. Temporal credit
must remain in recurrent neural activity, synaptic eligibility, slow synaptic
state, or other explicitly declared neuron/synapse-local variables.

## Permitted Augmentations

```text
parallel G candidate lanes and a fixed compare/select tree
finite causal eligibility traces
Algorithm 1 one-step bootstrapped G as a controlled replacement for eligibility
continuously error-driven candidate precision
continuously decaying local success metaplasticity
online policy amortization of the emitted inferred action
transferred complete five-role synaptic state for a labeled transfer experiment
```

The preference signal may be the environment reward or an explicitly recorded
reward-derived task preference. A run using the bootstrapped G replacement must
record `algorithm1_bootstrapped_g`; it remains augmented rather than canonical
Algorithm 1 because candidate selection and policy amortization are retained.

## Forbidden Mechanisms

```text
conventional RL deployed controller
pretrained or reloaded policy for the primary acquisition claim
centralized or distributed replay buffer / minibatch sampling during deployment
target network that is not represented as declared local slow synaptic state
automatic differentiation or external optimizer during deployment
offline teacher or optimizer
future-trajectory rollout planner / MPC
online action remapping or actuator compensation wrapper
random warmup followed by a different control mode
time-decayed exploration schedule
limb-specific reward shaping
episode-triggered consolidation, rollback, or policy locking
stitched recovery trajectories
```

## Evidence Boundary

A result in this mode supports an augmented local-hardware embodied-learning
claim. It does not establish canonical Algorithm 1 behavior. Software evidence
must record the candidate count, eligibility horizon, precision mechanism,
metaplastic state, acquisition method, transfer boundary, absence of replay and
autograd after transfer, absence of forbidden mechanisms, and behavioral
acceptance metrics. Hardware claims require corresponding RTL and physical
measurements for the added candidate lanes, reduction tree, and neuron/synapse-
local state.

## Guarantees-First Analysis

This section defines the conditional guarantees required before claiming that
online model learning expands embodied competence. It uses costs, so smaller
values are preferred. Let

\[
M=(\mathcal S,\mathcal A,T,c,\gamma),\qquad 0<\gamma<1,
\]

and define the soft value induced by expected free energy \(G\) as

\[
V_G(s)=-\alpha\log\int_{\mathcal A}\exp[-G(s,a)/\alpha],da.
\]

For finite actions, replace the integral by a sum. Define the dynamics-
conditioned Bellman/EFE operator

\[
(\mathcal B_TG)(s,a)
=c(s,a)+\gamma\mathbb E_{s'\sim T(\cdot\mid s,a)}V_G(s').
\]

The proofs concern this operator. A neural or predictive-coding engine inherits
them only when its measured updates approximate this operator within the stated
errors.

### Lemma 1: Soft Value Is Non-Expansive

For bounded \(G_1,G_2\),

\[
\|V_{G_1}-V_{G_2}\|_\infty
\le \|G_1-G_2\|_\infty.
\]

**Proof.** Let \(d=\|G_1-G_2\|_\infty\). Then
\(G_2-d\le G_1\le G_2+d\). Exponentiation, integration, logarithms, and
multiplication by \(-\alpha\) give
\(V_{G_2}-d\le V_{G_1}\le V_{G_2}+d\). Taking the supremum proves the claim.
\(\square\)

### Theorem 1: Updated-Dynamics G Has a Unique Fixed Point

For fixed \(T\),

\[
\|\mathcal B_TG_1-\mathcal B_TG_2\|_\infty
\le\gamma\|G_1-G_2\|_\infty.
\]

Consequently, \(\mathcal B_T\) has a unique fixed point \(G_T^*\), and exact
settling satisfies

\[
\|G_k-G_T^*\|_\infty
\le\gamma^k\|G_0-G_T^*\|_\infty.
\]

**Proof.** The immediate cost cancels. Apply Lemma 1 inside the transition
expectation and use that an expectation cannot exceed the supremum norm. The
Banach fixed-point theorem gives uniqueness and geometric convergence.
\(\square\)

Thus repeated correct G updates propagate a new world model through the entire
discounted future. One backup does not generally produce \(G_T^*\).

### Corollary 1: Approximate Local Settling

Suppose one hardware/local iteration obeys

\[
\|\widetilde{\mathcal B}_TG-\mathcal B_TG\|_\infty\le\epsilon_{op}.
\]

Then after \(k\) iterations,

\[
\|G_k-G_T^*\|_\infty
\le
\gamma^k\|G_0-G_T^*\|_\infty
+\frac{1-\gamma^k}{1-\gamma}\epsilon_{op}.
\]

**Proof.** With \(e_k=\|G_k-G_T^*\|_\infty\), triangle inequality and Theorem 1
give \(e_{k+1}\le\gamma e_k+\epsilon_{op}\). Expanding the recurrence proves
the result. \(\square\)

This is a hardware contract: settling cycles and measured operator error must
make the bound smaller than the allowed control error before action emission.

### Theorem 2: Model Error Produces Bounded G Error

Let \(T\) be real dynamics and \(\widehat T\) learned dynamics. Assume

\[
\sup_{s,a}\operatorname{TV}
\left(T(\cdot\mid s,a),\widehat T(\cdot\mid s,a)\right)
\le\epsilon_T,
\]

immediate-cost error is at most \(\epsilon_c\), and the soft values induced by
both fixed points are bounded by \(V_{max}\). Then

\[
\|G_T^*-G_{\widehat T}^*\|_\infty
\le
\frac{\epsilon_c+2\gamma V_{max}\epsilon_T}{1-\gamma}.
\]

**Proof.** Add and subtract \(\mathcal B_TG_{\widehat T}^*\). The fixed-point
identities, Theorem 1, and the total-variation expectation inequality give

\[
\|G_T^*-G_{\widehat T}^*\|_\infty
\le\gamma\|G_T^*-G_{\widehat T}^*\|_\infty
+\epsilon_c+2\gamma V_{max}\epsilon_T.
\]

Rearrange. \(\square\)

The required \(\epsilon_T\) is uniform over candidate actions, not mean error
on actions that happened to be executed.

### Lemma 2: Bellman Residual Certifies G Accuracy

If

\[
\|G-\mathcal B_TG\|_\infty\le\epsilon_B,
\]

then

\[
\|G-G_T^*\|_\infty\le\frac{\epsilon_B}{1-\gamma}.
\]

**Proof.** Insert the fixed point and apply Theorem 1:

\[
\|G-G_T^*\|_\infty
\le\epsilon_B+\gamma\|G-G_T^*\|_\infty.
\]

Rearrange. \(\square\)

The online Bellman/EFE residual is therefore mandatory evidence. Weight
movement or declining executed-action transition MSE is not sufficient.

### Theorem 3: G and Action Errors Bound Decision Regret

For deterministic cost-minimizing selection, suppose
\(\|G-G_T^*\|_\infty\le\epsilon_G\), and

\[
G(s,\hat a)\le\min_aG(s,a)+\epsilon_A.
\]

Then one-step optimal-action regret under \(G_T^*\) is at most

\[
2\epsilon_G+\epsilon_A.
\]

If the same bound holds at every visited state, discounted accumulated
action-score regret is at most

\[
\frac{2\epsilon_G+\epsilon_A}{1-\gamma}.
\]

**Proof.** Let \(a^*=\arg\min_aG_T^*(s,a)\). Then

\[
G_T^*(s,\hat a)
\le G(s,\hat a)+\epsilon_G
\le G(s,a^*)+\epsilon_A+\epsilon_G
\le G_T^*(s,a^*)+2\epsilon_G+\epsilon_A.
\]

Summing discounted per-step score regret gives the second bound. Turning this
score bound into an environment-return bound additionally requires that the
declared G fixed point equals the task's regularized cost-to-go. \(\square\)

A fixed candidate radius does not establish \(\epsilon_A\). The engine must
measure or derive inference suboptimality over its declared action domain.

### Proposition 1: Recoverability Under Bounded Errors

Let \(\mathcal S_{safe}\) be control-invariant under the exact updated-dynamics
controller. Suppose every exact selected successor has distance at least
\(m>0\) from its boundary. If

\[
\epsilon_x+L_a\epsilon_a<m,
\]

where \(\epsilon_x\) bounds successor prediction error and \(L_a\) is dynamics
sensitivity to action, then the approximate engine remains in
\(\mathcal S_{safe}\).

**Proof.** The real successor differs from the exact-controller successor by at
most \(\epsilon_x+L_a\epsilon_a<m\), so it cannot cross the boundary. Induction
over control ticks proves forward invariance. \(\square\)

This is conditional; no Walker invariant set or margin is currently certified.

### Proposition 2: Unobserved Terrain Cannot Have a Universal Guarantee

Suppose two terrains produce identical observation histories through time
\(t\), but their safe-action sets at \(t\) are disjoint. No controller using
only that history can guarantee safety on both.

**Proof.** Identical histories force the same action distribution. Since the
safe sets are disjoint, that distribution cannot assign probability one to
both. \(\square\)

An anticipatory terrain guarantee therefore requires observable upcoming
geometry, or a declared terrain family for which a common reactive action stays
safe until contact information arrives.

### Composed Engine Bound

Combining the results gives the engineering guarantee. If the following are
bounded over a declared state/action and perturbation set,

```text
epsilon_T   learned-model error
epsilon_c   preference/cost error
epsilon_B   Bellman/EFE residual
epsilon_op  predictive-coding plus fixed-point operator error
epsilon_A   action-inference suboptimality
```

then G error and action-score regret are bounded by known functions of those
terms and \(1/(1-\gamma)\). Under the additional identification of G with the
task's regularized cost-to-go, this becomes a behavioral performance bound.
Hardware parallelism reduces time to reach the residual tolerance; it does not
remove an error term.

## Current Proof Obligations

| Obligation | Current status |
|---|---|
| Updated-dynamics Bellman/EFE operator contracts | Proven above for the declared operator |
| Local G settling matches that operator | Partial numerical evidence; complete online audit missing |
| Bellman/EFE residual stays bounded during adaptation | Finite sampled audit implemented; current envelope endpoints exceed the declared tolerance |
| Transition error is uniform over candidate actions | Finite sampled candidate audit implemented; current envelope endpoints exceed the declared tolerance |
| Action inference has certified \(\epsilon_A\) | Finite sampled audit implemented; current envelope endpoints exceed the declared tolerance |
| Relevant upcoming terrain is observable | False for standard proprioceptive Walker observations |
| Recoverable invariant set and margin \(m\) are known | Not established |
| Complete local/fixed-point error \(\epsilon_{op}\) is bounded | Individual audits pass; integrated adaptive path remains |

The present rough-terrain experiments cannot inherit the composed guarantee.
The next software work must measure these obligations before changing learning
rates, candidate radii, or terrain difficulty again.

## Certified Envelope 1: Reactive Dynamics Adaptation

The first guarantee target is fixed before further experiments. It covers
changes whose effects are identifiable from the existing proprioceptive state
and which do not require action before they become observable:

```text
floor sliding-friction scale:       [0.2, 1.0]
actuator-effectiveness scale:       [0.5, 1.0]
constant ground inclination:        bounded by the recoverability audit
contact compliance/damping change:  bounded by the recoverability audit
```

The following are outside this first envelope:

```text
unobserved upcoming steps, gaps, or obstacles
terrain requiring anticipatory foot placement before contact
loss of controllability
states outside the transferred fall-to-gait recoverable set
```

The actuator lower bound is `0.5`, not the previously tested `0.3`, because the
current engine has not demonstrated sustained recoverability below `0.5`.
Changing this bound requires a new proof certificate, not a parameter edit.

For every certified point in the envelope, the simulator must record:

```text
epsilon_T   maximum next-state error over all evaluated candidate actions
epsilon_B   maximum Bellman/EFE residual over those state/action pairs
epsilon_A   selected-action score gap to the oracle candidate minimum
margin      minimum measured distance to the declared recoverability boundary
tau_T       ticks until epsilon_T enters and remains inside tolerance
tau_G       ticks until epsilon_B enters and remains inside tolerance
tau_escape  ticks until the recoverability margin would be exhausted
```

Acceptance requires

\[
\tau_T+\tau_G<\tau_{escape}
\]

and

\[
\epsilon_x+L_a\epsilon_a<m.
\]

The simulation oracle may clone MuJoCo state to evaluate counterfactual
candidate transitions for certification only. Oracle transitions must never be
fed to the deployed engine or used for action selection, learning, rollback, or
checkpoint choice.

### First endpoint certificates

The first two endpoint runs used 65 candidate lanes and sampled the full lane
set every 100 control steps after the perturbation. The fixed provisional
tolerances were \(\epsilon_T\leq0.25\), \(\epsilon_B\leq1.0\), and
\(\epsilon_A\leq0.25\). They were not changed after observing the results.

| Endpoint | Behavioral result | max \(\epsilon_T\) | max \(\epsilon_B\) | max \(\epsilon_A\) | min margin | Certificate |
|---|---|---:|---:|---:|---:|---|
| friction scale `0.2` | upright; tail reward/step `6.008` | `0.724` | `2.379` | `0.367` | `0.134` | FAIL |
| actuator scale `0.5` | upright; tail reward/step `5.378` | `2.158` | `12.388` | `0.520` | `0.107` | FAIL |

Both runs preserved the empirical healthy-state margin, but neither satisfies
the declared model, Bellman/EFE, or action-ranking tolerances. Consequently,
these are robustness observations, not certified adaptation guarantees. The
audit is finite and sampled over evaluated action lanes; it is not a uniform
proof over the continuous state/action domain. The next valid step is to close
these measured equation errors or derive justified tolerances from a verified
invariant-set margin, not to relax the thresholds to fit the runs.

A subsequent continuous epistemic-identification test used bounded fast/slow
transition disagreement in every candidate lane. The mechanism passed its
deterministic causality and safety-dominance audit, but it did not recover from
persistent one-leg effectiveness `0.3`: frozen control failed at step `1048`
and the online epistemic engine failed at step `965`. Its sampled maxima were
\(\epsilon_T=4.093\), \(\epsilon_B=10.036\), and \(\epsilon_A=2.112\), and the
recoverability margin became negative. Consequently, continuous information
seeking is implementable but is not sufficient for the guarantee when the
counterfactual model is inaccurate on exploratory actions.

The subsequent normalized-LMS affine residual audit establishes the narrower
identification result. Under persistent excitation it reached `1.49e-8`
maximum error on 16 withheld nearby actions in a changed linear system. The
same local layer delayed Walker failure (`1048 -> 1302`) and produced transient
recovery at step `1650`, but stable recovery failed. Walker's sampled
transition error reached `8.561`, demonstrating that the affine model class
does not satisfy the candidate-wide assumption across nonlinear contact modes.
This is a model-class boundary, not evidence for adjusting the LMS rate.

Contact-gated residual banks pass the corresponding deterministic switched-
system audit (`2.98e-8` withheld-candidate error), but do not solve Walker.
They reduce mean executed-transition MSE from `0.420` to `0.106` while causing
earlier failure (`1302 -> 760`); candidate-wide error still reaches `9.587`.
The proof obligation is therefore candidate calibration under sparse contact-
mode visitation, not average prediction loss or contact separation alone.

Finite recursive T-conditioned G propagation also passes its deterministic
delayed-consequence audit: the one-step score ties, depth two selects the
correct delayed action, and reversing only T reverses the ranking. On Walker,
fixed depth three fails at step `956` with maximum sampled transition error
`5.225`. Thus the stale-G mechanism can be corrected algebraically, but deeper
backups amplify model error unless candidate-wide T accuracy is already
bounded. This result rejects recursive depth alone as the recovery solution.

The subsequent fixed-architecture terrain envelope made no algorithm changes
across 30 paired runs (`5` roughness levels x `3` seeds x frozen/online). Frozen
versus online pass counts were respectively `3/3 vs 3/3`, `3/3 vs 3/3`, `3/3
vs 1/3`, `1/3 vs 1/3`, and `1/3 vs 0/3` from `1x` through `4.5x`. No severity
showed a consistent online advantage. The current Walker deployment is thus
not certified, and is empirically falsified over this matrix, as a robust
rough-terrain adaptation improvement over its frozen counterpart.

An audit-only oracle decomposition isolates the failure on the fixed `3x`, seed
`7` case. Learned T plus learned G fails (`4.849` mean rough reward, minimum
height `0.312`). Substituting only exact one-step candidate transitions while
retaining learned G and the same 65 actions passes (`6.192`, height `0.979`). A
five-step real-return oracle also passes (`5.781`, height `0.979`). Thus the
candidate set and existing G are sufficient in this case; candidate-wide
online T prediction is the primary implementation bottleneck. Oracle physics
is diagnostic only and is never a deployable mechanism or learning target.

The follow-up ordinary-T audit shows that the existing local neural update has
the correct candidate-wide direction. Across 28 rough-terrain states, one
executed-action update reduced mean executed MSE `0.2396 -> 0.1978` and mean
unexecuted-candidate MSE `0.2430 -> 0.2029`; all 64 alternatives improved at
all 28 samples. The network formulation is therefore not merely fitting the
executed action. Its current limitation is convergence magnitude per physical
tick: roughly `16.5%` average reduction leaves T too inaccurate for reliable
ranking before the body advances.

Repeating the same local T update on the same real transition gives monotonic
candidate-wide convergence: unexecuted-candidate MSE falls from `0.2430` to
`0.2029`, `0.1713`, `0.1227`, `0.0641`, `0.0197`, and `0.0040` at `1`, `2`,
`4`, `8`, `16`, and `32` updates. Sixteen updates were fixed before behavioral
validation. At `3x` roughness this changes online performance from `1/3` passes
and `3.768` mean reward to `3/3` and `6.215`, compared with frozen `3/3` and
`5.933`. At `4x`, one frozen-fails/online-succeeds seed appears, but aggregate
online performance remains `1/3`, so no broad `4x` advantage is claimed. This
is direct evidence that additional local computation between physical samples,
the intended hardware regime, can convert harmful online plasticity into useful
bounded-domain adaptation without changing the network formulation.

The combined unseen-terrain fall test supplies a stricter preliminary result.
On a `3x` held-out rough track, a 20-step `-500` torso torque made the frozen
seed-7 engine fall and remain down. The matched online engine with 32 local T
updates also fell, recovered the existing gait criteria after 125 control
steps, and completed the track. There was one reset before deployment and none
afterward; no replay, oracle, remap, autograd, or external controller was used.
Seed 17 failed for frozen, online-32, and online-64, so this is evidence of
possible same-engine online fall recovery, not a seed-robust guarantee.

An audit-only seed-17 decomposition then tested exact one-step ranking, exact
25-step policy-continuation returns, a five-times broader candidate radius,
and sustained broader 25-step action offsets. Every variant failed to recover.
The seed-17 boundary is therefore not additional T-settling speed or a stale
ranking over the tested candidates. The transferred recovery skill and tested
sequence family do not span that landing pose; richer coordinated sequence
inference or broader acquired fall competence is required. The audit does not
establish that no physically valid recovery trajectory exists.

Continuous G-distributed candidate sampling plus decaying recurrent motor
activity closes part of that boundary without a planner or mode switch. On the
previously failing seed 17, the local engine fell at step `1515`, recovered at
`2011`, and completed the `3x` rough track at `2709`. The mechanism is active
on every tick and stores its temporal state in recurrent activity and existing
synaptic state. No oracle, replay, reset, teacher, remap, or external controller
participated. This demonstrates one online multi-step recovery discovery.

It does not yet demonstrate retention: repeated identical torques, including
one triggered at the closest recurring pre-push state, caused a second
unrecovered fall. The remaining boundary is consolidation of a discovered
sequence into reusable G/policy state, not initial online exploration.

The categorical candidate-selector eligibility rule passes deterministic
hardware-local audits for competition, update sign, zero-error behavior, and
delayed trace decay. It does not yet pass Walker integration: at the existing
G learning rate it prevents the seed-17 recovery from recurring. Eligibility
storage alone is therefore not the missing proof.

A separate controlled gate now verifies local two-timescale consolidation.
Eligibility-tagged fast weights capture a delayed successful sequence;
repeated local pre/post success transfers it into slow weights and increases
per-synapse confidence; confidence then damps contradictory updates at those
synapses. Across five fixed seeds, an unprotected control forgets after 256
overlapping updates while the protected network retains and reuses the exact
sequence after its fast weights are cleared. This mechanism uses no replay,
controller, global snapshot, or mode switch. Walker integration remains an
open acceptance gate and must not be inferred from the controlled result.

The first fixed Walker integration failed retention. It recovered from the
first seed-17 push and traversed the rough track, but failed after the second
identical push. Continuous local preference/surprise gating produced `4170`
consolidation events and saturated maximum confidence near `1.0`, protecting
too much activity rather than the causal recovery sequence. This implementation
is retained only as a negative diagnostic; it is not evidence of Walker
consolidation and was not followed by a parameter sweep.

Adaptive preference-event segmentation also fails this gate. It reduces the
event count to `17`, but a pre-push audit shows that `15` events and confidence
`0.987` occur before any physical perturbation. Preference rebound is therefore
not a sufficiently specific local marker of causal recovery in periodic gait.
No Walker retention claim may be based on this mechanism.

An analysis-only transition-error context audit also fails its predeclared
selectivity gate. Repeated identical pushes produce moderately aligned residual
centroids (cosine `0.768`) and are slightly closer to one another than to their
pre-push centroids (margin `0.065`), but ordinary within-gait residual variation
dominates: push/clean separation ratios are `0.216` and `0.257`. Raw `T` error
must therefore not be used as a protected-memory address in the current engine.
The audit never participated in control or learning.

Distributed neural reactivation is now an explicitly permitted augmented mode,
provided sequence content exists only as recurrent activity and synaptic state.
The controlled audit passes five fixed seeds: local recurrent eligibility
captures a delayed successful sequence, autonomous internal ticks reproduce it
exactly for twelve cycles, and the same categorical local policy update retains
it after 256 contradictory updates and removal of fast recurrent weights. An
unprotected control forgets. There is no transition store, replay address,
sampler, minibatch, or external content selector. This is not yet a Walker
result and must not be reported as strict Millidge Algorithm 1.

The first Walker mappings fail. Twelve fixed internal ticks using policy-hidden
winner assemblies preserve clean rough-terrain gait, but neither raw positive
reward nor bootstrapped preference-error modulation recovers after the first
push. The latter executes `76,500` internal updates across `81` assemblies and
still remains fallen. The mechanism therefore consolidates common coarse
activity rather than the rare recovery trajectory. These runs are negative
diagnostics, not evidence of Walker learning, and were not followed by a
parameter sweep.

## Replay-to-reactivation equivalence theorem

Let (x=(s,a,r,s')) denote the information consumed by one reference
RL-equivalent AIF update, let (mu) be the replay sampling distribution, and
let

\[
u_\theta(x) \in \mathbb{R}^p
\]

be the complete reference parameter increment before multiplication by the
learning rate. This includes the encoder, decoder, transition, policy, and
(G=-Q/\alpha) terms and any local optimizer state included in the declared
reference.

Let (E(x)=z) be the distributed neural activity code. Let recurrent neural
dynamics have stationary activity distribution \(\nu\), and let
\(\tilde u_\theta(z)\) be the update generated by local predictive-coding and
synaptic dynamics from reactivated activity.

### Theorem 1: exact expected-update equivalence

Assume:

1. **Update sufficiency:** for \(\mu\)-almost every transition,
   \(u_\theta(x)=\tilde u_\theta(E(x))\).
2. **Distribution equivalence:** \(\nu=E_\#\mu\), the pushforward of replay
   probability through the neural encoder.
3. **Local transport equivalence:** predictive-coding settling, quantization,
   and synaptic update arithmetic introduce zero declared update error.

Then

\[
\mathbb{E}_{z\sim\nu}[\tilde u_\theta(z)]
=
\mathbb{E}_{x\sim\mu}[u_\theta(x)].
\]

**Proof.** By assumption 2 and the definition of a pushforward measure,

\[
\int \tilde u_\theta(z)\,d\nu(z)
=
\int \tilde u_\theta(E(x))\,d\mu(x).
\]

Assumption 1 replaces the integrand on the right with \(u_\theta(x)\).
Assumption 3 ensures that the physical local update equals the declared
mathematical update. Therefore the expected increments are equal. \(\square\)

This proves that centralized replay is not mathematically essential to the
update. What is essential is its induced information and sampling measure.
Distributed recurrent activity is an exact substitute only when it preserves
both.

### Proposition 1: necessary information condition

If two transitions (x_1,x_2) have the same neural code,
(E(x_1)=E(x_2)), but require different reference updates,
(u_\theta(x_1)\neq u_\theta(x_2)), then no deterministic code-local rule
(\tilde u_\theta(E(x))\) can reproduce both updates exactly.

**Proof.** A deterministic function has one output for one input. The shared
code would require that output to equal two different vectors, which is a
contradiction. \(\square\)

This is the formal failure in the first Walker winner-assembly experiment:
physically different gait, fall, and recovery states collided in the same
assembly while requiring different policy and (G) updates.

### Corollary 1: approximate update bound

Suppose the code-local update approximation error is at most
\(\epsilon_{\mathrm{code}}\), predictive-coding/fixed-point transport error is
at most \(\epsilon_{\mathrm{local}}\), and the code-local update is
(L_z)-Lipschitz. Then

\[
\left\|
\mathbb{E}_{\mu}[u_\theta]
-
\mathbb{E}_{\nu}[\tilde u_\theta]
\right\|
\le
\epsilon_{\mathrm{code}}
+L_z W_1(E_\#\mu,\nu)
+\epsilon_{\mathrm{local}}.
\]

This follows by adding and subtracting the expectation under (E_\#\mu),
applying the triangle inequality, and applying the Kantorovich--Rubinstein
bound to the distribution term.

For a finite code with a bounded update norm (B), total variation gives the
alternative bound

\[
\|\mathbb{E}_{\mu}[u]-\mathbb{E}_{\nu}[u]\|
\le 2B\,\mathrm{TV}(E_\#\mu,\nu).
\]

### Corollary 2: finite-update parameter divergence

If the parameter-update map is (L_\theta)-Lipschitz and the per-update
reactivation error is bounded by \(\epsilon\), then after (K) updates of size
\(\eta\),

\[
\|\theta_K^{\mathrm{react}}-\theta_K^{\mathrm{replay}}\|
\le
\eta\epsilon
\sum_{j=0}^{K-1}(1+\eta L_\theta)^j.
\]

When (L_\theta=0), this reduces to (K\eta\epsilon). The result follows by
applying the one-step Lipschitz recurrence and induction.

### What is and is not proved

The theorem proves an equivalence criterion and explicit mismatch bounds. It
does not assume or claim that the current Walker recurrent circuit satisfies
the premises. Establishing the following is mandatory before claiming local
replay replacement:

```text
the neural code is sufficient for every five-role reference update
the recurrent activity distribution matches the reference replay distribution
local PC/fixed-point updates match the reference update within tolerance
the accumulated parameter-error bound preserves policy action rankings
the resulting gait matches the reference behavior across fixed seeds
```

The controlled four-step reactivation audit satisfies these conditions by
construction. The first Walker winner-assembly mapping violates update
sufficiency and therefore cannot be equivalent, regardless of additional
reactivation ticks.
