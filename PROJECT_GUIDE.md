## objective

I want to harden a predictive coding core. look in the commit history. i had predictive coding code in neuralcomputer.sv. my aim is to get a physical hardware macro with Librelane

## current reductions/optimizations

// -- don't need beyond this line
// State output
output logic [31:0]               x_i_ieee,

// Back output (vector, not streamed): θ .* ε_i for all true presynaptic j in [0..N-1]
output logic                      back_vec_valid_o,
output logic [31:0]               back_vec_ieee [J],

// Learning rate and optional external clamp
input  logic [31:0]              alpha_ieee,
input  logic [31:0]              gamma_ieee,
input  logic                     x_set_en,
input  logic [31:0]              x_obs_ieee,

input logic [31:0] theta_preset_ieee [J]
okay well now i'm looking to get rid of these pins
we don't need to broadcast x_i_ieee other than for debugging
the back stuff can be shared with x_vec_ieee by making it inout and having the wires shared bidirectionally
alpha, gamma can be declared as local params
theta_preset can be declared and hardcoded upon synthesis
x_set_en, x_obs_ieee similarly can be hardcoded given we decide to make a neuron a clamped neuron