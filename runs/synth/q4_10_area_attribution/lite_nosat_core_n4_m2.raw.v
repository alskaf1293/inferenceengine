`default_nettype none
module activation_q4_10 (
	in_q,
	f_q,
	fp_q
);
	reg _sv2v_0;
	parameter signed [31:0] ACT_KIND = 1;
	input wire signed [13:0] in_q;
	output reg signed [13:0] f_q;
	output reg signed [13:0] fp_q;
	localparam signed [13:0] q4_10_pkg_Q_ONE = 14'sd1024;
	localparam signed [13:0] q4_10_pkg_Q_ZERO = 14'sd0;
	function automatic signed [13:0] q4_10_pkg_q_relu;
		input reg signed [13:0] value;
		q4_10_pkg_q_relu = (value[13] ? q4_10_pkg_Q_ZERO : value);
	endfunction
	function automatic signed [13:0] q4_10_pkg_q_relu_prime;
		input reg signed [13:0] value;
		q4_10_pkg_q_relu_prime = (value[13] || (value == q4_10_pkg_Q_ZERO) ? q4_10_pkg_Q_ZERO : q4_10_pkg_Q_ONE);
	endfunction
	always @(*) begin
		if (_sv2v_0)
			;
		(* full_case, parallel_case *)
		case (ACT_KIND)
			0: begin
				f_q = in_q;
				fp_q = q4_10_pkg_Q_ONE;
			end
			1: begin
				f_q = q4_10_pkg_q_relu(in_q);
				fp_q = q4_10_pkg_q_relu_prime(in_q);
			end
			default: begin
				f_q = in_q;
				fp_q = q4_10_pkg_Q_ONE;
			end
		endcase
	end
	initial _sv2v_0 = 0;
endmodule
`default_nettype wire
`default_nettype none
module neuron_core_single_back_q4_10_lite (
	clk,
	rst_n,
	theta_preset_q,
	start_tick,
	state_reset_i,
	busy_o,
	done_o,
	alpha_q,
	gamma_q,
	x_set_en,
	x_obs_q,
	x_vec_q,
	back_in_q,
	x_i_q,
	back_vec_valid_o,
	back_vec_q
);
	reg _sv2v_0;
	parameter [0:0] CLAMP_HARD = 1'b1;
	parameter signed [31:0] ACT_KIND = 1;
	parameter signed [31:0] N = 4;
	parameter signed [31:0] M = 2;
	parameter [0:0] SATURATING = 1'b1;
	parameter signed [13:0] X_I_INIT_Q = 14'sd0;
	parameter signed [13:0] BIAS_INIT_Q = 14'sd0;
	parameter signed [31:0] N_SAFE = (N > 1 ? N : 2);
	parameter signed [31:0] M_SAFE = (M > 1 ? M : 2);
	input wire clk;
	input wire rst_n;
	input wire signed [(N * 14) - 1:0] theta_preset_q;
	input wire start_tick;
	input wire state_reset_i;
	output wire busy_o;
	output reg done_o;
	input wire signed [13:0] alpha_q;
	input wire signed [13:0] gamma_q;
	input wire x_set_en;
	input wire signed [13:0] x_obs_q;
	input wire signed [(N * 14) - 1:0] x_vec_q;
	input wire signed [(M * 14) - 1:0] back_in_q;
	output wire signed [13:0] x_i_q;
	output reg back_vec_valid_o;
	output wire signed [(N * 14) - 1:0] back_vec_q;
	localparam signed [31:0] N_EFF = N + 1;
	localparam signed [13:0] q4_10_pkg_Q_MAX = 14'sh1fff;
	localparam signed [13:0] q4_10_pkg_Q_MIN = 14'sh2000;
	function automatic signed [13:0] q4_10_pkg_q_sat;
		input reg signed [27:0] value;
		if (value > $signed({{14 {q4_10_pkg_Q_MAX[13]}}, q4_10_pkg_Q_MAX}))
			q4_10_pkg_q_sat = q4_10_pkg_Q_MAX;
		else if (value < $signed({{14 {q4_10_pkg_Q_MIN[13]}}, q4_10_pkg_Q_MIN}))
			q4_10_pkg_q_sat = q4_10_pkg_Q_MIN;
		else
			q4_10_pkg_q_sat = value[13:0];
	endfunction
	function automatic signed [13:0] l_sat;
		input reg signed [27:0] value;
		if (SATURATING)
			l_sat = q4_10_pkg_q_sat(value);
		else
			l_sat = value[13:0];
	endfunction
	function automatic signed [13:0] l_add;
		input reg signed [13:0] a;
		input reg signed [13:0] b;
		l_add = l_sat($signed(a) + $signed(b));
	endfunction
	function automatic signed [13:0] l_sub;
		input reg signed [13:0] a;
		input reg signed [13:0] b;
		l_sub = l_sat($signed(a) - $signed(b));
	endfunction
	localparam signed [31:0] q4_10_pkg_FRAC_BITS = 10;
	function automatic signed [13:0] l_mul;
		input reg signed [13:0] a;
		input reg signed [13:0] b;
		reg signed [27:0] product;
		reg signed [27:0] rounded;
		begin
			product = $signed(a) * $signed(b);
			if (product >= 0)
				rounded = product + 28'sd512;
			else
				rounded = product - 28'sd512;
			l_mul = l_sat(rounded >>> q4_10_pkg_FRAC_BITS);
		end
	endfunction
	reg [3:0] st;
	reg [$clog2(N_EFF) - 1:0] j;
	reg [$clog2(M_SAFE) - 1:0] r;
	reg signed [13:0] x_i;
	reg signed [13:0] mu_acc;
	reg signed [13:0] eps_i;
	reg signed [13:0] m_i;
	reg signed [13:0] back_sum;
	reg signed [13:0] back_eff;
	reg signed [13:0] theta [0:N_EFF - 1];
	reg signed [13:0] back_vec_state_q [0:N - 1];
	wire signed [13:0] x_i_eff;
	assign x_i_eff = (x_set_en ? x_obs_q : x_i);
	assign x_i_q = x_i_eff;
	assign busy_o = st != 4'd0;
	wire signed [13:0] phi_xi_unused;
	wire signed [13:0] phi_prime_xi;
	activation_q4_10 #(.ACT_KIND(ACT_KIND)) ACT_LOCAL_FEAT(
		.in_q(x_i_eff),
		.f_q(phi_xi_unused),
		.fp_q(phi_prime_xi)
	);
	wire is_bias_idx = j == N;
	localparam signed [13:0] q4_10_pkg_Q_ONE = 14'sd1024;
	wire signed [13:0] xj_raw = (is_bias_idx ? q4_10_pkg_Q_ONE : x_vec_q[((N - 1) - (j < N ? j : 0)) * 14+:14]);
	wire signed [13:0] xj_act_raw;
	wire signed [13:0] xj_actp_unused;
	activation_q4_10 #(.ACT_KIND(ACT_KIND)) ACT_PRE(
		.in_q(xj_raw),
		.f_q(xj_act_raw),
		.fp_q(xj_actp_unused)
	);
	wire signed [13:0] xj_act = (is_bias_idx ? q4_10_pkg_Q_ONE : xj_act_raw);
	reg signed [13:0] mul_a;
	reg signed [13:0] mul_b;
	wire signed [13:0] mul_y;
	localparam signed [13:0] q4_10_pkg_Q_ZERO = 14'sd0;
	always @(*) begin
		if (_sv2v_0)
			;
		mul_a = q4_10_pkg_Q_ZERO;
		mul_b = q4_10_pkg_Q_ZERO;
		(* full_case, parallel_case *)
		case (st)
			4'd1: begin
				mul_a = theta[j];
				mul_b = xj_act;
			end
			4'd2: begin
				mul_a = alpha_q;
				mul_b = l_sub(x_i_eff, mu_acc);
			end
			4'd4: begin
				mul_a = back_sum;
				mul_b = phi_prime_xi;
			end
			4'd5: begin
				mul_a = theta[(j < N ? j : 0)];
				mul_b = eps_i;
			end
			4'd6: begin
				mul_a = m_i;
				mul_b = xj_act;
			end
			4'd7: begin
				mul_a = gamma_q;
				mul_b = l_sub(back_eff, eps_i);
			end
			default: begin
				mul_a = q4_10_pkg_Q_ZERO;
				mul_b = q4_10_pkg_Q_ZERO;
			end
		endcase
	end
	assign mul_y = l_mul(mul_a, mul_b);
	genvar _gv_go_2;
	generate
		for (_gv_go_2 = 0; _gv_go_2 < N; _gv_go_2 = _gv_go_2 + 1) begin : G_BACK_OUT_Q
			localparam go = _gv_go_2;
			assign back_vec_q[((N - 1) - go) * 14+:14] = back_vec_state_q[go];
		end
	endgenerate
	always @(posedge clk) begin
		done_o <= 1'b0;
		back_vec_valid_o <= 1'b0;
		if (!rst_n) begin
			st <= 4'd0;
			j <= 1'sb0;
			r <= 1'sb0;
			x_i <= X_I_INIT_Q;
			mu_acc <= q4_10_pkg_Q_ZERO;
			eps_i <= q4_10_pkg_Q_ZERO;
			m_i <= q4_10_pkg_Q_ZERO;
			back_sum <= q4_10_pkg_Q_ZERO;
			back_eff <= q4_10_pkg_Q_ZERO;
			begin : sv2v_autoblock_1
				reg signed [31:0] k;
				for (k = 0; k < N; k = k + 1)
					theta[k] <= theta_preset_q[((N - 1) - k) * 14+:14];
			end
			theta[N] <= BIAS_INIT_Q;
		end
		else if (state_reset_i) begin
			st <= 4'd0;
			j <= 1'sb0;
			r <= 1'sb0;
			x_i <= X_I_INIT_Q;
			mu_acc <= q4_10_pkg_Q_ZERO;
			eps_i <= q4_10_pkg_Q_ZERO;
			m_i <= q4_10_pkg_Q_ZERO;
			back_sum <= q4_10_pkg_Q_ZERO;
			back_eff <= q4_10_pkg_Q_ZERO;
		end
		else
			(* full_case, parallel_case *)
			case (st)
				4'd0:
					if (start_tick) begin
						mu_acc <= q4_10_pkg_Q_ZERO;
						back_sum <= q4_10_pkg_Q_ZERO;
						j <= 1'sb0;
						r <= 1'sb0;
						st <= 4'd1;
					end
				4'd1: begin
					mu_acc <= l_add((j == {$clog2(N_EFF) {1'sb0}} ? q4_10_pkg_Q_ZERO : mu_acc), mul_y);
					if (j == (N_EFF - 1))
						st <= 4'd2;
					else
						j <= j + 1'b1;
				end
				4'd2: begin
					eps_i <= l_sub(x_i_eff, mu_acc);
					m_i <= mul_y;
					r <= 1'sb0;
					back_sum <= q4_10_pkg_Q_ZERO;
					st <= 4'd3;
				end
				4'd3: begin
					back_sum <= l_add((r == {$clog2(M_SAFE) {1'sb0}} ? q4_10_pkg_Q_ZERO : back_sum), back_in_q[((M - 1) - r) * 14+:14]);
					if (r == (M - 1)) begin
						j <= 1'sb0;
						st <= 4'd4;
					end
					else
						r <= r + 1'b1;
				end
				4'd4: begin
					back_eff <= mul_y;
					j <= 1'sb0;
					st <= 4'd5;
				end
				4'd5: begin
					if (j < N)
						back_vec_state_q[j] <= mul_y;
					if (j == (N - 1)) begin
						back_vec_valid_o <= 1'b1;
						j <= 1'sb0;
						st <= 4'd6;
					end
					else
						j <= j + 1'b1;
				end
				4'd6: begin
					theta[j] <= l_add(theta[j], mul_y);
					if (j == (N_EFF - 1))
						st <= 4'd7;
					else
						j <= j + 1'b1;
				end
				4'd7: begin
					if (CLAMP_HARD && x_set_en)
						x_i <= x_obs_q;
					else
						x_i <= l_add(x_i, mul_y);
					done_o <= 1'b1;
					st <= 4'd0;
				end
				default: st <= 4'd0;
			endcase
	end
	initial _sv2v_0 = 0;
endmodule
`default_nettype wire
`default_nettype none
`default_nettype wire
`default_nettype none
`default_nettype wire
module lite_nosat_core_n4_m2_area_top (
	clk,
	rst_n,
	start_tick,
	state_reset_i,
	x_set_en,
	alpha_q,
	gamma_q,
	x_obs_q,
	theta0,
	theta1,
	theta2,
	theta3,
	x0,
	x1,
	x2,
	x3,
	back0,
	back1,
	busy_o,
	done_o,
	back_vec_valid_o,
	x_i_q,
	back_vec0,
	back_vec1,
	back_vec2,
	back_vec3
);
	input wire clk;
	input wire rst_n;
	input wire start_tick;
	input wire state_reset_i;
	input wire x_set_en;
	input wire signed [13:0] alpha_q;
	input wire signed [13:0] gamma_q;
	input wire signed [13:0] x_obs_q;
	input wire signed [13:0] theta0;
	input wire signed [13:0] theta1;
	input wire signed [13:0] theta2;
	input wire signed [13:0] theta3;
	input wire signed [13:0] x0;
	input wire signed [13:0] x1;
	input wire signed [13:0] x2;
	input wire signed [13:0] x3;
	input wire signed [13:0] back0;
	input wire signed [13:0] back1;
	output wire busy_o;
	output wire done_o;
	output wire back_vec_valid_o;
	output wire signed [13:0] x_i_q;
	output wire signed [13:0] back_vec0;
	output wire signed [13:0] back_vec1;
	output wire signed [13:0] back_vec2;
	output wire signed [13:0] back_vec3;
	wire signed [55:0] theta;
	wire signed [55:0] x_vec;
	wire signed [27:0] back_in;
	wire signed [55:0] back_vec;
	assign theta[42+:14] = theta0;
	assign theta[28+:14] = theta1;
	assign theta[14+:14] = theta2;
	assign theta[0+:14] = theta3;
	assign x_vec[42+:14] = x0;
	assign x_vec[28+:14] = x1;
	assign x_vec[14+:14] = x2;
	assign x_vec[0+:14] = x3;
	assign back_in[14+:14] = back0;
	assign back_in[0+:14] = back1;
	assign back_vec0 = back_vec[42+:14];
	assign back_vec1 = back_vec[28+:14];
	assign back_vec2 = back_vec[14+:14];
	assign back_vec3 = back_vec[0+:14];
	neuron_core_single_back_q4_10_lite #(
		.N(4),
		.M(2),
		.ACT_KIND(0),
		.SATURATING(1'b0)
	) dut(
		.clk(clk),
		.rst_n(rst_n),
		.theta_preset_q(theta),
		.start_tick(start_tick),
		.state_reset_i(state_reset_i),
		.busy_o(busy_o),
		.done_o(done_o),
		.alpha_q(alpha_q),
		.gamma_q(gamma_q),
		.x_set_en(x_set_en),
		.x_obs_q(x_obs_q),
		.x_vec_q(x_vec),
		.back_in_q(back_in),
		.x_i_q(x_i_q),
		.back_vec_valid_o(back_vec_valid_o),
		.back_vec_q(back_vec)
	);
endmodule