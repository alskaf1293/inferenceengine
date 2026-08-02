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
module neuron_core_single_back_q4_10 (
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
	parameter signed [31:0] N = 8;
	parameter signed [31:0] M = 1;
	parameter signed [13:0] X_I_INIT_Q = 14'sd0;
	parameter signed [13:0] BIAS_INIT_Q = 14'sd0;
	parameter signed [13:0] BIAS_LR_SCALE_Q = 14'sd1024;
	parameter [0:0] FREEZE_BIAS = 1'b0;
	parameter signed [31:0] N_SAFE = (N > 1 ? N : 2);
	parameter signed [31:0] M_SAFE = (M > 1 ? M : 2);
	input wire clk;
	input wire rst_n;
	input wire signed [(N * 14) - 1:0] theta_preset_q;
	input wire start_tick;
	input wire state_reset_i;
	output reg busy_o;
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
	reg [$clog2(N_EFF) - 1:0] j;
	reg [$clog2(M_SAFE) - 1:0] r;
	reg signed [13:0] x_i;
	wire signed [13:0] x_i_eff;
	assign x_i_eff = (x_set_en ? x_obs_q : x_i);
	assign x_i_q = x_i_eff;
	wire signed [13:0] phi_xi_unused;
	wire signed [13:0] phi_prime_xi;
	activation_q4_10 #(.ACT_KIND(ACT_KIND)) ACT_LOCAL_FEAT(
		.in_q(x_i_eff),
		.f_q(phi_xi_unused),
		.fp_q(phi_prime_xi)
	);
	reg signed [13:0] mu_acc;
	reg signed [13:0] eps_i;
	reg signed [13:0] m_i;
	reg signed [13:0] back_sum;
	reg signed [13:0] back_eff;
	reg signed [13:0] theta [0:N_EFF - 1];
	reg signed [13:0] x_col_q [0:N - 1];
	reg signed [13:0] back_vec_state_q [0:N - 1];
	wire is_bias_idx = j == N;
	localparam signed [13:0] q4_10_pkg_Q_ONE = 14'sd1024;
	wire signed [13:0] xj_in_feat = (is_bias_idx ? q4_10_pkg_Q_ONE : x_col_q[(j < N ? j : 0)]);
	wire signed [13:0] xj_act_raw;
	wire signed [13:0] xj_actp_unused;
	activation_q4_10 #(.ACT_KIND(ACT_KIND)) ACT_PRE(
		.in_q(xj_in_feat),
		.f_q(xj_act_raw),
		.fp_q(xj_actp_unused)
	);
	wire signed [13:0] xj_act = (is_bias_idx ? q4_10_pkg_Q_ONE : xj_act_raw);
	wire signed [13:0] back_sum_c_in;
	wire signed [13:0] back_acc_out;
	localparam signed [13:0] q4_10_pkg_Q_ZERO = 14'sd0;
	assign back_sum_c_in = (r == {$clog2(M_SAFE) {1'sb0}} ? q4_10_pkg_Q_ZERO : back_sum);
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
	function automatic signed [13:0] q4_10_pkg_q_add;
		input reg signed [13:0] a;
		input reg signed [13:0] b;
		q4_10_pkg_q_add = q4_10_pkg_q_sat($signed(a) + $signed(b));
	endfunction
	assign back_acc_out = q4_10_pkg_q_add(back_sum_c_in, back_in_q[((M - 1) - r) * 14+:14]);
	wire signed [13:0] mu_c_in;
	wire signed [13:0] pred_mac_out;
	assign mu_c_in = (j == {$clog2(N_EFF) {1'sb0}} ? q4_10_pkg_Q_ZERO : mu_acc);
	wire signed [13:0] mul_y;
	assign pred_mac_out = q4_10_pkg_q_add(mul_y, mu_c_in);
	wire signed [13:0] err_sub_out;
	function automatic signed [13:0] q4_10_pkg_q_sub;
		input reg signed [13:0] a;
		input reg signed [13:0] b;
		q4_10_pkg_q_sub = q4_10_pkg_q_sat($signed(a) - $signed(b));
	endfunction
	assign err_sub_out = q4_10_pkg_q_sub(x_i_eff, mu_acc);
	wire signed [13:0] sub_back_minus_eps;
	wire signed [13:0] state_out;
	assign sub_back_minus_eps = q4_10_pkg_q_sub(back_eff, eps_i);
	assign state_out = q4_10_pkg_q_add(mul_y, x_i);
	reg signed [13:0] m_i_bias_scaled;
	wire signed [13:0] m_i_eff;
	wire signed [13:0] weight_out;
	assign m_i_eff = (j == N ? m_i_bias_scaled : m_i);
	assign weight_out = q4_10_pkg_q_add(mul_y, theta[j]);
	reg signed [13:0] mul_a;
	reg signed [13:0] mul_b;
	reg [3:0] st;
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
				mul_b = err_sub_out;
			end
			4'd4: begin
				mul_a = back_sum;
				mul_b = phi_prime_xi;
			end
			4'd5: begin
				mul_a = theta[(j < N ? j : 0)];
				mul_b = eps_i;
			end
			4'd6:
				if ((j == N) && (BIAS_LR_SCALE_Q != q4_10_pkg_Q_ONE)) begin
					mul_a = m_i;
					mul_b = BIAS_LR_SCALE_Q;
				end
				else begin
					mul_a = m_i_eff;
					mul_b = xj_act;
				end
			4'd7: begin
				mul_a = m_i_bias_scaled;
				mul_b = xj_act;
			end
			4'd8: begin
				mul_a = gamma_q;
				mul_b = sub_back_minus_eps;
			end
			default: begin
				mul_a = q4_10_pkg_Q_ZERO;
				mul_b = q4_10_pkg_Q_ZERO;
			end
		endcase
	end
	localparam signed [31:0] q4_10_pkg_FRAC_BITS = 10;
	function automatic signed [13:0] q4_10_pkg_q_mul;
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
			q4_10_pkg_q_mul = q4_10_pkg_q_sat(rounded >>> q4_10_pkg_FRAC_BITS);
		end
	endfunction
	assign mul_y = q4_10_pkg_q_mul(mul_a, mul_b);
	genvar _gv_go_1;
	generate
		for (_gv_go_1 = 0; _gv_go_1 < N; _gv_go_1 = _gv_go_1 + 1) begin : G_BACK_OUT_Q
			localparam go = _gv_go_1;
			assign back_vec_q[((N - 1) - go) * 14+:14] = back_vec_state_q[go];
		end
	endgenerate
	reg start_q;
	always @(posedge clk)
		if (!rst_n)
			start_q <= 1'b0;
		else
			start_q <= start_tick;
	wire start_edge = start_tick & ~start_q;
	always @(posedge clk)
		if (!rst_n) begin
			st <= 4'd0;
			j <= 1'sb0;
			r <= 1'sb0;
			busy_o <= 1'b0;
			done_o <= 1'b0;
			back_vec_valid_o <= 1'b0;
			mu_acc <= q4_10_pkg_Q_ZERO;
			eps_i <= q4_10_pkg_Q_ZERO;
			m_i <= q4_10_pkg_Q_ZERO;
			m_i_bias_scaled <= q4_10_pkg_Q_ZERO;
			back_sum <= q4_10_pkg_Q_ZERO;
			back_eff <= q4_10_pkg_Q_ZERO;
			begin : sv2v_autoblock_1
				reg signed [31:0] k;
				for (k = 0; k < N; k = k + 1)
					theta[k] <= theta_preset_q[((N - 1) - k) * 14+:14];
			end
			theta[N] <= BIAS_INIT_Q;
			begin : sv2v_autoblock_2
				reg signed [31:0] k;
				for (k = 0; k < N; k = k + 1)
					x_col_q[k] <= q4_10_pkg_Q_ZERO;
			end
			begin : sv2v_autoblock_3
				reg signed [31:0] k;
				for (k = 0; k < N; k = k + 1)
					back_vec_state_q[k] <= q4_10_pkg_Q_ZERO;
			end
			x_i <= X_I_INIT_Q;
		end
		else if (state_reset_i) begin
			st <= 4'd0;
			j <= 1'sb0;
			r <= 1'sb0;
			busy_o <= 1'b0;
			done_o <= 1'b0;
			back_vec_valid_o <= 1'b0;
			mu_acc <= q4_10_pkg_Q_ZERO;
			eps_i <= q4_10_pkg_Q_ZERO;
			m_i <= q4_10_pkg_Q_ZERO;
			m_i_bias_scaled <= q4_10_pkg_Q_ZERO;
			back_sum <= q4_10_pkg_Q_ZERO;
			back_eff <= q4_10_pkg_Q_ZERO;
			begin : sv2v_autoblock_4
				reg signed [31:0] k;
				for (k = 0; k < N; k = k + 1)
					x_col_q[k] <= q4_10_pkg_Q_ZERO;
			end
			begin : sv2v_autoblock_5
				reg signed [31:0] k;
				for (k = 0; k < N; k = k + 1)
					back_vec_state_q[k] <= q4_10_pkg_Q_ZERO;
			end
			x_i <= X_I_INIT_Q;
		end
		else begin
			done_o <= 1'b0;
			back_vec_valid_o <= 1'b0;
			(* full_case, parallel_case *)
			case (st)
				4'd0: begin
					busy_o <= 1'b0;
					if (start_edge) begin
						busy_o <= 1'b1;
						mu_acc <= q4_10_pkg_Q_ZERO;
						back_sum <= q4_10_pkg_Q_ZERO;
						j <= 1'sb0;
						r <= 1'sb0;
						begin : sv2v_autoblock_6
							reg signed [31:0] k;
							for (k = 0; k < N; k = k + 1)
								x_col_q[k] <= x_vec_q[((N - 1) - k) * 14+:14];
						end
						st <= 4'd1;
					end
				end
				4'd1: begin
					mu_acc <= pred_mac_out;
					if (j == (N_EFF - 1))
						st <= 4'd2;
					else
						j <= j + 1'b1;
				end
				4'd2: begin
					eps_i <= err_sub_out;
					m_i <= mul_y;
					m_i_bias_scaled <= mul_y;
					r <= 1'sb0;
					back_sum <= q4_10_pkg_Q_ZERO;
					st <= 4'd3;
				end
				4'd3: begin
					back_sum <= back_acc_out;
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
				4'd6:
					if (FREEZE_BIAS && (j == N)) begin
						theta[j] <= theta[j];
						st <= 4'd8;
					end
					else if ((j == N) && (BIAS_LR_SCALE_Q != q4_10_pkg_Q_ONE)) begin
						m_i_bias_scaled <= mul_y;
						st <= 4'd7;
					end
					else begin
						theta[j] <= weight_out;
						if (j == (N_EFF - 1))
							st <= 4'd8;
						else
							j <= j + 1'b1;
					end
				4'd7: begin
					theta[j] <= weight_out;
					st <= 4'd8;
				end
				4'd8: begin
					if (CLAMP_HARD && x_set_en)
						x_i <= x_obs_q;
					else
						x_i <= state_out;
					busy_o <= 1'b0;
					done_o <= 1'b1;
					st <= 4'd0;
				end
			endcase
		end
	initial _sv2v_0 = 0;
endmodule
`default_nettype wire
`default_nettype none
`default_nettype wire
`default_nettype none
`default_nettype wire
`default_nettype none
module pc_tile_q4_10 (
	clk,
	rst_n,
	enable_i,
	state_reset_i,
	alpha_q,
	gamma_q,
	sensory_valid_i,
	sensory_addr_i,
	sensory_q_i,
	back_valid_i,
	back_addr_i,
	back_q_i,
	clamp_valid_i,
	clamp_addr_i,
	clamp_q_i,
	tile_busy_o,
	tile_tick_o,
	active_neuron_o,
	action_q_o,
	action_valid_o,
	debug_read_en_i,
	debug_x_addr_i,
	debug_back_addr_i,
	debug_backvec_addr_i,
	debug_x_q_o,
	debug_back_q_o,
	debug_backvec_q_o
);
	reg _sv2v_0;
	parameter signed [31:0] K = 2;
	parameter signed [31:0] N = 2;
	parameter signed [31:0] M = 1;
	parameter signed [31:0] ACT_KIND = 1;
	parameter [0:0] CLAMP_HARD = 1'b1;
	function automatic signed [(N * 14) - 1:0] sv2v_cast_5BE12_signed;
		input reg signed [(N * 14) - 1:0] inp;
		sv2v_cast_5BE12_signed = inp;
	endfunction
	parameter signed [((K * N) * 14) - 1:0] THETA_INIT_Q = {K {sv2v_cast_5BE12_signed({N {14'sd0}})}};
	parameter signed [(K * 14) - 1:0] BIAS_INIT_Q = {K {14'sd0}};
	parameter signed [31:0] K_SAFE = (K > 1 ? K : 2);
	parameter signed [31:0] N_SAFE = (N > 1 ? N : 2);
	parameter signed [31:0] M_SAFE = (M > 1 ? M : 2);
	parameter signed [31:0] X_ADDR_W = (N_SAFE <= 2 ? 1 : $clog2(N_SAFE));
	parameter signed [31:0] B_ADDR_W = (M_SAFE <= 2 ? 1 : $clog2(M_SAFE));
	parameter signed [31:0] K_ADDR_W = (K_SAFE <= 2 ? 1 : $clog2(K_SAFE));
	input wire clk;
	input wire rst_n;
	input wire enable_i;
	input wire state_reset_i;
	input wire signed [13:0] alpha_q;
	input wire signed [13:0] gamma_q;
	input wire sensory_valid_i;
	input wire [X_ADDR_W - 1:0] sensory_addr_i;
	input wire signed [13:0] sensory_q_i;
	input wire back_valid_i;
	input wire [B_ADDR_W - 1:0] back_addr_i;
	input wire signed [13:0] back_q_i;
	input wire clamp_valid_i;
	input wire [K_ADDR_W - 1:0] clamp_addr_i;
	input wire signed [13:0] clamp_q_i;
	output wire tile_busy_o;
	output reg tile_tick_o;
	output wire [K_ADDR_W - 1:0] active_neuron_o;
	output reg signed [13:0] action_q_o;
	output reg action_valid_o;
	input wire debug_read_en_i;
	input wire [X_ADDR_W - 1:0] debug_x_addr_i;
	input wire [B_ADDR_W - 1:0] debug_back_addr_i;
	input wire [X_ADDR_W - 1:0] debug_backvec_addr_i;
	output wire signed [13:0] debug_x_q_o;
	output wire signed [13:0] debug_back_q_o;
	output wire signed [13:0] debug_backvec_q_o;
	reg [1:0] st;
	reg [K_ADDR_W - 1:0] active_idx;
	reg [K_ADDR_W - 1:0] done_idx;
	reg start_pulse [0:K - 1];
	wire core_busy [0:K - 1];
	wire core_done [0:K - 1];
	wire core_back_valid [0:K - 1];
	wire signed [13:0] core_x_q [0:K - 1];
	wire signed [(N * 14) - 1:0] core_back_vec_q [0:K - 1];
	wire signed [(N * 14) - 1:0] theta_init_q [0:K - 1];
	reg signed [13:0] x_mem_q [0:N - 1];
	reg signed [13:0] back_mem_q [0:M_SAFE - 1];
	reg signed [13:0] back_vec_mem_q [0:N - 1];
	reg signed [13:0] clamp_mem_q [0:K - 1];
	reg clamp_en_q [0:K - 1];
	wire signed [(N * 14) - 1:0] x_vec_to_core;
	wire signed [(M * 14) - 1:0] back_to_core;
	genvar _gv_xi_1;
	generate
		for (_gv_xi_1 = 0; _gv_xi_1 < N; _gv_xi_1 = _gv_xi_1 + 1) begin : G_X_TO_CORE
			localparam xi = _gv_xi_1;
			assign x_vec_to_core[((N - 1) - xi) * 14+:14] = x_mem_q[xi];
		end
	endgenerate
	genvar _gv_bi_1;
	generate
		for (_gv_bi_1 = 0; _gv_bi_1 < M; _gv_bi_1 = _gv_bi_1 + 1) begin : G_BACK_TO_CORE
			localparam bi = _gv_bi_1;
			assign back_to_core[((M - 1) - bi) * 14+:14] = back_mem_q[bi];
		end
	endgenerate
	genvar _gv_ko_1;
	generate
		for (_gv_ko_1 = 0; _gv_ko_1 < K; _gv_ko_1 = _gv_ko_1 + 1) begin : G_THETA_INIT
			localparam ko = _gv_ko_1;
			genvar _gv_ni_1;
			for (_gv_ni_1 = 0; _gv_ni_1 < N; _gv_ni_1 = _gv_ni_1 + 1) begin : G_THETA_INIT_INNER
				localparam ni = _gv_ni_1;
				assign theta_init_q[ko][((N - 1) - ni) * 14+:14] = THETA_INIT_Q[((((K - 1) - ko) * N) + ((N - 1) - ni)) * 14+:14];
			end
		end
	endgenerate
	genvar _gv_k_1;
	generate
		for (_gv_k_1 = 0; _gv_k_1 < K; _gv_k_1 = _gv_k_1 + 1) begin : G_CORE
			localparam k = _gv_k_1;
			neuron_core_single_back_q4_10 #(
				.CLAMP_HARD(CLAMP_HARD),
				.ACT_KIND(ACT_KIND),
				.N(N),
				.M(M),
				.BIAS_INIT_Q(BIAS_INIT_Q[((K - 1) - k) * 14+:14])
			) u_core(
				.clk(clk),
				.rst_n(rst_n),
				.theta_preset_q(theta_init_q[k]),
				.start_tick(start_pulse[k]),
				.state_reset_i(state_reset_i),
				.busy_o(core_busy[k]),
				.done_o(core_done[k]),
				.alpha_q(alpha_q),
				.gamma_q(gamma_q),
				.x_set_en(clamp_en_q[k]),
				.x_obs_q(clamp_mem_q[k]),
				.x_vec_q(x_vec_to_core),
				.back_in_q(back_to_core),
				.x_i_q(core_x_q[k]),
				.back_vec_valid_o(core_back_valid[k]),
				.back_vec_q(core_back_vec_q[k])
			);
		end
	endgenerate
	assign active_neuron_o = active_idx;
	assign tile_busy_o = st != 2'd0;
	localparam signed [13:0] q4_10_pkg_Q_ZERO = 14'sd0;
	assign debug_x_q_o = (debug_read_en_i && (debug_x_addr_i < N) ? x_mem_q[debug_x_addr_i] : q4_10_pkg_Q_ZERO);
	assign debug_back_q_o = (debug_read_en_i && (debug_back_addr_i < M) ? back_mem_q[debug_back_addr_i] : q4_10_pkg_Q_ZERO);
	assign debug_backvec_q_o = (debug_read_en_i && (debug_backvec_addr_i < N) ? back_vec_mem_q[debug_backvec_addr_i] : q4_10_pkg_Q_ZERO);
	always @(*) begin
		if (_sv2v_0)
			;
		begin : sv2v_autoblock_1
			reg signed [31:0] k;
			for (k = 0; k < K; k = k + 1)
				start_pulse[k] = 1'b0;
		end
		if (st == 2'd1)
			start_pulse[active_idx] = 1'b1;
	end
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
	function automatic signed [13:0] q4_10_pkg_q_add;
		input reg signed [13:0] a;
		input reg signed [13:0] b;
		q4_10_pkg_q_add = q4_10_pkg_q_sat($signed(a) + $signed(b));
	endfunction
	always @(posedge clk)
		if (!rst_n) begin
			st <= 2'd0;
			active_idx <= 1'sb0;
			done_idx <= 1'sb0;
			tile_tick_o <= 1'b0;
			action_valid_o <= 1'b0;
			action_q_o <= q4_10_pkg_Q_ZERO;
			begin : sv2v_autoblock_2
				reg signed [31:0] i;
				for (i = 0; i < N; i = i + 1)
					x_mem_q[i] <= q4_10_pkg_Q_ZERO;
			end
			begin : sv2v_autoblock_3
				reg signed [31:0] i;
				for (i = 0; i < N; i = i + 1)
					back_vec_mem_q[i] <= q4_10_pkg_Q_ZERO;
			end
			begin : sv2v_autoblock_4
				reg signed [31:0] i;
				for (i = 0; i < M_SAFE; i = i + 1)
					back_mem_q[i] <= q4_10_pkg_Q_ZERO;
			end
			begin : sv2v_autoblock_5
				reg signed [31:0] k;
				for (k = 0; k < K; k = k + 1)
					begin
						clamp_mem_q[k] <= q4_10_pkg_Q_ZERO;
						clamp_en_q[k] <= 1'b0;
					end
			end
		end
		else if (state_reset_i) begin
			st <= 2'd0;
			active_idx <= 1'sb0;
			done_idx <= 1'sb0;
			tile_tick_o <= 1'b0;
			action_valid_o <= 1'b0;
			action_q_o <= q4_10_pkg_Q_ZERO;
			begin : sv2v_autoblock_6
				reg signed [31:0] i;
				for (i = 0; i < N; i = i + 1)
					x_mem_q[i] <= q4_10_pkg_Q_ZERO;
			end
			begin : sv2v_autoblock_7
				reg signed [31:0] i;
				for (i = 0; i < N; i = i + 1)
					back_vec_mem_q[i] <= q4_10_pkg_Q_ZERO;
			end
			begin : sv2v_autoblock_8
				reg signed [31:0] i;
				for (i = 0; i < M_SAFE; i = i + 1)
					back_mem_q[i] <= q4_10_pkg_Q_ZERO;
			end
			begin : sv2v_autoblock_9
				reg signed [31:0] k;
				for (k = 0; k < K; k = k + 1)
					begin
						clamp_mem_q[k] <= q4_10_pkg_Q_ZERO;
						clamp_en_q[k] <= 1'b0;
					end
			end
		end
		else begin
			tile_tick_o <= 1'b0;
			action_valid_o <= 1'b0;
			if (sensory_valid_i && (sensory_addr_i < N))
				x_mem_q[sensory_addr_i] <= sensory_q_i;
			if (back_valid_i && (back_addr_i < M))
				back_mem_q[back_addr_i] <= back_q_i;
			if (clamp_valid_i && (clamp_addr_i < K)) begin
				clamp_mem_q[clamp_addr_i] <= clamp_q_i;
				clamp_en_q[clamp_addr_i] <= 1'b1;
			end
			(* full_case, parallel_case *)
			case (st)
				2'd0:
					if (enable_i) begin
						active_idx <= 1'sb0;
						begin : sv2v_autoblock_10
							reg signed [31:0] i;
							for (i = 0; i < N; i = i + 1)
								back_vec_mem_q[i] <= q4_10_pkg_Q_ZERO;
						end
						st <= 2'd1;
					end
				2'd1: begin
					done_idx <= active_idx;
					st <= 2'd2;
				end
				2'd2: begin
					if (core_back_valid[done_idx]) begin : sv2v_autoblock_11
						reg signed [31:0] i;
						for (i = 0; i < N; i = i + 1)
							back_vec_mem_q[i] <= (done_idx == {K_ADDR_W {1'sb0}} ? core_back_vec_q[done_idx][((N - 1) - i) * 14+:14] : q4_10_pkg_q_add(back_vec_mem_q[i], core_back_vec_q[done_idx][((N - 1) - i) * 14+:14]));
					end
					if (core_done[done_idx]) begin
						if (done_idx < N)
							x_mem_q[done_idx] <= core_x_q[done_idx];
						if (done_idx == (K - 1)) begin
							tile_tick_o <= 1'b1;
							action_valid_o <= 1'b1;
							action_q_o <= core_x_q[done_idx];
							st <= (enable_i ? 2'd1 : 2'd0);
							active_idx <= 1'sb0;
						end
						else begin
							active_idx <= done_idx + 1'b1;
							st <= 2'd1;
						end
					end
				end
				default: st <= 2'd0;
			endcase
		end
	initial _sv2v_0 = 0;
endmodule
`default_nettype wire
module tile_k2_n8_m1_area_top (
	clk,
	rst_n,
	enable_i,
	state_reset_i,
	alpha_q,
	gamma_q,
	sensory_valid_i,
	sensory_addr_i,
	sensory_q_i,
	back_valid_i,
	back_addr_i,
	back_q_i,
	clamp_valid_i,
	clamp_addr_i,
	clamp_q_i,
	tile_busy_o,
	tile_tick_o,
	action_valid_o,
	active_neuron_o,
	action_q_o,
	debug_x_q_o,
	debug_back_q_o,
	debug_backvec_q_o
);
	input wire clk;
	input wire rst_n;
	input wire enable_i;
	input wire state_reset_i;
	input wire signed [13:0] alpha_q;
	input wire signed [13:0] gamma_q;
	input wire sensory_valid_i;
	input wire [2:0] sensory_addr_i;
	input wire signed [13:0] sensory_q_i;
	input wire back_valid_i;
	input wire [0:0] back_addr_i;
	input wire signed [13:0] back_q_i;
	input wire clamp_valid_i;
	input wire [0:0] clamp_addr_i;
	input wire signed [13:0] clamp_q_i;
	output wire tile_busy_o;
	output wire tile_tick_o;
	output wire action_valid_o;
	output wire [0:0] active_neuron_o;
	output wire signed [13:0] action_q_o;
	output wire signed [13:0] debug_x_q_o;
	output wire signed [13:0] debug_back_q_o;
	output wire signed [13:0] debug_backvec_q_o;
	function automatic signed [111:0] sv2v_cast_112_signed;
		input reg signed [111:0] inp;
		sv2v_cast_112_signed = inp;
	endfunction
	localparam signed [223:0] THETA_INIT = {2 {sv2v_cast_112_signed({8 {14'sd0}})}};
	localparam signed [27:0] BIAS_INIT = {2 {14'sd0}};
	pc_tile_q4_10 #(
		.K(2),
		.N(8),
		.M(1),
		.ACT_KIND(1),
		.THETA_INIT_Q(THETA_INIT),
		.BIAS_INIT_Q(BIAS_INIT)
	) dut(
		.clk(clk),
		.rst_n(rst_n),
		.enable_i(enable_i),
		.state_reset_i(state_reset_i),
		.alpha_q(alpha_q),
		.gamma_q(gamma_q),
		.sensory_valid_i(sensory_valid_i),
		.sensory_addr_i(sensory_addr_i),
		.sensory_q_i(sensory_q_i),
		.back_valid_i(back_valid_i),
		.back_addr_i(back_addr_i),
		.back_q_i(back_q_i),
		.clamp_valid_i(clamp_valid_i),
		.clamp_addr_i(clamp_addr_i),
		.clamp_q_i(clamp_q_i),
		.tile_busy_o(tile_busy_o),
		.tile_tick_o(tile_tick_o),
		.active_neuron_o(active_neuron_o),
		.action_q_o(action_q_o),
		.action_valid_o(action_valid_o),
		.debug_read_en_i(1'b1),
		.debug_x_addr_i(sensory_addr_i),
		.debug_back_addr_i(back_addr_i),
		.debug_backvec_addr_i(sensory_addr_i),
		.debug_x_q_o(debug_x_q_o),
		.debug_back_q_o(debug_back_q_o),
		.debug_backvec_q_o(debug_backvec_q_o)
	);
endmodule