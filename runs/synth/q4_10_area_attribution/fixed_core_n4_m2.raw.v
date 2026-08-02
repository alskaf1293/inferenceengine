`default_nettype none
`default_nettype wire
`default_nettype none
`default_nettype wire
`default_nettype none
module neuron_core_q4_10_fixed_n4_m2_linear (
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
	parameter signed [13:0] X_I_INIT_Q = 14'sd0;
	parameter signed [13:0] BIAS_INIT_Q = 14'sd0;
	input wire clk;
	input wire rst_n;
	input wire signed [55:0] theta_preset_q;
	input wire start_tick;
	input wire state_reset_i;
	output wire busy_o;
	output reg done_o;
	input wire signed [13:0] alpha_q;
	input wire signed [13:0] gamma_q;
	input wire x_set_en;
	input wire signed [13:0] x_obs_q;
	input wire signed [55:0] x_vec_q;
	input wire signed [27:0] back_in_q;
	output wire signed [13:0] x_i_q;
	output reg back_vec_valid_o;
	output wire signed [55:0] back_vec_q;
	reg [4:0] st;
	reg start_q;
	reg signed [13:0] x_i;
	reg signed [13:0] mu_acc;
	reg signed [13:0] eps_i;
	reg signed [13:0] m_i;
	reg signed [13:0] back_sum;
	reg signed [13:0] back_eff;
	reg signed [13:0] theta0;
	reg signed [13:0] theta1;
	reg signed [13:0] theta2;
	reg signed [13:0] theta3;
	reg signed [13:0] theta_bias;
	reg signed [13:0] back_vec0;
	reg signed [13:0] back_vec1;
	reg signed [13:0] back_vec2;
	reg signed [13:0] back_vec3;
	wire signed [13:0] x_i_eff;
	assign x_i_eff = (x_set_en ? x_obs_q : x_i);
	assign x_i_q = x_i_eff;
	assign busy_o = st != 5'd0;
	assign back_vec_q[42+:14] = back_vec0;
	assign back_vec_q[28+:14] = back_vec1;
	assign back_vec_q[14+:14] = back_vec2;
	assign back_vec_q[0+:14] = back_vec3;
	wire start_edge = start_tick & ~start_q;
	wire signed [13:0] err_sub_out;
	wire signed [13:0] state_delta_in;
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
	function automatic signed [13:0] q4_10_pkg_q_sub;
		input reg signed [13:0] a;
		input reg signed [13:0] b;
		q4_10_pkg_q_sub = q4_10_pkg_q_sat($signed(a) - $signed(b));
	endfunction
	assign err_sub_out = q4_10_pkg_q_sub(x_i_eff, mu_acc);
	assign state_delta_in = q4_10_pkg_q_sub(back_eff, eps_i);
	reg signed [13:0] mul_a;
	reg signed [13:0] mul_b;
	wire signed [13:0] mul_y;
	localparam signed [13:0] q4_10_pkg_Q_ONE = 14'sd1024;
	localparam signed [13:0] q4_10_pkg_Q_ZERO = 14'sd0;
	always @(*) begin
		if (_sv2v_0)
			;
		mul_a = q4_10_pkg_Q_ZERO;
		mul_b = q4_10_pkg_Q_ZERO;
		(* full_case, parallel_case *)
		case (st)
			5'd1: begin
				mul_a = theta0;
				mul_b = x_vec_q[42+:14];
			end
			5'd2: begin
				mul_a = theta1;
				mul_b = x_vec_q[28+:14];
			end
			5'd3: begin
				mul_a = theta2;
				mul_b = x_vec_q[14+:14];
			end
			5'd4: begin
				mul_a = theta3;
				mul_b = x_vec_q[0+:14];
			end
			5'd5: begin
				mul_a = theta_bias;
				mul_b = q4_10_pkg_Q_ONE;
			end
			5'd6: begin
				mul_a = alpha_q;
				mul_b = err_sub_out;
			end
			5'd9: begin
				mul_a = back_sum;
				mul_b = q4_10_pkg_Q_ONE;
			end
			5'd10: begin
				mul_a = theta0;
				mul_b = eps_i;
			end
			5'd11: begin
				mul_a = theta1;
				mul_b = eps_i;
			end
			5'd12: begin
				mul_a = theta2;
				mul_b = eps_i;
			end
			5'd13: begin
				mul_a = theta3;
				mul_b = eps_i;
			end
			5'd14: begin
				mul_a = m_i;
				mul_b = x_vec_q[42+:14];
			end
			5'd15: begin
				mul_a = m_i;
				mul_b = x_vec_q[28+:14];
			end
			5'd16: begin
				mul_a = m_i;
				mul_b = x_vec_q[14+:14];
			end
			5'd17: begin
				mul_a = m_i;
				mul_b = x_vec_q[0+:14];
			end
			5'd18: begin
				mul_a = m_i;
				mul_b = q4_10_pkg_Q_ONE;
			end
			5'd19: begin
				mul_a = gamma_q;
				mul_b = state_delta_in;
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
	always @(posedge clk)
		if (!rst_n)
			start_q <= 1'b0;
		else
			start_q <= start_tick;
	function automatic signed [13:0] q4_10_pkg_q_add;
		input reg signed [13:0] a;
		input reg signed [13:0] b;
		q4_10_pkg_q_add = q4_10_pkg_q_sat($signed(a) + $signed(b));
	endfunction
	always @(posedge clk) begin
		done_o <= 1'b0;
		back_vec_valid_o <= 1'b0;
		if (!rst_n) begin
			st <= 5'd0;
			x_i <= X_I_INIT_Q;
			mu_acc <= q4_10_pkg_Q_ZERO;
			eps_i <= q4_10_pkg_Q_ZERO;
			m_i <= q4_10_pkg_Q_ZERO;
			back_sum <= q4_10_pkg_Q_ZERO;
			back_eff <= q4_10_pkg_Q_ZERO;
			theta0 <= theta_preset_q[42+:14];
			theta1 <= theta_preset_q[28+:14];
			theta2 <= theta_preset_q[14+:14];
			theta3 <= theta_preset_q[0+:14];
			theta_bias <= BIAS_INIT_Q;
			back_vec0 <= q4_10_pkg_Q_ZERO;
			back_vec1 <= q4_10_pkg_Q_ZERO;
			back_vec2 <= q4_10_pkg_Q_ZERO;
			back_vec3 <= q4_10_pkg_Q_ZERO;
		end
		else if (state_reset_i) begin
			st <= 5'd0;
			x_i <= X_I_INIT_Q;
			mu_acc <= q4_10_pkg_Q_ZERO;
			eps_i <= q4_10_pkg_Q_ZERO;
			m_i <= q4_10_pkg_Q_ZERO;
			back_sum <= q4_10_pkg_Q_ZERO;
			back_eff <= q4_10_pkg_Q_ZERO;
			back_vec0 <= q4_10_pkg_Q_ZERO;
			back_vec1 <= q4_10_pkg_Q_ZERO;
			back_vec2 <= q4_10_pkg_Q_ZERO;
			back_vec3 <= q4_10_pkg_Q_ZERO;
		end
		else
			(* full_case, parallel_case *)
			case (st)
				5'd0:
					if (start_edge) begin
						mu_acc <= q4_10_pkg_Q_ZERO;
						back_sum <= q4_10_pkg_Q_ZERO;
						st <= 5'd1;
					end
				5'd1: begin
					mu_acc <= mul_y;
					st <= 5'd2;
				end
				5'd2: begin
					mu_acc <= q4_10_pkg_q_add(mu_acc, mul_y);
					st <= 5'd3;
				end
				5'd3: begin
					mu_acc <= q4_10_pkg_q_add(mu_acc, mul_y);
					st <= 5'd4;
				end
				5'd4: begin
					mu_acc <= q4_10_pkg_q_add(mu_acc, mul_y);
					st <= 5'd5;
				end
				5'd5: begin
					mu_acc <= q4_10_pkg_q_add(mu_acc, mul_y);
					st <= 5'd6;
				end
				5'd6: begin
					eps_i <= err_sub_out;
					m_i <= mul_y;
					back_sum <= q4_10_pkg_Q_ZERO;
					st <= 5'd7;
				end
				5'd7: begin
					back_sum <= back_in_q[14+:14];
					st <= 5'd8;
				end
				5'd8: begin
					back_sum <= q4_10_pkg_q_add(back_sum, back_in_q[0+:14]);
					st <= 5'd9;
				end
				5'd9: begin
					back_eff <= mul_y;
					st <= 5'd10;
				end
				5'd10: begin
					back_vec0 <= mul_y;
					st <= 5'd11;
				end
				5'd11: begin
					back_vec1 <= mul_y;
					st <= 5'd12;
				end
				5'd12: begin
					back_vec2 <= mul_y;
					st <= 5'd13;
				end
				5'd13: begin
					back_vec3 <= mul_y;
					back_vec_valid_o <= 1'b1;
					st <= 5'd14;
				end
				5'd14: begin
					theta0 <= q4_10_pkg_q_add(theta0, mul_y);
					st <= 5'd15;
				end
				5'd15: begin
					theta1 <= q4_10_pkg_q_add(theta1, mul_y);
					st <= 5'd16;
				end
				5'd16: begin
					theta2 <= q4_10_pkg_q_add(theta2, mul_y);
					st <= 5'd17;
				end
				5'd17: begin
					theta3 <= q4_10_pkg_q_add(theta3, mul_y);
					st <= 5'd18;
				end
				5'd18: begin
					theta_bias <= q4_10_pkg_q_add(theta_bias, mul_y);
					st <= 5'd19;
				end
				5'd19: begin
					if (CLAMP_HARD && x_set_en)
						x_i <= x_obs_q;
					else
						x_i <= q4_10_pkg_q_add(x_i, mul_y);
					done_o <= 1'b1;
					st <= 5'd0;
				end
				default: st <= 5'd0;
			endcase
	end
	initial _sv2v_0 = 0;
endmodule
`default_nettype wire
`default_nettype none
`default_nettype wire
module fixed_core_n4_m2_area_top (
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
	neuron_core_q4_10_fixed_n4_m2_linear dut(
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