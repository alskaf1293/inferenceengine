module pc_serial32_x_lane_slice (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire x_valid_i,
    input wire [1:0] x_index_i,
    input wire [31:0] x_data_i,
    output reg x_valid_o,
    output reg [1:0] x_index_o,
    output reg [31:0] x_data_o
);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_valid_o <= 1'b0;
            x_index_o <= 2'b0;
            x_data_o <= 32'b0;
        end else begin
            x_valid_o <= x_valid_i;
            x_index_o <= x_index_i;
            x_data_o <= x_data_i;
        end
    end
endmodule
