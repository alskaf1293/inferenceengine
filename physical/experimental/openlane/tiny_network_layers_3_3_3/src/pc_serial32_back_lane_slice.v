module pc_serial32_back_lane_slice (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire back_valid_i,
    input wire [4:0] back_index_i,
    input wire [31:0] back_data_i,
    output reg back_valid_o,
    output reg [4:0] back_index_o,
    output reg [31:0] back_data_o
);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            back_valid_o <= 1'b0;
            back_index_o <= 5'b0;
            back_data_o <= 32'b0;
        end else begin
            back_valid_o <= back_valid_i;
            back_index_o <= back_index_i;
            back_data_o <= back_data_i;
        end
    end
endmodule
