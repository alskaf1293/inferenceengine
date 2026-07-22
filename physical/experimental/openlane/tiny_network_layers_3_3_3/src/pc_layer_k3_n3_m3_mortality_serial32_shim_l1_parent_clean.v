module pc_layer_k3_n3_m3_mortality_serial32_shim_l1_parent_clean (
    input wire VPWR,
    input wire VGND,
    input wire clk,
    input wire rst_n,
    input wire start_tick,
    input wire state_reset_i,
    input wire x_up_byte_valid_i,
    input wire [1:0] x_up_byte_index_i,
    input wire [1:0] x_up_byte_sel_i,
    input wire [7:0] x_up_byte_data_i,
    input wire back_byte_valid_i,
    input wire [4:0] back_byte_index_i,
    input wire [1:0] back_byte_sel_i,
    input wire [7:0] back_byte_data_i,
    output wire busy_o,
    output wire done_o,
    output reg x_state_byte_valid_o,
    output reg [1:0] x_state_byte_index_o,
    output reg [1:0] x_state_byte_sel_o,
    output reg [7:0] x_state_byte_data_o,
    output reg back_byte_valid_o,
    output reg [4:0] back_byte_index_o,
    output reg [1:0] back_byte_sel_o,
    output reg [7:0] back_byte_data_o
);
    reg x_up_valid_q;
    reg [1:0] x_up_index_q;
    reg [31:0] x_up_data_q;
    reg [1:0] x_up_assem_index;
    reg [31:0] x_up_assem_data;
    reg back_valid_q;
    reg [4:0] back_index_q;
    reg [31:0] back_data_q;
    reg [4:0] back_assem_index;
    reg [31:0] back_assem_data;

    wire x_state_valid_w;
    wire [1:0] x_state_index_w;
    wire [31:0] x_state_data_w;
    wire back_valid_w;
    wire [4:0] back_index_w;
    wire [31:0] back_data_w;

    reg [31:0] x_fifo_data0;
    reg [31:0] x_fifo_data1;
    reg [31:0] x_fifo_data2;
    reg [1:0] x_fifo_index0;
    reg [1:0] x_fifo_index1;
    reg [1:0] x_fifo_index2;
    reg [1:0] x_fifo_count;
    reg x_tx_active;
    reg [1:0] x_tx_index;
    reg [31:0] x_tx_data;
    reg [1:0] x_tx_sel;

    reg [31:0] back_fifo_data0;
    reg [31:0] back_fifo_data1;
    reg [31:0] back_fifo_data2;
    reg [31:0] back_fifo_data3;
    reg [31:0] back_fifo_data4;
    reg [31:0] back_fifo_data5;
    reg [31:0] back_fifo_data6;
    reg [31:0] back_fifo_data7;
    reg [31:0] back_fifo_data8;
    reg [4:0] back_fifo_index0;
    reg [4:0] back_fifo_index1;
    reg [4:0] back_fifo_index2;
    reg [4:0] back_fifo_index3;
    reg [4:0] back_fifo_index4;
    reg [4:0] back_fifo_index5;
    reg [4:0] back_fifo_index6;
    reg [4:0] back_fifo_index7;
    reg [4:0] back_fifo_index8;
    reg [3:0] back_fifo_count;
    reg back_tx_active;
    reg [4:0] back_tx_index;
    reg [31:0] back_tx_data;
    reg [1:0] back_tx_sel;

    function [31:0] with_byte;
        input [31:0] word;
        input [1:0] sel;
        input [7:0] byte_value;
        begin
            with_byte = word;
            case (sel)
                2'd0: with_byte[7:0] = byte_value;
                2'd1: with_byte[15:8] = byte_value;
                2'd2: with_byte[23:16] = byte_value;
                default: with_byte[31:24] = byte_value;
            endcase
        end
    endfunction

    function [7:0] select_byte;
        input [31:0] word;
        input [1:0] sel;
        begin
            case (sel)
                2'd0: select_byte = word[7:0];
                2'd1: select_byte = word[15:8];
                2'd2: select_byte = word[23:16];
                default: select_byte = word[31:24];
            endcase
        end
    endfunction

    task enqueue_x;
        input [1:0] idx;
        input [31:0] data;
        begin
            case (x_fifo_count)
                2'd0: begin x_fifo_index0 <= idx; x_fifo_data0 <= data; end
                2'd1: begin x_fifo_index1 <= idx; x_fifo_data1 <= data; end
                default: begin x_fifo_index2 <= idx; x_fifo_data2 <= data; end
            endcase
            if (x_fifo_count < 2'd3) begin
                x_fifo_count <= x_fifo_count + 2'd1;
            end
        end
    endtask

    task pop_x;
        begin
            x_tx_active <= 1'b1;
            x_tx_index <= x_fifo_index0;
            x_tx_data <= x_fifo_data0;
            x_tx_sel <= 2'b0;
            x_fifo_index0 <= x_fifo_index1;
            x_fifo_index1 <= x_fifo_index2;
            x_fifo_data0 <= x_fifo_data1;
            x_fifo_data1 <= x_fifo_data2;
            x_fifo_count <= x_fifo_count - 2'd1;
        end
    endtask

    task enqueue_back;
        input [4:0] idx;
        input [31:0] data;
        begin
            case (back_fifo_count)
                4'd0: begin back_fifo_index0 <= idx; back_fifo_data0 <= data; end
                4'd1: begin back_fifo_index1 <= idx; back_fifo_data1 <= data; end
                4'd2: begin back_fifo_index2 <= idx; back_fifo_data2 <= data; end
                4'd3: begin back_fifo_index3 <= idx; back_fifo_data3 <= data; end
                4'd4: begin back_fifo_index4 <= idx; back_fifo_data4 <= data; end
                4'd5: begin back_fifo_index5 <= idx; back_fifo_data5 <= data; end
                4'd6: begin back_fifo_index6 <= idx; back_fifo_data6 <= data; end
                4'd7: begin back_fifo_index7 <= idx; back_fifo_data7 <= data; end
                default: begin back_fifo_index8 <= idx; back_fifo_data8 <= data; end
            endcase
            if (back_fifo_count < 4'd9) begin
                back_fifo_count <= back_fifo_count + 4'd1;
            end
        end
    endtask

    task pop_back;
        begin
            back_tx_active <= 1'b1;
            back_tx_index <= back_fifo_index0;
            back_tx_data <= back_fifo_data0;
            back_tx_sel <= 2'b0;
            back_fifo_index0 <= back_fifo_index1;
            back_fifo_index1 <= back_fifo_index2;
            back_fifo_index2 <= back_fifo_index3;
            back_fifo_index3 <= back_fifo_index4;
            back_fifo_index4 <= back_fifo_index5;
            back_fifo_index5 <= back_fifo_index6;
            back_fifo_index6 <= back_fifo_index7;
            back_fifo_index7 <= back_fifo_index8;
            back_fifo_data0 <= back_fifo_data1;
            back_fifo_data1 <= back_fifo_data2;
            back_fifo_data2 <= back_fifo_data3;
            back_fifo_data3 <= back_fifo_data4;
            back_fifo_data4 <= back_fifo_data5;
            back_fifo_data5 <= back_fifo_data6;
            back_fifo_data6 <= back_fifo_data7;
            back_fifo_data7 <= back_fifo_data8;
            back_fifo_count <= back_fifo_count - 4'd1;
        end
    endtask

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_up_valid_q <= 1'b0;
            x_up_index_q <= 2'b0;
            x_up_data_q <= 32'b0;
            x_up_assem_index <= 2'b0;
            x_up_assem_data <= 32'b0;
            back_valid_q <= 1'b0;
            back_index_q <= 5'b0;
            back_data_q <= 32'b0;
            back_assem_index <= 5'b0;
            back_assem_data <= 32'b0;
        end else begin
            x_up_valid_q <= 1'b0;
            back_valid_q <= 1'b0;
            if (x_up_byte_valid_i && x_up_byte_index_i < 2'd3) begin
                if (x_up_byte_sel_i == 2'd0) begin
                    x_up_assem_index <= x_up_byte_index_i;
                    x_up_assem_data <= with_byte(32'b0, x_up_byte_sel_i, x_up_byte_data_i);
                end else begin
                    x_up_assem_data <= with_byte(x_up_assem_data, x_up_byte_sel_i, x_up_byte_data_i);
                end
                if (x_up_byte_sel_i == 2'd3) begin
                    x_up_valid_q <= 1'b1;
                    x_up_index_q <= x_up_assem_index;
                    x_up_data_q <= with_byte(x_up_assem_data, x_up_byte_sel_i, x_up_byte_data_i);
                end
            end
            if (back_byte_valid_i && back_byte_index_i < 5'd9) begin
                if (back_byte_sel_i == 2'd0) begin
                    back_assem_index <= back_byte_index_i;
                    back_assem_data <= with_byte(32'b0, back_byte_sel_i, back_byte_data_i);
                end else begin
                    back_assem_data <= with_byte(back_assem_data, back_byte_sel_i, back_byte_data_i);
                end
                if (back_byte_sel_i == 2'd3) begin
                    back_valid_q <= 1'b1;
                    back_index_q <= back_assem_index;
                    back_data_q <= with_byte(back_assem_data, back_byte_sel_i, back_byte_data_i);
                end
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_fifo_count <= 2'b0;
            x_tx_active <= 1'b0;
            x_tx_index <= 2'b0;
            x_tx_data <= 32'b0;
            x_tx_sel <= 2'b0;
            x_state_byte_valid_o <= 1'b0;
            x_state_byte_index_o <= 2'b0;
            x_state_byte_sel_o <= 2'b0;
            x_state_byte_data_o <= 8'b0;
        end else begin
            x_state_byte_valid_o <= 1'b0;
            if (x_state_valid_w && x_state_index_w < 2'd3) begin
                enqueue_x(x_state_index_w, x_state_data_w);
            end
            if (x_tx_active) begin
                x_state_byte_valid_o <= 1'b1;
                x_state_byte_index_o <= x_tx_index;
                x_state_byte_sel_o <= x_tx_sel;
                x_state_byte_data_o <= select_byte(x_tx_data, x_tx_sel);
                if (x_tx_sel == 2'd3) begin
                    x_tx_active <= 1'b0;
                    x_tx_sel <= 2'b0;
                end else begin
                    x_tx_sel <= x_tx_sel + 2'd1;
                end
            end else if (!x_state_valid_w && x_fifo_count != 2'd0) begin
                pop_x();
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            back_fifo_count <= 4'b0;
            back_tx_active <= 1'b0;
            back_tx_index <= 5'b0;
            back_tx_data <= 32'b0;
            back_tx_sel <= 2'b0;
            back_byte_valid_o <= 1'b0;
            back_byte_index_o <= 5'b0;
            back_byte_sel_o <= 2'b0;
            back_byte_data_o <= 8'b0;
        end else begin
            back_byte_valid_o <= 1'b0;
            if (back_valid_w && back_index_w < 5'd9) begin
                enqueue_back(back_index_w, back_data_w);
            end
            if (back_tx_active) begin
                back_byte_valid_o <= 1'b1;
                back_byte_index_o <= back_tx_index;
                back_byte_sel_o <= back_tx_sel;
                back_byte_data_o <= select_byte(back_tx_data, back_tx_sel);
                if (back_tx_sel == 2'd3) begin
                    back_tx_active <= 1'b0;
                    back_tx_sel <= 2'b0;
                end else begin
                    back_tx_sel <= back_tx_sel + 2'd1;
                end
            end else if (!back_valid_w && back_fifo_count != 4'd0) begin
                pop_back();
            end
        end
    end

    pc_layer_k3_n3_m3_mortality_serial32_shim_l1 u_shim (
        .VPWR(VPWR),
        .VGND(VGND),
        .clk(clk),
        .rst_n(rst_n),
        .start_tick(start_tick),
        .state_reset_i(state_reset_i),
        .x_up_valid_i(x_up_valid_q),
        .x_up_index_i(x_up_index_q),
        .x_up_data_i(x_up_data_q),
        .back_valid_i(back_valid_q),
        .back_index_i(back_index_q),
        .back_data_i(back_data_q),
        .busy_o(busy_o),
        .done_o(done_o),
        .x_state_valid_o(x_state_valid_w),
        .x_state_index_o(x_state_index_w),
        .x_state_data_o(x_state_data_w),
        .back_valid_o(back_valid_w),
        .back_index_o(back_index_w),
        .back_data_o(back_data_w)
    );
endmodule
