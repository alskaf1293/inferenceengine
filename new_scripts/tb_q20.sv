`timescale 1ns/1ps

module tb_q20;
    logic clk = 0;
    always #5 clk = ~clk;

endmodule