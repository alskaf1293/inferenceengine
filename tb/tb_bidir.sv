module endpoint (
  input  logic        drive,
  input  logic [31:0] send_data,
  inout  wire  [31:0] link,
  output wire  [31:0] received_data
);
  assign link = drive ? send_data : 32'bz;
  assign received_data = link;
endmodule

module tb_bidir;
  logic phase;
  wire [31:0] link;
  wire [31:0] upper_received;
  wire [31:0] lower_received;

  endpoint upper (
    .drive(!phase),
    .send_data(32'h3f800000),
    .link(link),
    .received_data(upper_received)
  );

  endpoint lower (
    .drive(phase),
    .send_data(32'h40000000),
    .link(link),
    .received_data(lower_received)
  );

  initial begin
    phase = 0;
    #1;
    if (lower_received !== 32'h3f800000)
      $fatal(1, "State transfer failed");

    phase = 1;
    #1;
    if (upper_received !== 32'h40000000)
      $fatal(1, "Back transfer failed");

    $display("Both directions passed");
    $finish;
  end
endmodule