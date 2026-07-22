// Exploratory workaround for Yosys async-load flops emitted by the current RTL.
// This converts $_ALDFFE_PNP_ into a muxed positive-edge flop so the sky130
// flow can continue. It is not a semantic cleanup; the RTL/reset structure
// should be fixed before treating this macro as production-quality.
module \$_ALDFFE_PNP_ (D, C, L, AD, E, Q);
  input D;
  input C;
  input L;
  input AD;
  input E;
  output Q;

  wire d_next;
  assign d_next = !L ? AD : (E ? D : Q);

  sky130_fd_sc_hd__dfxtp_2 _TECHMAP_DFF (
    .CLK(C),
    .D(d_next),
    .Q(Q)
  );
endmodule
