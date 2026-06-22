module reverse (
	in,
	out
);
	parameter width = 1;
	input [width - 1:0] in;
	output wire [width - 1:0] out;
	genvar _gv_ix_1;
	generate
		for (_gv_ix_1 = 0; _gv_ix_1 < width; _gv_ix_1 = _gv_ix_1 + 1) begin : Bit
			localparam ix = _gv_ix_1;
			assign out[ix] = in[(width - 1) - ix];
		end
	endgenerate
endmodule
module lowMaskHiLo (
	in,
	out
);
	parameter inWidth = 1;
	parameter topBound = 1;
	parameter bottomBound = 0;
	input [inWidth - 1:0] in;
	output wire [(topBound - bottomBound) - 1:0] out;
	localparam numInVals = 1 << inWidth;
	wire signed [numInVals:0] c;
	assign c[numInVals] = 1;
	assign c[numInVals - 1:0] = 0;
	wire [(topBound - bottomBound) - 1:0] reverseOut = (c >>> in) >> (numInVals - topBound);
	reverse #(.width(topBound - bottomBound)) reverse(
		.in(reverseOut),
		.out(out)
	);
endmodule
module lowMaskLoHi (
	in,
	out
);
	parameter inWidth = 1;
	parameter topBound = 0;
	parameter bottomBound = 1;
	input [inWidth - 1:0] in;
	output wire [(bottomBound - topBound) - 1:0] out;
	localparam numInVals = 1 << inWidth;
	wire signed [numInVals:0] c;
	assign c[numInVals] = 1;
	assign c[numInVals - 1:0] = 0;
	wire [(bottomBound - topBound) - 1:0] reverseOut = (c >>> ~in) >> (topBound + 1);
	reverse #(.width(bottomBound - topBound)) reverse(
		.in(reverseOut),
		.out(out)
	);
endmodule
module countLeadingZeros (
	in,
	count
);
	parameter inWidth = 1;
	parameter countWidth = 1;
	input [inWidth - 1:0] in;
	output wire [countWidth - 1:0] count;
	wire [inWidth - 1:0] reverseIn;
	reverse #(.width(inWidth)) reverse_in(
		.in(in),
		.out(reverseIn)
	);
	wire [inWidth:0] oneLeastReverseIn = {1'b1, reverseIn} & ({1'b0, ~reverseIn} + 1);
	genvar _gv_ix_2;
	generate
		for (_gv_ix_2 = 0; _gv_ix_2 <= inWidth; _gv_ix_2 = _gv_ix_2 + 1) begin : Bit
			localparam ix = _gv_ix_2;
			wire [countWidth - 1:0] countSoFar;
			if (ix == 0) begin : genblk1
				assign countSoFar = 0;
			end
			else begin : genblk1
				assign countSoFar = Bit[ix - 1].countSoFar | (oneLeastReverseIn[ix] ? ix : 0);
				if (ix == inWidth) begin : genblk1
					assign count = countSoFar;
				end
			end
		end
	endgenerate
endmodule
module compressBy2 (
	in,
	out
);
	parameter inWidth = 1;
	input [inWidth - 1:0] in;
	output wire [(inWidth - 1) / 2:0] out;
	localparam maxBitNumReduced = (inWidth - 1) / 2;
	genvar _gv_ix_3;
	generate
		for (_gv_ix_3 = 0; _gv_ix_3 < maxBitNumReduced; _gv_ix_3 = _gv_ix_3 + 1) begin : Bit
			localparam ix = _gv_ix_3;
			assign out[ix] = |in[(ix * 2) + 1:ix * 2];
		end
	endgenerate
	assign out[maxBitNumReduced] = |in[inWidth - 1:maxBitNumReduced * 2];
endmodule
module compressBy4 (
	in,
	out
);
	parameter inWidth = 1;
	input [inWidth - 1:0] in;
	output wire [(inWidth - 1) / 4:0] out;
	localparam maxBitNumReduced = (inWidth - 1) / 4;
	genvar _gv_ix_4;
	generate
		for (_gv_ix_4 = 0; _gv_ix_4 < maxBitNumReduced; _gv_ix_4 = _gv_ix_4 + 1) begin : Bit
			localparam ix = _gv_ix_4;
			assign out[ix] = |in[(ix * 4) + 3:ix * 4];
		end
	endgenerate
	assign out[maxBitNumReduced] = |in[inWidth - 1:maxBitNumReduced * 4];
endmodule
module recFNToRawFN (
	in,
	isNaN,
	isInf,
	isZero,
	sign,
	sExp,
	sig
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	input [expWidth + sigWidth:0] in;
	output wire isNaN;
	output wire isInf;
	output wire isZero;
	output wire sign;
	output wire signed [expWidth + 1:0] sExp;
	output wire [sigWidth:0] sig;
	wire [expWidth:0] exp;
	wire [sigWidth - 2:0] fract;
	assign {sign, exp, fract} = in;
	wire isSpecial = (exp >> (expWidth - 1)) == 'b11;
	assign isNaN = isSpecial && exp[expWidth - 2];
	assign isInf = isSpecial && !exp[expWidth - 2];
	assign isZero = (exp >> (expWidth - 2)) == 'b0;
	assign sExp = exp;
	assign sig = {1'b0, !isZero, fract};
endmodule
module roundAnyRawFNToRecFN (
	control,
	invalidExc,
	infiniteExc,
	in_isNaN,
	in_isInf,
	in_isZero,
	in_sign,
	in_sExp,
	in_sig,
	roundingMode,
	out,
	exceptionFlags
);
	parameter inExpWidth = 3;
	parameter inSigWidth = 3;
	parameter outExpWidth = 3;
	parameter outSigWidth = 3;
	parameter options = 0;
	input [0:0] control;
	input invalidExc;
	input infiniteExc;
	input in_isNaN;
	input in_isInf;
	input in_isZero;
	input in_sign;
	input signed [inExpWidth + 1:0] in_sExp;
	input [inSigWidth:0] in_sig;
	input [2:0] roundingMode;
	output wire [outExpWidth + outSigWidth:0] out;
	output wire [4:0] exceptionFlags;
	localparam sigMSBitAlwaysZero = (options & 1) != 0;
	localparam effectiveInSigWidth = (sigMSBitAlwaysZero ? inSigWidth : inSigWidth + 1);
	localparam neverUnderflows = ((options & 6) != 0) || (inExpWidth < outExpWidth);
	localparam neverOverflows = ((options & 8) != 0) || (inExpWidth < outExpWidth);
	localparam adjustedExpWidth = (inExpWidth < outExpWidth ? outExpWidth + 1 : (inExpWidth == outExpWidth ? inExpWidth + 2 : inExpWidth + 3));
	localparam outNaNExp = 7 << (outExpWidth - 2);
	localparam outInfExp = 6 << (outExpWidth - 2);
	localparam outMaxFiniteExp = outInfExp - 1;
	localparam outMinNormExp = (1 << (outExpWidth - 1)) + 2;
	localparam outMinNonzeroExp = (outMinNormExp - outSigWidth) + 1;
	wire roundingMode_near_even = roundingMode == 3'b000;
	wire roundingMode_minMag = roundingMode == 3'b001;
	wire roundingMode_min = roundingMode == 3'b010;
	wire roundingMode_max = roundingMode == 3'b011;
	wire roundingMode_near_maxMag = roundingMode == 3'b100;
	wire roundingMode_odd = roundingMode == 3'b110;
	wire roundMagUp = (roundingMode_min && in_sign) || (roundingMode_max && !in_sign);
	wire isNaNOut = invalidExc || (!infiniteExc && in_isNaN);
	wire propagateNaNPayload = isNaNOut;
	wire signed [adjustedExpWidth - 1:0] sAdjustedExp = in_sExp + ((1 << outExpWidth) - (1 << inExpWidth));
	wire [outSigWidth + 2:0] adjustedSig;
	generate
		if (inSigWidth <= (outSigWidth + 2)) begin : genblk1
			assign adjustedSig = in_sig << ((outSigWidth - inSigWidth) + 2);
		end
		else begin : genblk1
			assign adjustedSig = {in_sig[inSigWidth:(inSigWidth - outSigWidth) - 1], |in_sig[(inSigWidth - outSigWidth) - 2:0]};
		end
	endgenerate
	wire doShiftSigDown1 = (sigMSBitAlwaysZero ? 0 : adjustedSig[outSigWidth + 2]);
	wire [outExpWidth:0] common_expOut;
	wire [outSigWidth - 2:0] common_fractOut;
	wire common_overflow;
	wire common_totalUnderflow;
	wire common_underflow;
	wire common_inexact;
	generate
		if ((neverOverflows && neverUnderflows) && (effectiveInSigWidth <= outSigWidth)) begin : genblk2
			assign common_expOut = sAdjustedExp + doShiftSigDown1;
			assign common_fractOut = (doShiftSigDown1 ? adjustedSig >> 3 : adjustedSig >> 2);
			assign common_overflow = 0;
			assign common_totalUnderflow = 0;
			assign common_underflow = 0;
			assign common_inexact = 0;
		end
		else begin : genblk2
			wire [outSigWidth + 2:0] roundMask;
			if (neverUnderflows) begin : genblk1
				assign roundMask = {doShiftSigDown1, 2'b11};
			end
			else begin : genblk1
				wire [outSigWidth:0] roundMask_main;
				lowMaskLoHi #(
					.inWidth(outExpWidth + 1),
					.topBound((outMinNormExp - outSigWidth) - 1),
					.bottomBound(outMinNormExp)
				) lowMask_roundMask(
					.in(sAdjustedExp[outExpWidth:0] | (propagateNaNPayload ? 1'b1 << outExpWidth : 1'b0)),
					.out(roundMask_main)
				);
				assign roundMask = {roundMask_main | doShiftSigDown1, 2'b11};
			end
			wire [outSigWidth + 2:0] shiftedRoundMask = roundMask >> 1;
			wire [outSigWidth + 2:0] roundPosMask = ~shiftedRoundMask & roundMask;
			wire roundPosBit = |(adjustedSig[outSigWidth + 2:3] & roundPosMask[outSigWidth + 2:3]) || (|(adjustedSig[2:0] & roundPosMask[2:0]) && !propagateNaNPayload);
			wire anyRoundExtra = |(adjustedSig[outSigWidth + 2:3] & shiftedRoundMask[outSigWidth + 2:3]) || (|(adjustedSig[2:0] & shiftedRoundMask[2:0]) && !propagateNaNPayload);
			wire anyRound = roundPosBit || anyRoundExtra;
			wire roundIncr = ((roundingMode_near_even || roundingMode_near_maxMag) && roundPosBit) || (roundMagUp && anyRound);
			wire [outSigWidth + 1:0] roundedSig = (roundIncr ? (((adjustedSig | roundMask) >> 2) + 1) & ~((roundingMode_near_even && roundPosBit) && !anyRoundExtra ? roundMask >> 1 : 0) : ((adjustedSig & ~roundMask) >> 2) | (roundingMode_odd && anyRound ? roundPosMask >> 1 : 0));
			wire signed [adjustedExpWidth:0] sExtAdjustedExp = sAdjustedExp;
			wire signed [adjustedExpWidth:0] sRoundedExp = sExtAdjustedExp + (roundedSig >> outSigWidth);
			assign common_expOut = sRoundedExp;
			assign common_fractOut = (doShiftSigDown1 ? roundedSig >> 1 : roundedSig);
			assign common_overflow = (neverOverflows ? 0 : (sRoundedExp >>> (outExpWidth - 1)) >= 3);
			assign common_totalUnderflow = (neverUnderflows ? 0 : sRoundedExp < outMinNonzeroExp);
			wire unboundedRange_roundPosBit = (doShiftSigDown1 ? adjustedSig[2] : adjustedSig[1]);
			wire unboundedRange_anyRound = (doShiftSigDown1 && adjustedSig[2]) || |adjustedSig[1:0];
			wire unboundedRange_roundIncr = ((roundingMode_near_even || roundingMode_near_maxMag) && unboundedRange_roundPosBit) || (roundMagUp && unboundedRange_anyRound);
			wire roundCarry = (doShiftSigDown1 ? roundedSig[outSigWidth + 1] : roundedSig[outSigWidth]);
			assign common_underflow = (neverUnderflows ? 0 : common_totalUnderflow || (((anyRound && ((sAdjustedExp >>> outExpWidth) <= 0)) && (doShiftSigDown1 ? roundMask[3] : roundMask[2])) && !((((((control & 1'b1) != 0) && !(doShiftSigDown1 ? roundMask[4] : roundMask[3])) && roundCarry) && roundPosBit) && unboundedRange_roundIncr)));
			assign common_inexact = common_totalUnderflow || anyRound;
		end
	endgenerate
	wire notNaN_isSpecialInfOut = infiniteExc || in_isInf;
	wire commonCase = (!isNaNOut && !notNaN_isSpecialInfOut) && !in_isZero;
	wire overflow = commonCase && common_overflow;
	wire underflow = commonCase && common_underflow;
	wire inexact = overflow || (commonCase && common_inexact);
	wire overflow_roundMagUp = (roundingMode_near_even || roundingMode_near_maxMag) || roundMagUp;
	wire pegMinNonzeroMagOut = (commonCase && common_totalUnderflow) && (roundMagUp || roundingMode_odd);
	wire pegMaxFiniteMagOut = overflow && !overflow_roundMagUp;
	wire notNaN_isInfOut = notNaN_isSpecialInfOut || (overflow && overflow_roundMagUp);
	wire signOut = in_sign;
	wire [outExpWidth:0] expOut = (((((((common_expOut & ~(in_isZero || common_totalUnderflow ? 7 << (outExpWidth - 2) : 0)) & ~(pegMinNonzeroMagOut ? ~outMinNonzeroExp : 0)) & ~(pegMaxFiniteMagOut ? 1 << (outExpWidth - 1) : 0)) & ~(notNaN_isInfOut ? 1 << (outExpWidth - 2) : 0)) | (pegMinNonzeroMagOut ? outMinNonzeroExp : 0)) | (pegMaxFiniteMagOut ? outMaxFiniteExp : 0)) | (notNaN_isInfOut ? outInfExp : 0)) | (isNaNOut ? outNaNExp : 0);
	wire [outSigWidth - 2:0] fractOut = {isNaNOut || ((!in_isZero && !common_totalUnderflow) && common_fractOut[outSigWidth - 2]), (isNaNOut || (!in_isZero && !common_totalUnderflow) ? common_fractOut[outSigWidth - 3:0] : 1'b0)} | {outSigWidth - 1 {pegMaxFiniteMagOut}};
	assign out = {signOut, expOut, fractOut};
	assign exceptionFlags = {invalidExc, infiniteExc, overflow, underflow, inexact};
endmodule
module roundRawFNToRecFN (
	control,
	invalidExc,
	infiniteExc,
	in_isNaN,
	in_isInf,
	in_isZero,
	in_sign,
	in_sExp,
	in_sig,
	roundingMode,
	out,
	exceptionFlags
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	parameter options = 0;
	input [0:0] control;
	input invalidExc;
	input infiniteExc;
	input in_isNaN;
	input in_isInf;
	input in_isZero;
	input in_sign;
	input signed [expWidth + 1:0] in_sExp;
	input [sigWidth + 2:0] in_sig;
	input [2:0] roundingMode;
	output wire [expWidth + sigWidth:0] out;
	output wire [4:0] exceptionFlags;
	roundAnyRawFNToRecFN #(
		.inExpWidth(expWidth),
		.inSigWidth(sigWidth + 2),
		.outExpWidth(expWidth),
		.outSigWidth(sigWidth),
		.options(options)
	) roundAnyRawFNToRecFN(
		.control(control),
		.invalidExc(invalidExc),
		.infiniteExc(infiniteExc),
		.in_isNaN(in_isNaN),
		.in_isInf(in_isInf),
		.in_isZero(in_isZero),
		.in_sign(in_sign),
		.in_sExp(in_sExp),
		.in_sig(in_sig),
		.roundingMode(roundingMode),
		.out(out),
		.exceptionFlags(exceptionFlags)
	);
endmodule
module addRecFNToRaw (
	control,
	subOp,
	a,
	b,
	roundingMode,
	invalidExc,
	out_isNaN,
	out_isInf,
	out_isZero,
	out_sign,
	out_sExp,
	out_sig
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	input [0:0] control;
	input subOp;
	input [expWidth + sigWidth:0] a;
	input [expWidth + sigWidth:0] b;
	input [2:0] roundingMode;
	output wire invalidExc;
	output wire out_isNaN;
	output wire out_isInf;
	output wire out_isZero;
	output wire out_sign;
	output wire signed [expWidth + 1:0] out_sExp;
	output wire [sigWidth + 2:0] out_sig;
	function integer clog2;
		input integer a;
		begin
			a = a - 1;
			for (clog2 = 0; a > 0; clog2 = clog2 + 1)
				a = a >> 1;
		end
	endfunction
	localparam alignDistWidth = clog2(sigWidth);
	wire isNaNA;
	wire isInfA;
	wire isZeroA;
	wire signA;
	wire signed [expWidth + 1:0] sExpA;
	wire [sigWidth:0] sigA;
	recFNToRawFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) recFNToRawFN_a(
		.in(a),
		.isNaN(isNaNA),
		.isInf(isInfA),
		.isZero(isZeroA),
		.sign(signA),
		.sExp(sExpA),
		.sig(sigA)
	);
	wire isSigNaNA;
	isSigNaNRecFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) isSigNaN_a(
		.in(a),
		.isSigNaN(isSigNaNA)
	);
	wire isNaNB;
	wire isInfB;
	wire isZeroB;
	wire signB;
	wire signed [expWidth + 1:0] sExpB;
	wire [sigWidth:0] sigB;
	recFNToRawFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) recFNToRawFN_b(
		.in(b),
		.isNaN(isNaNB),
		.isInf(isInfB),
		.isZero(isZeroB),
		.sign(signB),
		.sExp(sExpB),
		.sig(sigB)
	);
	wire effSignB = (subOp ? !signB : signB);
	wire isSigNaNB;
	isSigNaNRecFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) isSigNaN_b(
		.in(b),
		.isSigNaN(isSigNaNB)
	);
	wire eqSigns = signA == effSignB;
	wire notEqSigns_signZero = (roundingMode == 3'b010 ? 1 : 0);
	wire signed [expWidth + 1:0] sDiffExps = sExpA - sExpB;
	wire [alignDistWidth - 1:0] modNatAlignDist = (sDiffExps < 0 ? sExpB - sExpA : sDiffExps);
	wire isMaxAlign = ((sDiffExps >>> alignDistWidth) != 0) && (((sDiffExps >>> alignDistWidth) != -1) || (sDiffExps[alignDistWidth - 1:0] == 0));
	wire [alignDistWidth - 1:0] alignDist = (isMaxAlign ? (1 << alignDistWidth) - 1 : modNatAlignDist);
	wire closeSubMags = (!eqSigns && !isMaxAlign) && (modNatAlignDist <= 1);
	wire signed [sigWidth + 2:0] close_alignedSigA = (((0 <= sDiffExps) && sDiffExps[0] ? sigA << 2 : 0) | ((0 <= sDiffExps) && !sDiffExps[0] ? sigA << 1 : 0)) | (sDiffExps < 0 ? sigA : 0);
	wire signed [sigWidth + 2:0] close_sSigSum = close_alignedSigA - (sigB << 1);
	wire [sigWidth + 1:0] close_sigSum = (close_sSigSum < 0 ? -close_sSigSum : close_sSigSum);
	wire [(sigWidth + 1) + (sigWidth & 1):0] close_adjustedSigSum = close_sigSum << (sigWidth & 1);
	wire [(sigWidth + 1) / 2:0] close_reduced2SigSum;
	compressBy2 #(.inWidth((sigWidth + 2) + (sigWidth & 1))) compressBy2_close_sigSum(
		.in(close_adjustedSigSum),
		.out(close_reduced2SigSum)
	);
	wire [alignDistWidth - 1:0] close_normDistReduced2;
	countLeadingZeros #(
		.inWidth((sigWidth + 3) / 2),
		.countWidth(alignDistWidth)
	) countLeadingZeros_close(
		.in(close_reduced2SigSum),
		.count(close_normDistReduced2)
	);
	wire [alignDistWidth - 1:0] close_nearNormDist = close_normDistReduced2 << 1;
	wire [sigWidth + 2:0] close_sigOut = (close_sigSum << close_nearNormDist) << 1;
	wire close_totalCancellation = !(|close_sigOut[sigWidth + 2:sigWidth + 1]);
	wire close_notTotalCancellation_signOut = signA ^ (close_sSigSum < 0);
	wire far_signOut = (sDiffExps < 0 ? effSignB : signA);
	wire [sigWidth - 1:0] far_sigLarger = (sDiffExps < 0 ? sigB : sigA);
	wire [sigWidth - 1:0] far_sigSmaller = (sDiffExps < 0 ? sigA : sigB);
	wire [sigWidth + 4:0] far_mainAlignedSigSmaller = {far_sigSmaller, 5'b00000} >> alignDist;
	wire [(sigWidth + 1) / 4:0] far_reduced4SigSmaller;
	compressBy4 #(.inWidth(sigWidth + 2)) compressBy4_far_sigSmaller(
		.in({far_sigSmaller, 2'b00}),
		.out(far_reduced4SigSmaller)
	);
	wire [(sigWidth + 1) / 4:0] far_roundExtraMask;
	lowMaskHiLo #(
		.inWidth(alignDistWidth - 2),
		.topBound((sigWidth + 5) / 4),
		.bottomBound(0)
	) lowMask_far_roundExtraMask(
		.in(alignDist[alignDistWidth - 1:2]),
		.out(far_roundExtraMask)
	);
	wire [sigWidth + 2:0] far_alignedSigSmaller = {far_mainAlignedSigSmaller >> 3, |far_mainAlignedSigSmaller[2:0] || |(far_reduced4SigSmaller & far_roundExtraMask)};
	wire far_subMags = !eqSigns;
	wire [sigWidth + 3:0] far_negAlignedSigSmaller = (far_subMags ? {1'b1, ~far_alignedSigSmaller} : {1'b0, far_alignedSigSmaller});
	wire [sigWidth + 3:0] far_sigSum = ((far_sigLarger << 3) + far_negAlignedSigSmaller) + far_subMags;
	wire [sigWidth + 2:0] far_sigOut = (far_subMags ? far_sigSum : (far_sigSum >> 1) | far_sigSum[0]);
	wire notSigNaN_invalidExc = (isInfA && isInfB) && !eqSigns;
	wire notNaN_isInfOut = isInfA || isInfB;
	wire addZeros = isZeroA && isZeroB;
	wire notNaN_specialCase = notNaN_isInfOut || addZeros;
	wire notNaN_isZeroOut = addZeros || ((!notNaN_isInfOut && closeSubMags) && close_totalCancellation);
	wire notNaN_signOut = (((((eqSigns && signA) || (isInfA && signA)) || (isInfB && effSignB)) || ((notNaN_isZeroOut && !eqSigns) && notEqSigns_signZero)) || (((!notNaN_specialCase && closeSubMags) && !close_totalCancellation) && close_notTotalCancellation_signOut)) || ((!notNaN_specialCase && !closeSubMags) && far_signOut);
	wire signed [expWidth + 1:0] common_sExpOut = (closeSubMags || (sDiffExps < 0) ? sExpB : sExpA) - (closeSubMags ? close_nearNormDist : far_subMags);
	wire [sigWidth + 2:0] common_sigOut = (closeSubMags ? close_sigOut : far_sigOut);
	assign invalidExc = (isSigNaNA || isSigNaNB) || notSigNaN_invalidExc;
	assign out_isInf = notNaN_isInfOut;
	assign out_isZero = notNaN_isZeroOut;
	assign out_sExp = common_sExpOut;
	assign out_isNaN = (isNaNA || isNaNB) || notSigNaN_invalidExc;
	wire signNaN;
	wire [sigWidth - 2:0] fractNaN;
	propagateFloatNaN_add #(.sigWidth(sigWidth)) propagateNaN(
		.control(control),
		.subOp(subOp),
		.isNaNA(isNaNA),
		.signA(signA),
		.fractA(sigA[sigWidth - 2:0]),
		.isNaNB(isNaNB),
		.signB(signB),
		.fractB(sigB[sigWidth - 2:0]),
		.signNaN(signNaN),
		.fractNaN(fractNaN)
	);
	assign out_sign = (out_isNaN ? signNaN : notNaN_signOut);
	assign out_sig = (out_isNaN ? {1'b1, fractNaN, 2'b00} : common_sigOut);
endmodule
module addRecFN (
	control,
	subOp,
	a,
	b,
	roundingMode,
	out,
	exceptionFlags
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	input [0:0] control;
	input subOp;
	input [expWidth + sigWidth:0] a;
	input [expWidth + sigWidth:0] b;
	input [2:0] roundingMode;
	output wire [expWidth + sigWidth:0] out;
	output wire [4:0] exceptionFlags;
	wire invalidExc;
	wire out_isNaN;
	wire out_isInf;
	wire out_isZero;
	wire out_sign;
	wire signed [expWidth + 1:0] out_sExp;
	wire [sigWidth + 2:0] out_sig;
	addRecFNToRaw #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) addRecFNToRaw(
		.control(control),
		.subOp(subOp),
		.a(a),
		.b(b),
		.roundingMode(roundingMode),
		.invalidExc(invalidExc),
		.out_isNaN(out_isNaN),
		.out_isInf(out_isInf),
		.out_isZero(out_isZero),
		.out_sign(out_sign),
		.out_sExp(out_sExp),
		.out_sig(out_sig)
	);
	roundRawFNToRecFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth),
		.options(2)
	) roundRawOut(
		.control(control),
		.invalidExc(invalidExc),
		.infiniteExc(1'b0),
		.in_isNaN(out_isNaN),
		.in_isInf(out_isInf),
		.in_isZero(out_isZero),
		.in_sign(out_sign),
		.in_sExp(out_sExp),
		.in_sig(out_sig),
		.roundingMode(roundingMode),
		.out(out),
		.exceptionFlags(exceptionFlags)
	);
endmodule
module compareRecFN (
	a,
	b,
	signaling,
	lt,
	eq,
	gt,
	unordered,
	exceptionFlags
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	input [expWidth + sigWidth:0] a;
	input [expWidth + sigWidth:0] b;
	input signaling;
	output wire lt;
	output wire eq;
	output wire gt;
	output wire unordered;
	output wire [4:0] exceptionFlags;
	wire isNaNA;
	wire isInfA;
	wire isZeroA;
	wire signA;
	wire signed [expWidth + 1:0] sExpA;
	wire [sigWidth:0] sigA;
	recFNToRawFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) recFNToRawFN_a(
		.in(a),
		.isNaN(isNaNA),
		.isInf(isInfA),
		.isZero(isZeroA),
		.sign(signA),
		.sExp(sExpA),
		.sig(sigA)
	);
	wire isSigNaNA;
	isSigNaNRecFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) isSigNaN_a(
		.in(a),
		.isSigNaN(isSigNaNA)
	);
	wire isNaNB;
	wire isInfB;
	wire isZeroB;
	wire signB;
	wire signed [expWidth + 1:0] sExpB;
	wire [sigWidth:0] sigB;
	recFNToRawFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) recFNToRawFN_b(
		.in(b),
		.isNaN(isNaNB),
		.isInf(isInfB),
		.isZero(isZeroB),
		.sign(signB),
		.sExp(sExpB),
		.sig(sigB)
	);
	wire isSigNaNB;
	isSigNaNRecFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) isSigNaN_b(
		.in(b),
		.isSigNaN(isSigNaNB)
	);
	wire ordered = !isNaNA && !isNaNB;
	wire bothInfs = isInfA && isInfB;
	wire bothZeros = isZeroA && isZeroB;
	wire eqExps = sExpA == sExpB;
	wire common_ltMags = (sExpA < sExpB) || (eqExps && (sigA < sigB));
	wire common_eqMags = eqExps && (sigA == sigB);
	wire ordered_lt = !bothZeros && ((signA && !signB) || (!bothInfs && (((signA && !common_ltMags) && !common_eqMags) || (!signB && common_ltMags))));
	wire ordered_eq = bothZeros || ((signA == signB) && (bothInfs || common_eqMags));
	wire invalid = (isSigNaNA || isSigNaNB) || (signaling && !ordered);
	assign lt = ordered && ordered_lt;
	assign eq = ordered && ordered_eq;
	assign gt = (ordered && !ordered_lt) && !ordered_eq;
	assign unordered = !ordered;
	assign exceptionFlags = {invalid, 4'b0000};
endmodule
module fNToRecFN (
	in,
	out
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	input [(expWidth + sigWidth) - 1:0] in;
	output wire [expWidth + sigWidth:0] out;
	function integer clog2;
		input integer a;
		begin
			a = a - 1;
			for (clog2 = 0; a > 0; clog2 = clog2 + 1)
				a = a >> 1;
		end
	endfunction
	localparam normDistWidth = clog2(sigWidth);
	wire sign;
	wire [expWidth - 1:0] expIn;
	wire [sigWidth - 2:0] fractIn;
	assign {sign, expIn, fractIn} = in;
	wire isZeroExpIn = expIn == 0;
	wire isZeroFractIn = fractIn == 0;
	wire [normDistWidth - 1:0] normDist;
	countLeadingZeros #(
		.inWidth(sigWidth - 1),
		.countWidth(normDistWidth)
	) countLeadingZeros(
		.in(fractIn),
		.count(normDist)
	);
	wire [sigWidth - 2:0] subnormFract = (fractIn << normDist) << 1;
	wire [expWidth:0] adjustedExp = (isZeroExpIn ? normDist ^ ((1 << (expWidth + 1)) - 1) : expIn) + ((1 << (expWidth - 1)) | (isZeroExpIn ? 2 : 1));
	wire isZero = isZeroExpIn && isZeroFractIn;
	wire isSpecial = adjustedExp[expWidth:expWidth - 1] == 'b11;
	wire [expWidth:0] exp;
	assign exp[expWidth:expWidth - 2] = (isSpecial ? {2'b11, !isZeroFractIn} : (isZero ? 3'b000 : adjustedExp[expWidth:expWidth - 2]));
	assign exp[expWidth - 3:0] = adjustedExp;
	assign out = {sign, exp, (isZeroExpIn ? subnormFract : fractIn)};
endmodule
module isSigNaNRecFN (
	in,
	isSigNaN
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	input [expWidth + sigWidth:0] in;
	output wire isSigNaN;
	wire isNaN = in[(expWidth + sigWidth) - 1:(expWidth + sigWidth) - 3] == 'b111;
	assign isSigNaN = isNaN && !in[sigWidth - 2];
endmodule
module mulAddRecFNToRaw_preMul (
	control,
	op,
	a,
	b,
	c,
	roundingMode,
	mulAddA,
	mulAddB,
	mulAddC,
	intermed_compactState,
	intermed_sExp,
	intermed_CDom_CAlignDist,
	intermed_highAlignedSigC
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	function integer clog2;
		input integer a;
		begin
			a = a - 1;
			for (clog2 = 0; a > 0; clog2 = clog2 + 1)
				a = a >> 1;
		end
	endfunction
	input [0:0] control;
	input [1:0] op;
	input [expWidth + sigWidth:0] a;
	input [expWidth + sigWidth:0] b;
	input [expWidth + sigWidth:0] c;
	input [2:0] roundingMode;
	output wire [sigWidth - 1:0] mulAddA;
	output wire [sigWidth - 1:0] mulAddB;
	output wire [(sigWidth * 2) - 1:0] mulAddC;
	output wire [5:0] intermed_compactState;
	output wire signed [expWidth + 1:0] intermed_sExp;
	output wire [clog2(sigWidth + 1) - 1:0] intermed_CDom_CAlignDist;
	output wire [sigWidth + 1:0] intermed_highAlignedSigC;
	localparam prodWidth = sigWidth * 2;
	localparam sigSumWidth = (sigWidth + prodWidth) + 3;
	wire isNaNA;
	wire isInfA;
	wire isZeroA;
	wire signA;
	wire signed [expWidth + 1:0] sExpA;
	wire [sigWidth:0] sigA;
	recFNToRawFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) recFNToRawFN_a(
		.in(a),
		.isNaN(isNaNA),
		.isInf(isInfA),
		.isZero(isZeroA),
		.sign(signA),
		.sExp(sExpA),
		.sig(sigA)
	);
	wire isSigNaNA;
	isSigNaNRecFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) isSigNaN_a(
		.in(a),
		.isSigNaN(isSigNaNA)
	);
	wire isNaNB;
	wire isInfB;
	wire isZeroB;
	wire signB;
	wire signed [expWidth + 1:0] sExpB;
	wire [sigWidth:0] sigB;
	recFNToRawFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) recFNToRawFN_b(
		.in(b),
		.isNaN(isNaNB),
		.isInf(isInfB),
		.isZero(isZeroB),
		.sign(signB),
		.sExp(sExpB),
		.sig(sigB)
	);
	wire isSigNaNB;
	isSigNaNRecFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) isSigNaN_b(
		.in(b),
		.isSigNaN(isSigNaNB)
	);
	wire isNaNC;
	wire isInfC;
	wire isZeroC;
	wire signC;
	wire signed [expWidth + 1:0] sExpC;
	wire [sigWidth:0] sigC;
	recFNToRawFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) recFNToRawFN_c(
		.in(c),
		.isNaN(isNaNC),
		.isInf(isInfC),
		.isZero(isZeroC),
		.sign(signC),
		.sExp(sExpC),
		.sig(sigC)
	);
	wire isSigNaNC;
	isSigNaNRecFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) isSigNaN_c(
		.in(c),
		.isSigNaN(isSigNaNC)
	);
	wire signProd = (signA ^ signB) ^ op[1];
	wire signed [expWidth + 2:0] sExpAlignedProd = (sExpA + sExpB) + ((sigWidth - (1 << expWidth)) + 3);
	wire doSubMags = (signProd ^ signC) ^ op[0];
	wire opSignC = signProd ^ doSubMags;
	wire roundingMode_min = roundingMode == 3'b010;
	wire signed [expWidth + 2:0] sNatCAlignDist = sExpAlignedProd - sExpC;
	wire [expWidth + 1:0] posNatCAlignDist = sNatCAlignDist[expWidth + 1:0];
	wire isMinCAlign = (isZeroA || isZeroB) || (sNatCAlignDist < 0);
	wire CIsDominant = !isZeroC && (isMinCAlign || (posNatCAlignDist <= sigWidth));
	wire signed [expWidth + 1:0] sExpSum = (CIsDominant ? sExpC : sExpAlignedProd - sigWidth);
	wire [clog2(sigSumWidth) - 1:0] CAlignDist = (isMinCAlign ? 0 : (posNatCAlignDist < (sigSumWidth - 1) ? posNatCAlignDist[clog2(sigSumWidth) - 1:0] : sigSumWidth - 1));
	wire signed [sigSumWidth + 2:0] extComplSigC = {(doSubMags ? ~sigC : sigC), {(sigSumWidth - sigWidth) + 2 {doSubMags}}};
	wire [sigSumWidth + 1:0] mainAlignedSigC = extComplSigC >>> CAlignDist;
	localparam CGrainAlign = ((sigSumWidth - sigWidth) - 1) & 3;
	wire [sigWidth + CGrainAlign:0] grainAlignedSigC = sigC << CGrainAlign;
	wire [(sigWidth + CGrainAlign) / 4:0] reduced4SigC;
	compressBy4 #(.inWidth((sigWidth + 1) + CGrainAlign)) compressBy4_sigC(
		.in(grainAlignedSigC),
		.out(reduced4SigC)
	);
	localparam CExtraMaskHiBound = (sigSumWidth - 1) / 4;
	localparam CExtraMaskLoBound = ((sigSumWidth - sigWidth) - 1) / 4;
	wire [(CExtraMaskHiBound - CExtraMaskLoBound) - 1:0] CExtraMask;
	lowMaskHiLo #(
		.inWidth(clog2(sigSumWidth) - 2),
		.topBound(CExtraMaskHiBound),
		.bottomBound(CExtraMaskLoBound)
	) lowMask_CExtraMask(
		.in(CAlignDist[clog2(sigSumWidth) - 1:2]),
		.out(CExtraMask)
	);
	wire reduced4CExtra = |(reduced4SigC & CExtraMask);
	wire [sigSumWidth - 1:0] alignedSigC = {mainAlignedSigC >> 3, (doSubMags ? &mainAlignedSigC[2:0] && !reduced4CExtra : |mainAlignedSigC[2:0] || reduced4CExtra)};
	wire isNaNAOrB = isNaNA || isNaNB;
	wire isNaNAny = isNaNAOrB || isNaNC;
	wire isInfAOrB = isInfA || isInfB;
	wire invalidProd = (isInfA && isZeroB) || (isZeroA && isInfB);
	wire notSigNaN_invalidExc = invalidProd || (((!isNaNAOrB && isInfAOrB) && isInfC) && doSubMags);
	wire invalidExc = ((isSigNaNA || isSigNaNB) || isSigNaNC) || notSigNaN_invalidExc;
	wire notNaN_addZeros = (isZeroA || isZeroB) && isZeroC;
	wire specialCase = ((isNaNAny || isInfAOrB) || isInfC) || notNaN_addZeros;
	wire specialNotNaN_signOut = (((isInfAOrB && signProd) || (isInfC && opSignC)) || (((notNaN_addZeros && !roundingMode_min) && signProd) && opSignC)) || ((notNaN_addZeros && roundingMode_min) && (signProd || opSignC));
	wire signNaN;
	wire [sigWidth - 2:0] fractNaN;
	propagateFloatNaN_mulAdd #(.sigWidth(sigWidth)) propagateNaN(
		.control(control),
		.op(op),
		.isNaNA(isNaNA),
		.signA(signA),
		.fractA(sigA[sigWidth - 2:0]),
		.isNaNB(isNaNB),
		.signB(signB),
		.fractB(sigB[sigWidth - 2:0]),
		.invalidProd(invalidProd),
		.isNaNC(isNaNC),
		.signC(signC),
		.fractC(sigC[sigWidth - 2:0]),
		.signNaN(signNaN),
		.fractNaN(fractNaN)
	);
	wire isNaNOut = isNaNAny || notSigNaN_invalidExc;
	wire special_signOut = (isNaNAny || notSigNaN_invalidExc ? signNaN : specialNotNaN_signOut);
	assign mulAddA = sigA;
	assign mulAddB = sigB;
	assign mulAddC = alignedSigC[prodWidth:1];
	assign intermed_compactState = {specialCase, invalidExc || (!specialCase && signProd), isNaNOut || (!specialCase && doSubMags), (isInfAOrB || isInfC) || (!specialCase && CIsDominant), notNaN_addZeros || (!specialCase && alignedSigC[0]), special_signOut};
	assign intermed_sExp = sExpSum;
	assign intermed_CDom_CAlignDist = CAlignDist[clog2(sigWidth + 1) - 1:0];
	assign intermed_highAlignedSigC = (isNaNOut ? fractNaN : alignedSigC[sigSumWidth - 1:prodWidth + 1]);
endmodule
module mulAddRecFNToRaw_postMul (
	intermed_compactState,
	intermed_sExp,
	intermed_CDom_CAlignDist,
	intermed_highAlignedSigC,
	mulAddResult,
	roundingMode,
	invalidExc,
	out_isNaN,
	out_isInf,
	out_isZero,
	out_sign,
	out_sExp,
	out_sig
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	function integer clog2;
		input integer a;
		begin
			a = a - 1;
			for (clog2 = 0; a > 0; clog2 = clog2 + 1)
				a = a >> 1;
		end
	endfunction
	input [5:0] intermed_compactState;
	input signed [expWidth + 1:0] intermed_sExp;
	input [clog2(sigWidth + 1) - 1:0] intermed_CDom_CAlignDist;
	input [sigWidth + 1:0] intermed_highAlignedSigC;
	input [sigWidth * 2:0] mulAddResult;
	input [2:0] roundingMode;
	output wire invalidExc;
	output wire out_isNaN;
	output wire out_isInf;
	output wire out_isZero;
	output wire out_sign;
	output wire signed [expWidth + 1:0] out_sExp;
	output wire [sigWidth + 2:0] out_sig;
	localparam prodWidth = sigWidth * 2;
	localparam sigSumWidth = (sigWidth + prodWidth) + 3;
	wire specialCase = intermed_compactState[5];
	assign invalidExc = specialCase && intermed_compactState[4];
	assign out_isNaN = specialCase && intermed_compactState[3];
	assign out_isInf = specialCase && intermed_compactState[2];
	wire notNaN_addZeros = specialCase && intermed_compactState[1];
	wire signProd = intermed_compactState[4];
	wire doSubMags = intermed_compactState[3];
	wire CIsDominant = intermed_compactState[2];
	wire bit0AlignedSigC = intermed_compactState[1];
	wire special_signOut = intermed_compactState[0];
	wire [sigWidth - 2:0] fractNaN = intermed_highAlignedSigC;
	wire opSignC = signProd ^ doSubMags;
	wire [sigWidth + 1:0] incHighAlignedSigC = intermed_highAlignedSigC + 1;
	wire [sigSumWidth - 1:0] sigSum = {(mulAddResult[prodWidth] ? incHighAlignedSigC : intermed_highAlignedSigC), mulAddResult[prodWidth - 1:0], bit0AlignedSigC};
	wire roundingMode_min = roundingMode == 3'b010;
	wire CDom_sign = opSignC;
	wire signed [expWidth + 1:0] CDom_sExp = intermed_sExp - doSubMags;
	wire [(sigWidth * 2) + 1:0] CDom_absSigSum = (doSubMags ? ~sigSum[sigSumWidth - 1:sigWidth + 1] : {1'b0, intermed_highAlignedSigC[sigWidth + 1:sigWidth], sigSum[sigSumWidth - 3:sigWidth + 2]});
	wire CDom_absSigSumExtra = (doSubMags ? !(&sigSum[sigWidth:1]) : |sigSum[sigWidth + 1:1]);
	wire [sigWidth + 4:0] CDom_mainSig = (CDom_absSigSum << intermed_CDom_CAlignDist) >> (sigWidth - 3);
	wire [(sigWidth | 3) - 1:0] CDom_grainAlignedLowSig = CDom_absSigSum[sigWidth - 1:0] << (~sigWidth & 3);
	wire [sigWidth / 4:0] CDom_reduced4LowSig;
	compressBy4 #(.inWidth(sigWidth | 3)) compressBy4_CDom_absSigSum(
		.in(CDom_grainAlignedLowSig),
		.out(CDom_reduced4LowSig)
	);
	wire [(sigWidth / 4) - 1:0] CDom_sigExtraMask;
	lowMaskLoHi #(
		.inWidth(clog2(sigWidth + 1) - 2),
		.topBound(0),
		.bottomBound(sigWidth / 4)
	) lowMask_CDom_sigExtraMask(
		.in(intermed_CDom_CAlignDist[clog2(sigWidth + 1) - 1:2]),
		.out(CDom_sigExtraMask)
	);
	wire CDom_reduced4SigExtra = |(CDom_reduced4LowSig & CDom_sigExtraMask);
	wire [sigWidth + 2:0] CDom_sig = {CDom_mainSig >> 3, (|CDom_mainSig[2:0] || CDom_reduced4SigExtra) || CDom_absSigSumExtra};
	wire notCDom_signSigSum = sigSum[prodWidth + 3];
	wire [prodWidth + 2:0] notCDom_absSigSum = (notCDom_signSigSum ? ~sigSum[prodWidth + 2:0] : sigSum[prodWidth + 2:0] + doSubMags);
	wire [(prodWidth + 2) / 2:0] notCDom_reduced2AbsSigSum;
	compressBy2 #(.inWidth(prodWidth + 3)) compressBy2_notCDom_absSigSum(
		.in(notCDom_absSigSum),
		.out(notCDom_reduced2AbsSigSum)
	);
	wire [clog2(prodWidth + 4) - 2:0] notCDom_normDistReduced2;
	countLeadingZeros #(
		.inWidth(((prodWidth + 2) / 2) + 1),
		.countWidth(clog2(prodWidth + 4) - 1)
	) countLeadingZeros_notCDom(
		.in(notCDom_reduced2AbsSigSum),
		.count(notCDom_normDistReduced2)
	);
	wire [clog2(prodWidth + 4) - 1:0] notCDom_nearNormDist = notCDom_normDistReduced2 << 1;
	wire signed [expWidth + 1:0] notCDom_sExp = intermed_sExp - notCDom_nearNormDist;
	wire [sigWidth + 4:0] notCDom_mainSig = ({1'b0, notCDom_absSigSum} << notCDom_nearNormDist) >> (sigWidth - 1);
	wire [(((sigWidth / 2) + 1) | 1) - 1:0] CDom_grainAlignedLowReduced2Sig = notCDom_reduced2AbsSigSum[sigWidth / 2:0] << ((sigWidth / 2) & 1);
	wire [(sigWidth + 2) / 4:0] notCDom_reduced4AbsSigSum;
	compressBy2 #(.inWidth(((sigWidth / 2) + 1) | 1)) compressBy2_notCDom_reduced2AbsSigSum(
		.in(CDom_grainAlignedLowReduced2Sig),
		.out(notCDom_reduced4AbsSigSum)
	);
	wire [((sigWidth + 2) / 4) - 1:0] notCDom_sigExtraMask;
	lowMaskLoHi #(
		.inWidth(clog2(prodWidth + 4) - 2),
		.topBound(0),
		.bottomBound((sigWidth + 2) / 4)
	) lowMask_notCDom_sigExtraMask(
		.in(notCDom_normDistReduced2[clog2(prodWidth + 4) - 2:1]),
		.out(notCDom_sigExtraMask)
	);
	wire notCDom_reduced4SigExtra = |(notCDom_reduced4AbsSigSum & notCDom_sigExtraMask);
	wire [sigWidth + 2:0] notCDom_sig = {notCDom_mainSig >> 3, |notCDom_mainSig[2:0] || notCDom_reduced4SigExtra};
	wire notCDom_completeCancellation = notCDom_sig[sigWidth + 2:sigWidth + 1] == 0;
	wire notCDom_sign = (notCDom_completeCancellation ? roundingMode_min : signProd ^ notCDom_signSigSum);
	assign out_isZero = notNaN_addZeros || (!CIsDominant && notCDom_completeCancellation);
	assign out_sign = ((specialCase && special_signOut) || ((!specialCase && CIsDominant) && CDom_sign)) || ((!specialCase && !CIsDominant) && notCDom_sign);
	assign out_sExp = (CIsDominant ? CDom_sExp : notCDom_sExp);
	assign out_sig = (out_isNaN ? {1'b1, fractNaN, 2'b00} : (CIsDominant ? CDom_sig : notCDom_sig));
endmodule
module mulAddRecFNToRaw (
	control,
	op,
	a,
	b,
	c,
	roundingMode,
	invalidExc,
	out_isNaN,
	out_isInf,
	out_isZero,
	out_sign,
	out_sExp,
	out_sig
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	input [0:0] control;
	input [1:0] op;
	input [expWidth + sigWidth:0] a;
	input [expWidth + sigWidth:0] b;
	input [expWidth + sigWidth:0] c;
	input [2:0] roundingMode;
	output wire invalidExc;
	output wire out_isNaN;
	output wire out_isInf;
	output wire out_isZero;
	output wire out_sign;
	output wire signed [expWidth + 1:0] out_sExp;
	output wire [sigWidth + 2:0] out_sig;
	function integer clog2;
		input integer a;
		begin
			a = a - 1;
			for (clog2 = 0; a > 0; clog2 = clog2 + 1)
				a = a >> 1;
		end
	endfunction
	wire [sigWidth - 1:0] mulAddA;
	wire [sigWidth - 1:0] mulAddB;
	wire [(sigWidth * 2) - 1:0] mulAddC;
	wire [5:0] intermed_compactState;
	wire signed [expWidth + 1:0] intermed_sExp;
	wire [clog2(sigWidth + 1) - 1:0] intermed_CDom_CAlignDist;
	wire [sigWidth + 1:0] intermed_highAlignedSigC;
	mulAddRecFNToRaw_preMul #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) mulAddToRaw_preMul(
		.control(control),
		.op(op),
		.a(a),
		.b(b),
		.c(c),
		.roundingMode(roundingMode),
		.mulAddA(mulAddA),
		.mulAddB(mulAddB),
		.mulAddC(mulAddC),
		.intermed_compactState(intermed_compactState),
		.intermed_sExp(intermed_sExp),
		.intermed_CDom_CAlignDist(intermed_CDom_CAlignDist),
		.intermed_highAlignedSigC(intermed_highAlignedSigC)
	);
	wire [sigWidth * 2:0] mulAddResult = (mulAddA * mulAddB) + mulAddC;
	mulAddRecFNToRaw_postMul #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) mulAddToRaw_postMul(
		.intermed_compactState(intermed_compactState),
		.intermed_sExp(intermed_sExp),
		.intermed_CDom_CAlignDist(intermed_CDom_CAlignDist),
		.intermed_highAlignedSigC(intermed_highAlignedSigC),
		.mulAddResult(mulAddResult),
		.roundingMode(roundingMode),
		.invalidExc(invalidExc),
		.out_isNaN(out_isNaN),
		.out_isInf(out_isInf),
		.out_isZero(out_isZero),
		.out_sign(out_sign),
		.out_sExp(out_sExp),
		.out_sig(out_sig)
	);
endmodule
module mulAddRecFN (
	control,
	op,
	a,
	b,
	c,
	roundingMode,
	out,
	exceptionFlags
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	input [0:0] control;
	input [1:0] op;
	input [expWidth + sigWidth:0] a;
	input [expWidth + sigWidth:0] b;
	input [expWidth + sigWidth:0] c;
	input [2:0] roundingMode;
	output wire [expWidth + sigWidth:0] out;
	output wire [4:0] exceptionFlags;
	wire invalidExc;
	wire out_isNaN;
	wire out_isInf;
	wire out_isZero;
	wire out_sign;
	wire signed [expWidth + 1:0] out_sExp;
	wire [sigWidth + 2:0] out_sig;
	mulAddRecFNToRaw #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) mulAddRecFNToRaw(
		.control(control),
		.op(op),
		.a(a),
		.b(b),
		.c(c),
		.roundingMode(roundingMode),
		.invalidExc(invalidExc),
		.out_isNaN(out_isNaN),
		.out_isInf(out_isInf),
		.out_isZero(out_isZero),
		.out_sign(out_sign),
		.out_sExp(out_sExp),
		.out_sig(out_sig)
	);
	roundRawFNToRecFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth),
		.options(0)
	) roundRawOut(
		.control(control),
		.invalidExc(invalidExc),
		.infiniteExc(1'b0),
		.in_isNaN(out_isNaN),
		.in_isInf(out_isInf),
		.in_isZero(out_isZero),
		.in_sign(out_sign),
		.in_sExp(out_sExp),
		.in_sig(out_sig),
		.roundingMode(roundingMode),
		.out(out),
		.exceptionFlags(exceptionFlags)
	);
endmodule
module mulRecFNToRaw (
	control,
	a,
	b,
	invalidExc,
	out_isNaN,
	out_isInf,
	out_isZero,
	out_sign,
	out_sExp,
	out_sig
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	input [0:0] control;
	input [expWidth + sigWidth:0] a;
	input [expWidth + sigWidth:0] b;
	output wire invalidExc;
	output wire out_isNaN;
	output wire out_isInf;
	output wire out_isZero;
	output wire out_sign;
	output wire signed [expWidth + 1:0] out_sExp;
	output wire [sigWidth + 2:0] out_sig;
	wire isNaNA;
	wire isInfA;
	wire isZeroA;
	wire signA;
	wire signed [expWidth + 1:0] sExpA;
	wire [sigWidth:0] sigA;
	recFNToRawFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) recFNToRawFN_a(
		.in(a),
		.isNaN(isNaNA),
		.isInf(isInfA),
		.isZero(isZeroA),
		.sign(signA),
		.sExp(sExpA),
		.sig(sigA)
	);
	wire isSigNaNA;
	isSigNaNRecFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) isSigNaN_a(
		.in(a),
		.isSigNaN(isSigNaNA)
	);
	wire isNaNB;
	wire isInfB;
	wire isZeroB;
	wire signB;
	wire signed [expWidth + 1:0] sExpB;
	wire [sigWidth:0] sigB;
	recFNToRawFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) recFNToRawFN_b(
		.in(b),
		.isNaN(isNaNB),
		.isInf(isInfB),
		.isZero(isZeroB),
		.sign(signB),
		.sExp(sExpB),
		.sig(sigB)
	);
	wire isSigNaNB;
	isSigNaNRecFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) isSigNaN_b(
		.in(b),
		.isSigNaN(isSigNaNB)
	);
	wire notSigNaN_invalidExc = (isInfA && isZeroB) || (isZeroA && isInfB);
	wire notNaN_isInfOut = isInfA || isInfB;
	wire notNaN_isZeroOut = isZeroA || isZeroB;
	wire notNaN_signOut = signA ^ signB;
	wire signed [expWidth + 1:0] common_sExpOut = (sExpA + sExpB) - (1 << expWidth);
	wire [(sigWidth * 2) - 1:0] sigProd = sigA * sigB;
	wire [sigWidth + 2:0] common_sigOut = {sigProd[(sigWidth * 2) - 1:sigWidth - 2], |sigProd[sigWidth - 3:0]};
	assign invalidExc = (isSigNaNA || isSigNaNB) || notSigNaN_invalidExc;
	assign out_isInf = notNaN_isInfOut;
	assign out_isZero = notNaN_isZeroOut;
	assign out_sExp = common_sExpOut;
	assign out_isNaN = (isNaNA || isNaNB) || notSigNaN_invalidExc;
	wire signNaN;
	wire [sigWidth - 2:0] fractNaN;
	propagateFloatNaN_mul #(.sigWidth(sigWidth)) propagateNaN(
		.control(control),
		.isNaNA(isNaNA),
		.signA(signA),
		.fractA(sigA[sigWidth - 2:0]),
		.isNaNB(isNaNB),
		.signB(signB),
		.fractB(sigB[sigWidth - 2:0]),
		.signNaN(signNaN),
		.fractNaN(fractNaN)
	);
	assign out_sign = (out_isNaN ? signNaN : notNaN_signOut);
	assign out_sig = (out_isNaN ? {1'b1, fractNaN, 2'b00} : common_sigOut);
endmodule
module mulRecFN (
	control,
	a,
	b,
	roundingMode,
	out,
	exceptionFlags
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	input [0:0] control;
	input [expWidth + sigWidth:0] a;
	input [expWidth + sigWidth:0] b;
	input [2:0] roundingMode;
	output wire [expWidth + sigWidth:0] out;
	output wire [4:0] exceptionFlags;
	wire invalidExc;
	wire out_isNaN;
	wire out_isInf;
	wire out_isZero;
	wire out_sign;
	wire signed [expWidth + 1:0] out_sExp;
	wire [sigWidth + 2:0] out_sig;
	mulRecFNToRaw #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) mulRecFNToRaw(
		.control(control),
		.a(a),
		.b(b),
		.invalidExc(invalidExc),
		.out_isNaN(out_isNaN),
		.out_isInf(out_isInf),
		.out_isZero(out_isZero),
		.out_sign(out_sign),
		.out_sExp(out_sExp),
		.out_sig(out_sig)
	);
	roundRawFNToRecFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth),
		.options(0)
	) roundRawOut(
		.control(control),
		.invalidExc(invalidExc),
		.infiniteExc(1'b0),
		.in_isNaN(out_isNaN),
		.in_isInf(out_isInf),
		.in_isZero(out_isZero),
		.in_sign(out_sign),
		.in_sExp(out_sExp),
		.in_sig(out_sig),
		.roundingMode(roundingMode),
		.out(out),
		.exceptionFlags(exceptionFlags)
	);
endmodule
module recFNToFN (
	in,
	out
);
	parameter expWidth = 3;
	parameter sigWidth = 3;
	input [expWidth + sigWidth:0] in;
	output wire [(expWidth + sigWidth) - 1:0] out;
	function integer clog2;
		input integer a;
		begin
			a = a - 1;
			for (clog2 = 0; a > 0; clog2 = clog2 + 1)
				a = a >> 1;
		end
	endfunction
	localparam [expWidth:0] minNormExp = (1 << (expWidth - 1)) + 2;
	localparam normDistWidth = clog2(sigWidth);
	wire isNaN;
	wire isInf;
	wire isZero;
	wire sign;
	wire signed [expWidth + 1:0] sExp;
	wire [sigWidth:0] sig;
	recFNToRawFN #(
		.expWidth(expWidth),
		.sigWidth(sigWidth)
	) recFNToRawFN(
		.in(in),
		.isNaN(isNaN),
		.isInf(isInf),
		.isZero(isZero),
		.sign(sign),
		.sExp(sExp),
		.sig(sig)
	);
	wire isSubnormal = sExp < minNormExp;
	wire [normDistWidth - 1:0] denormShiftDist = (minNormExp - 1) - sExp;
	wire [expWidth - 1:0] expOut = (isSubnormal ? 0 : (sExp - minNormExp) + 1) | (isNaN || isInf ? {expWidth {1'b1}} : 0);
	wire [sigWidth - 2:0] fractOut = (isSubnormal ? (sig >> 1) >> denormShiftDist : (isInf ? 0 : sig));
	assign out = {sign, expOut, fractOut};
endmodule
module propagateFloatNaN_add (
	control,
	subOp,
	isNaNA,
	signA,
	fractA,
	isNaNB,
	signB,
	fractB,
	signNaN,
	fractNaN
);
	parameter sigWidth = 3;
	input [0:0] control;
	input subOp;
	input isNaNA;
	input signA;
	input [sigWidth - 2:0] fractA;
	input isNaNB;
	input signB;
	input [sigWidth - 2:0] fractB;
	output wire signNaN;
	output wire [sigWidth - 2:0] fractNaN;
	assign signNaN = (isNaNA ? signA : (isNaNB ? signB : 1));
	assign fractNaN = {1'b1, (isNaNA ? fractA[sigWidth - 3:0] : (isNaNB ? fractB[sigWidth - 3:0] : 1'b0))};
endmodule
module propagateFloatNaN_mul (
	control,
	isNaNA,
	signA,
	fractA,
	isNaNB,
	signB,
	fractB,
	signNaN,
	fractNaN
);
	parameter sigWidth = 3;
	input [0:0] control;
	input isNaNA;
	input signA;
	input [sigWidth - 2:0] fractA;
	input isNaNB;
	input signB;
	input [sigWidth - 2:0] fractB;
	output wire signNaN;
	output wire [sigWidth - 2:0] fractNaN;
	assign signNaN = (isNaNA ? signA : (isNaNB ? signB : 1));
	assign fractNaN = {1'b1, (isNaNA ? fractA[sigWidth - 3:0] : (isNaNB ? fractB[sigWidth - 3:0] : 1'b0))};
endmodule
module propagateFloatNaN_mulAdd (
	control,
	op,
	isNaNA,
	signA,
	fractA,
	isNaNB,
	signB,
	fractB,
	invalidProd,
	isNaNC,
	signC,
	fractC,
	signNaN,
	fractNaN
);
	parameter sigWidth = 3;
	input [0:0] control;
	input [1:0] op;
	input isNaNA;
	input signA;
	input [sigWidth - 2:0] fractA;
	input isNaNB;
	input signB;
	input [sigWidth - 2:0] fractB;
	input invalidProd;
	input isNaNC;
	input signC;
	input [sigWidth - 2:0] fractC;
	output wire signNaN;
	output wire [sigWidth - 2:0] fractNaN;
	wire notNaNAOrB_propagateC = !invalidProd && isNaNC;
	assign signNaN = (isNaNA ? signA : (isNaNB ? signB : (notNaNAOrB_propagateC ? signC : 1)));
	assign fractNaN = {1'b1, (isNaNA ? fractA[sigWidth - 3:0] : (isNaNB ? fractB[sigWidth - 3:0] : (notNaNAOrB_propagateC ? fractC[sigWidth - 3:0] : 1'b0)))};
endmodule
module hf_f2rec32 (
	in_ieee,
	out_rec
);
	input wire [31:0] in_ieee;
	output wire [32:0] out_rec;
	localparam signed [31:0] EXP = 8;
	localparam signed [31:0] SIG = 24;
	fNToRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) u(
		.in(in_ieee),
		.out(out_rec)
	);
endmodule
module hf_rec2f32 (
	in_rec,
	out_ieee
);
	input wire [32:0] in_rec;
	output wire [31:0] out_ieee;
	localparam signed [31:0] EXP = 8;
	localparam signed [31:0] SIG = 24;
	recFNToFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) u(
		.in(in_rec),
		.out(out_ieee)
	);
endmodule
module hf_add32 (
	subOp,
	rnd_mode,
	a_rec,
	b_rec,
	sum_rec,
	flags
);
	input wire subOp;
	input wire [2:0] rnd_mode;
	input wire [32:0] a_rec;
	input wire [32:0] b_rec;
	output wire [32:0] sum_rec;
	output wire [4:0] flags;
	localparam signed [31:0] EXP = 8;
	localparam signed [31:0] SIG = 24;
	addRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) u(
		.control(1'b0),
		.subOp(subOp),
		.roundingMode(rnd_mode),
		.a(a_rec),
		.b(b_rec),
		.out(sum_rec),
		.exceptionFlags(flags)
	);
endmodule
module hf_mul32 (
	rnd_mode,
	a_rec,
	b_rec,
	prod_rec,
	flags
);
	input wire [2:0] rnd_mode;
	input wire [32:0] a_rec;
	input wire [32:0] b_rec;
	output wire [32:0] prod_rec;
	output wire [4:0] flags;
	localparam signed [31:0] EXP = 8;
	localparam signed [31:0] SIG = 24;
	mulRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) u(
		.control(1'b0),
		.roundingMode(rnd_mode),
		.a(a_rec),
		.b(b_rec),
		.out(prod_rec),
		.exceptionFlags(flags)
	);
endmodule
`default_nettype none
module activation_relu32 (
	in_rec,
	f_rec,
	fp_rec
);
	reg _sv2v_0;
	parameter signed [31:0] EXP = 8;
	parameter signed [31:0] SIG = 24;
	input wire [EXP + SIG:0] in_rec;
	output wire [EXP + SIG:0] f_rec;
	output wire [EXP + SIG:0] fp_rec;
	wire [31:0] in_ieee;
	reg [31:0] f_ieee;
	reg [31:0] fp_ieee;
	hf_rec2f32 u_r2f(
		.in_rec(in_rec),
		.out_ieee(in_ieee)
	);
	wire sign;
	wire [7:0] exp;
	wire [22:0] man;
	wire is_zero;
	wire is_nan;
	wire is_pos;
	assign sign = in_ieee[31];
	assign exp = in_ieee[30:23];
	assign man = in_ieee[22:0];
	assign is_zero = (exp == 8'h00) && (man == 23'h000000);
	assign is_nan = (exp == 8'hff) && (man != 23'h000000);
	assign is_pos = (!sign && !is_zero) && !is_nan;
	localparam [31:0] ONE_IEEE = 32'h3f800000;
	localparam [31:0] ZERO_IEEE = 32'h00000000;
	always @(*) begin
		if (_sv2v_0)
			;
		if (is_pos) begin
			f_ieee = in_ieee;
			fp_ieee = ONE_IEEE;
		end
		else begin
			f_ieee = ZERO_IEEE;
			fp_ieee = ZERO_IEEE;
		end
	end
	hf_f2rec32 u_f2r(
		.in_ieee(f_ieee),
		.out_rec(f_rec)
	);
	hf_f2rec32 u_f2r2(
		.in_ieee(fp_ieee),
		.out_rec(fp_rec)
	);
	initial _sv2v_0 = 0;
endmodule
`default_nettype wire
module activation_tanh32_pwl (
	in_rec,
	f_rec,
	fp_rec
);
	reg _sv2v_0;
	parameter signed [31:0] EXP = 8;
	parameter signed [31:0] SIG = 24;
	input wire [EXP + SIG:0] in_rec;
	output reg [EXP + SIG:0] f_rec;
	output reg [EXP + SIG:0] fp_rec;
	localparam signed [31:0] RECW = (EXP + SIG) + 1;
	localparam [2:0] RM_RNE = 3'd0;
	wire [RECW - 1:0] rec_zero;
	wire [RECW - 1:0] rec_clip;
	hf_f2rec32 U0(
		.in_ieee(32'h00000000),
		.out_rec(rec_zero)
	);
	hf_f2rec32 UCLIP(
		.in_ieee(32'h40400000),
		.out_rec(rec_clip)
	);
	localparam signed [31:0] NB = 9;
	wire [RECW - 1:0] bp [0:8];
	hf_f2rec32 UBP0(
		.in_ieee(32'h00000000),
		.out_rec(bp[0])
	);
	hf_f2rec32 UBP1(
		.in_ieee(32'h3e800000),
		.out_rec(bp[1])
	);
	hf_f2rec32 UBP2(
		.in_ieee(32'h3f000000),
		.out_rec(bp[2])
	);
	hf_f2rec32 UBP3(
		.in_ieee(32'h3f400000),
		.out_rec(bp[3])
	);
	hf_f2rec32 UBP4(
		.in_ieee(32'h3f800000),
		.out_rec(bp[4])
	);
	hf_f2rec32 UBP5(
		.in_ieee(32'h3fa00000),
		.out_rec(bp[5])
	);
	hf_f2rec32 UBP6(
		.in_ieee(32'h3fc00000),
		.out_rec(bp[6])
	);
	hf_f2rec32 UBP7(
		.in_ieee(32'h40000000),
		.out_rec(bp[7])
	);
	hf_f2rec32 UBP8(
		.in_ieee(32'h40400000),
		.out_rec(bp[8])
	);
	localparam signed [31:0] NS = 8;
	wire [RECW - 1:0] m_rec [0:7];
	wire [RECW - 1:0] b_rec [0:7];
	hf_f2rec32 UM0(
		.in_ieee(32'h3f7acbf5),
		.out_rec(m_rec[0])
	);
	hf_f2rec32 UM1(
		.in_ieee(32'h3f5e6948),
		.out_rec(m_rec[1])
	);
	hf_f2rec32 UM2(
		.in_ieee(32'h3f312f3f),
		.out_rec(m_rec[2])
	);
	hf_f2rec32 UM3(
		.in_ieee(32'h3f017ada),
		.out_rec(m_rec[3])
	);
	hf_f2rec32 UM4(
		.in_ieee(32'h3eb18a42),
		.out_rec(m_rec[4])
	);
	hf_f2rec32 UM5(
		.in_ieee(32'h3e68eadf),
		.out_rec(m_rec[5])
	);
	hf_f2rec32 UM6(
		.in_ieee(32'h3df12b73),
		.out_rec(m_rec[6])
	);
	hf_f2rec32 UM7(
		.in_ieee(32'h3cfe2cb3),
		.out_rec(m_rec[7])
	);
	hf_f2rec32 UB0(
		.in_ieee(32'h00000000),
		.out_rec(b_rec[0])
	);
	hf_f2rec32 UB1(
		.in_ieee(32'h3ce31568),
		.out_rec(b_rec[1])
	);
	hf_f2rec32 UB2(
		.in_ieee(32'h3dedad7e),
		.out_rec(b_rec[2])
	);
	hf_f2rec32 UB3(
		.in_ieee(32'h3e82f9f7),
		.out_rec(b_rec[3])
	);
	hf_f2rec32 UB4(
		.in_ieee(32'h3ed4656a),
		.out_rec(b_rec[4])
	);
	hf_f2rec32 UB5(
		.in_ieee(32'h3f105fb8),
		.out_rec(b_rec[5])
	);
	hf_f2rec32 UB6(
		.in_ieee(32'h3f3a7fa6),
		.out_rec(b_rec[6])
	);
	hf_f2rec32 UB7(
		.in_ieee(32'h3f66e7b8),
		.out_rec(b_rec[7])
	);
	wire lt_zero;
	wire un_zero;
	compareRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) CMP_NEG(
		.a(in_rec),
		.b(rec_zero),
		.signaling(1'b0),
		.lt(lt_zero),
		.eq(),
		.gt(),
		.unordered(un_zero),
		.exceptionFlags()
	);
	wire [RECW - 1:0] neg_in;
	wire [RECW - 1:0] x_abs;
	localparam [0:0] sv2v_uu_NEG_X_ext_control_0 = 1'sb0;
	addRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) NEG_X(
		.control(sv2v_uu_NEG_X_ext_control_0),
		.subOp(1'b1),
		.a(rec_zero),
		.b(in_rec),
		.roundingMode(RM_RNE),
		.out(neg_in),
		.exceptionFlags()
	);
	assign x_abs = (lt_zero ? neg_in : in_rec);
	wire gt_clip;
	wire un_clip;
	compareRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) CMP_CLIP(
		.a(x_abs),
		.b(rec_clip),
		.signaling(1'b0),
		.lt(),
		.eq(),
		.gt(gt_clip),
		.unordered(un_clip),
		.exceptionFlags()
	);
	wire [RECW - 1:0] x_clip;
	assign x_clip = (gt_clip ? rec_clip : x_abs);
	reg [2:0] seg;
	wire ge_bp [0:8];
	genvar _gv_i_1;
	generate
		for (_gv_i_1 = 0; _gv_i_1 < NB; _gv_i_1 = _gv_i_1 + 1) begin : G_GE
			localparam i = _gv_i_1;
			wire lt_i;
			wire eq_i;
			wire gt_i;
			wire un_i;
			compareRecFN #(
				.expWidth(EXP),
				.sigWidth(SIG)
			) C(
				.a(x_clip),
				.b(bp[i]),
				.signaling(1'b0),
				.lt(lt_i),
				.eq(eq_i),
				.gt(gt_i),
				.unordered(un_i),
				.exceptionFlags()
			);
			assign ge_bp[i] = (gt_i | eq_i) & ~un_i;
		end
	endgenerate
	always @(*) begin
		if (_sv2v_0)
			;
		seg = 3'd0;
		if (ge_bp[7])
			seg = 3'd7;
		else if (ge_bp[6])
			seg = 3'd6;
		else if (ge_bp[5])
			seg = 3'd5;
		else if (ge_bp[4])
			seg = 3'd4;
		else if (ge_bp[3])
			seg = 3'd3;
		else if (ge_bp[2])
			seg = 3'd2;
		else if (ge_bp[1])
			seg = 3'd1;
	end
	wire [RECW - 1:0] y_abs;
	localparam [0:0] sv2v_uu_FMA_ext_control_0 = 1'sb0;
	mulAddRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) FMA(
		.control(sv2v_uu_FMA_ext_control_0),
		.op(2'b00),
		.a(m_rec[seg]),
		.b(x_clip),
		.c(b_rec[seg]),
		.roundingMode(RM_RNE),
		.out(y_abs),
		.exceptionFlags()
	);
	wire [RECW - 1:0] y_neg;
	localparam [0:0] sv2v_uu_NEG_Y_ext_control_0 = 1'sb0;
	addRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) NEG_Y(
		.control(sv2v_uu_NEG_Y_ext_control_0),
		.subOp(1'b1),
		.a(rec_zero),
		.b(y_abs),
		.roundingMode(RM_RNE),
		.out(y_neg),
		.exceptionFlags()
	);
	wire [RECW - 1:0] fp_seg;
	assign fp_seg = m_rec[seg];
	always @(*) begin
		if (_sv2v_0)
			;
		if (un_zero) begin
			f_rec = in_rec;
			fp_rec = rec_zero;
		end
		else begin
			f_rec = (lt_zero ? y_neg : y_abs);
			fp_rec = fp_seg;
		end
	end
	initial _sv2v_0 = 0;
endmodule
module activation_sigmoid32_synth (
	in_rec,
	f_rec,
	fp_rec
);
	parameter signed [31:0] EXP = 8;
	parameter signed [31:0] SIG = 24;
	input wire [EXP + SIG:0] in_rec;
	output wire [EXP + SIG:0] f_rec;
	output wire [EXP + SIG:0] fp_rec;
	localparam signed [31:0] RECW = (EXP + SIG) + 1;
	localparam [2:0] RM_RNE = 3'd0;
	wire [RECW - 1:0] rec_one;
	wire [RECW - 1:0] rec_half;
	wire [RECW - 1:0] rec_quarter;
	hf_f2rec32 U1(
		.in_ieee(32'h3f800000),
		.out_rec(rec_one)
	);
	hf_f2rec32 UH(
		.in_ieee(32'h3f000000),
		.out_rec(rec_half)
	);
	hf_f2rec32 UQ(
		.in_ieee(32'h3e800000),
		.out_rec(rec_quarter)
	);
	wire [RECW - 1:0] x_half;
	localparam [0:0] sv2v_uu_MUL_HALF_ext_control_0 = 1'sb0;
	mulRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) MUL_HALF(
		.control(sv2v_uu_MUL_HALF_ext_control_0),
		.a(in_rec),
		.b(rec_half),
		.roundingMode(RM_RNE),
		.out(x_half),
		.exceptionFlags()
	);
	wire [RECW - 1:0] t_rec;
	wire [RECW - 1:0] t_fp;
	activation_tanh32_pwl #(
		.EXP(EXP),
		.SIG(SIG)
	) TANH(
		.in_rec(x_half),
		.f_rec(t_rec),
		.fp_rec(t_fp)
	);
	wire [RECW - 1:0] one_plus_t;
	localparam [0:0] sv2v_uu_ADD_ext_control_0 = 1'sb0;
	addRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) ADD(
		.control(sv2v_uu_ADD_ext_control_0),
		.subOp(1'b0),
		.a(rec_one),
		.b(t_rec),
		.roundingMode(RM_RNE),
		.out(one_plus_t),
		.exceptionFlags()
	);
	localparam [0:0] sv2v_uu_MUL_F_ext_control_0 = 1'sb0;
	mulRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) MUL_F(
		.control(sv2v_uu_MUL_F_ext_control_0),
		.a(one_plus_t),
		.b(rec_half),
		.roundingMode(RM_RNE),
		.out(f_rec),
		.exceptionFlags()
	);
	localparam [0:0] sv2v_uu_MUL_FP_ext_control_0 = 1'sb0;
	mulRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) MUL_FP(
		.control(sv2v_uu_MUL_FP_ext_control_0),
		.a(t_fp),
		.b(rec_quarter),
		.roundingMode(RM_RNE),
		.out(fp_rec),
		.exceptionFlags()
	);
endmodule
module activation32 (
	in_rec,
	f_rec,
	fp_rec
);
	parameter [2:0] KIND = 3'd1;
	parameter signed [31:0] EXP = 8;
	parameter signed [31:0] SIG = 24;
	input wire [EXP + SIG:0] in_rec;
	output wire [EXP + SIG:0] f_rec;
	output wire [EXP + SIG:0] fp_rec;
	localparam signed [31:0] RECW = (EXP + SIG) + 1;
	localparam [2:0] RM_RNE = 3'd0;
	wire [RECW - 1:0] rec_one;
	wire [RECW - 1:0] rec_zero;
	hf_f2rec32 U_ONE(
		.in_ieee(32'h3f800000),
		.out_rec(rec_one)
	);
	hf_f2rec32 U_ZERO(
		.in_ieee(32'h00000000),
		.out_rec(rec_zero)
	);
	generate
		if (KIND == 3'd0) begin : G_LINEAR
			assign f_rec = in_rec;
			assign fp_rec = rec_one;
		end
		else if (KIND == 3'd1) begin : G_RELU
			wire [RECW - 1:0] f_relu;
			wire [RECW - 1:0] fp_relu;
			activation_relu32 #(
				.EXP(EXP),
				.SIG(SIG)
			) U_RELU(
				.in_rec(in_rec),
				.f_rec(f_relu),
				.fp_rec(fp_relu)
			);
			assign f_rec = f_relu;
			assign fp_rec = fp_relu;
		end
		else if (KIND == 3'd2) begin : G_TANH
			activation_tanh32_pwl #(
				.EXP(EXP),
				.SIG(SIG)
			) U_TANH(
				.in_rec(in_rec),
				.f_rec(f_rec),
				.fp_rec(fp_rec)
			);
		end
		else if (KIND == 3'd3) begin : G_SIGMOID
			activation_sigmoid32_synth #(
				.EXP(EXP),
				.SIG(SIG)
			) U_SIG(
				.in_rec(in_rec),
				.f_rec(f_rec),
				.fp_rec(fp_rec)
			);
		end
		else begin : G_DEFAULT
			assign f_rec = in_rec;
			assign fp_rec = rec_one;
		end
	endgenerate
endmodule
`default_nettype none
module neuron_core_single_back (
	clk,
	rst_n,
	theta_preset_ieee,
	start_tick,
	state_reset_i,
	busy_o,
	done_o,
	alpha_ieee,
	gamma_ieee,
	x_set_en,
	x_obs_ieee,
	x_vec_ieee,
	back_in_ieee,
	x_i_ieee,
	back_vec_valid_o,
	back_vec_ieee
);
	parameter [0:0] CLAMP_HARD = 1'b0;
	parameter [2:0] ACT_KIND = 3'd1;
	parameter signed [31:0] N = 1024;
	parameter signed [31:0] M = 1024;
	parameter signed [31:0] EXP = 8;
	parameter signed [31:0] SIG = 24;
	parameter [31:0] X_I_INIT_IEEE = 32'h00000000;
	parameter [31:0] BIAS_INIT_IEEE = 32'h00000000;
	parameter [31:0] BIAS_LR_SCALE_IEEE = 32'h3f800000;
	parameter [0:0] FREEZE_BIAS = 1'b0;
	parameter signed [31:0] N_SAFE = (N > 1 ? N : 2);
	parameter signed [31:0] M_SAFE = (M > 1 ? M : 2);
	input wire clk;
	input wire rst_n;
	input wire [(N * 32) - 1:0] theta_preset_ieee;
	input wire start_tick;
	input wire state_reset_i;
	output reg busy_o;
	output reg done_o;
	input wire [31:0] alpha_ieee;
	input wire [31:0] gamma_ieee;
	input wire x_set_en;
	input wire [31:0] x_obs_ieee;
	input wire [(N * 32) - 1:0] x_vec_ieee;
	input wire [(M * 32) - 1:0] back_in_ieee;
	output wire [31:0] x_i_ieee;
	output reg back_vec_valid_o;
	output wire [(N * 32) - 1:0] back_vec_ieee;
	localparam signed [31:0] RECW = (EXP + SIG) + 1;
	localparam [2:0] RM_RNE = 3'd0;
	localparam signed [31:0] N_EFF = N + 1;
	wire [RECW - 1:0] rec_zero;
	wire [RECW - 1:0] rec_one;
	wire [RECW - 1:0] rec_bias_lr;
	hf_f2rec32 U_REC_ZERO(
		.in_ieee(32'h00000000),
		.out_rec(rec_zero)
	);
	hf_f2rec32 U_REC_ONE(
		.in_ieee(32'h3f800000),
		.out_rec(rec_one)
	);
	hf_f2rec32 U_REC_BLR(
		.in_ieee(BIAS_LR_SCALE_IEEE),
		.out_rec(rec_bias_lr)
	);
	reg [$clog2(N_EFF) - 1:0] j;
	reg [$clog2(M_SAFE) - 1:0] r;
	wire [RECW - 1:0] alpha;
	wire [RECW - 1:0] gamma;
	wire [RECW - 1:0] x_obs;
	hf_f2rec32 U_A(
		.in_ieee(alpha_ieee),
		.out_rec(alpha)
	);
	hf_f2rec32 U_G(
		.in_ieee(gamma_ieee),
		.out_rec(gamma)
	);
	hf_f2rec32 U_XOBS(
		.in_ieee(x_obs_ieee),
		.out_rec(x_obs)
	);
	reg [RECW - 1:0] x_i;
	wire [RECW - 1:0] x_i_init_rec;
	wire [RECW - 1:0] x_i_eff;
	hf_f2rec32 U_XI0(
		.in_ieee(X_I_INIT_IEEE),
		.out_rec(x_i_init_rec)
	);
	assign x_i_eff = (x_set_en ? x_obs : x_i);
	wire [RECW - 1:0] phi_xi_unused;
	wire [RECW - 1:0] phi_prime_xi;
	activation32 #(
		.KIND(ACT_KIND),
		.EXP(EXP),
		.SIG(SIG)
	) ACT_LOCAL_FEAT(
		.in_rec(x_i_eff),
		.f_rec(phi_xi_unused),
		.fp_rec(phi_prime_xi)
	);
	reg [RECW - 1:0] mu_acc;
	reg [RECW - 1:0] eps_i;
	reg [RECW - 1:0] m_i;
	reg [RECW - 1:0] back_sum;
	reg [RECW - 1:0] theta [0:N_EFF - 1];
	wire [RECW - 1:0] theta_preset_rec [0:N - 1];
	genvar _gv_gi_1;
	generate
		for (_gv_gi_1 = 0; _gv_gi_1 < N; _gv_gi_1 = _gv_gi_1 + 1) begin : G_THETA_PRESET
			localparam gi = _gv_gi_1;
			hf_f2rec32 u_p(
				.in_ieee(theta_preset_ieee[((N - 1) - gi) * 32+:32]),
				.out_rec(theta_preset_rec[gi])
			);
		end
	endgenerate
	wire [RECW - 1:0] theta_bias_init;
	hf_f2rec32 U_BIAS_INIT(
		.in_ieee(BIAS_INIT_IEEE),
		.out_rec(theta_bias_init)
	);
	reg [31:0] x_col_ieee [0:N - 1];
	wire [RECW - 1:0] x_col_rec [0:N - 1];
	genvar _gv_gx_1;
	generate
		for (_gv_gx_1 = 0; _gv_gx_1 < N; _gv_gx_1 = _gv_gx_1 + 1) begin : G_XREC
			localparam gx = _gv_gx_1;
			hf_f2rec32 u_xr(
				.in_ieee(x_col_ieee[gx]),
				.out_rec(x_col_rec[gx])
			);
		end
	endgenerate
	wire is_bias_idx = j == N;
	wire [RECW - 1:0] xj_in_feat = (is_bias_idx ? rec_one : x_col_rec[(j < N ? j : 0)]);
	wire [RECW - 1:0] xj_act_raw;
	wire [RECW - 1:0] xj_actp_unused;
	activation32 #(
		.KIND(ACT_KIND),
		.EXP(EXP),
		.SIG(SIG)
	) ACT_PRE(
		.in_rec(xj_in_feat),
		.f_rec(xj_act_raw),
		.fp_rec(xj_actp_unused)
	);
	wire [RECW - 1:0] xj_act = (is_bias_idx ? rec_one : xj_act_raw);
	wire [RECW - 1:0] back_in_rec [0:M - 1];
	genvar _gv_gm_1;
	generate
		for (_gv_gm_1 = 0; _gv_gm_1 < M; _gv_gm_1 = _gv_gm_1 + 1) begin : G_BACKIN
			localparam gm = _gv_gm_1;
			hf_f2rec32 u_b(
				.in_ieee(back_in_ieee[((M - 1) - gm) * 32+:32]),
				.out_rec(back_in_rec[gm])
			);
		end
	endgenerate
	wire [RECW - 1:0] back_sum_c_in;
	wire [RECW - 1:0] back_acc_out;
	wire [4:0] back_acc_exc;
	assign back_sum_c_in = (r == {$clog2(M_SAFE) {1'sb0}} ? rec_zero : back_sum);
	localparam [0:0] sv2v_uu_ADD_BACKSUM_ext_control_0 = 1'sb0;
	addRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) ADD_BACKSUM(
		.control(sv2v_uu_ADD_BACKSUM_ext_control_0),
		.subOp(1'b0),
		.a(back_sum_c_in),
		.b(back_in_rec[r]),
		.roundingMode(RM_RNE),
		.out(back_acc_out),
		.exceptionFlags(back_acc_exc)
	);
	wire [RECW - 1:0] back_eff;
	wire [4:0] mul_back_phi_exc;
	localparam [0:0] sv2v_uu_MUL_BACK_GATE_ext_control_0 = 1'sb0;
	mulRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) MUL_BACK_GATE(
		.control(sv2v_uu_MUL_BACK_GATE_ext_control_0),
		.a(back_sum),
		.b(phi_prime_xi),
		.roundingMode(RM_RNE),
		.out(back_eff),
		.exceptionFlags(mul_back_phi_exc)
	);
	wire [RECW - 1:0] mu_c_in;
	wire [RECW - 1:0] pred_mac_out;
	wire [4:0] pred_exc;
	assign mu_c_in = (j == {$clog2(N_EFF) {1'sb0}} ? rec_zero : mu_acc);
	localparam [0:0] sv2v_uu_FMA_PRED_ext_control_0 = 1'sb0;
	mulAddRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) FMA_PRED(
		.control(sv2v_uu_FMA_PRED_ext_control_0),
		.op(2'b00),
		.a(theta[j]),
		.b(xj_act),
		.c(mu_c_in),
		.roundingMode(RM_RNE),
		.out(pred_mac_out),
		.exceptionFlags(pred_exc)
	);
	wire [RECW - 1:0] err_sub_out;
	wire [4:0] err_exc;
	localparam [0:0] sv2v_uu_SUB_ERR_ext_control_0 = 1'sb0;
	addRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) SUB_ERR(
		.control(sv2v_uu_SUB_ERR_ext_control_0),
		.subOp(1'b1),
		.a(x_i_eff),
		.b(mu_acc),
		.roundingMode(RM_RNE),
		.out(err_sub_out),
		.exceptionFlags(err_exc)
	);
	wire [RECW - 1:0] mul_ae_out;
	wire [4:0] mul_ae_exc;
	localparam [0:0] sv2v_uu_MUL_AE_ext_control_0 = 1'sb0;
	mulRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) MUL_AE(
		.control(sv2v_uu_MUL_AE_ext_control_0),
		.a(alpha),
		.b(err_sub_out),
		.roundingMode(RM_RNE),
		.out(mul_ae_out),
		.exceptionFlags(mul_ae_exc)
	);
	wire [RECW - 1:0] sub_back_minus_eps;
	wire [RECW - 1:0] state_out;
	wire [4:0] sub_bme_exc;
	wire [4:0] state_exc;
	localparam [0:0] sv2v_uu_SUB_BME_ext_control_0 = 1'sb0;
	addRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) SUB_BME(
		.control(sv2v_uu_SUB_BME_ext_control_0),
		.subOp(1'b1),
		.a(back_eff),
		.b(eps_i),
		.roundingMode(RM_RNE),
		.out(sub_back_minus_eps),
		.exceptionFlags(sub_bme_exc)
	);
	localparam [0:0] sv2v_uu_FMA_STATE_ext_control_0 = 1'sb0;
	mulAddRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) FMA_STATE(
		.control(sv2v_uu_FMA_STATE_ext_control_0),
		.op(2'b00),
		.a(gamma),
		.b(sub_back_minus_eps),
		.c(x_i),
		.roundingMode(RM_RNE),
		.out(state_out),
		.exceptionFlags(state_exc)
	);
	wire [RECW - 1:0] m_i_bias_scaled;
	wire [RECW - 1:0] m_i_eff;
	wire [RECW - 1:0] weight_out;
	wire [4:0] weight_exc;
	localparam [0:0] sv2v_uu_MUL_BLR_ext_control_0 = 1'sb0;
	mulRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) MUL_BLR(
		.control(sv2v_uu_MUL_BLR_ext_control_0),
		.a(mul_ae_out),
		.b(rec_bias_lr),
		.roundingMode(RM_RNE),
		.out(m_i_bias_scaled),
		.exceptionFlags()
	);
	assign m_i_eff = (j == N ? m_i_bias_scaled : m_i);
	localparam [0:0] sv2v_uu_FMA_W_ext_control_0 = 1'sb0;
	mulAddRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) FMA_W(
		.control(sv2v_uu_FMA_W_ext_control_0),
		.op(2'b00),
		.a(m_i_eff),
		.b(xj_act),
		.c(theta[j]),
		.roundingMode(RM_RNE),
		.out(weight_out),
		.exceptionFlags(weight_exc)
	);
	reg [RECW - 1:0] back_vec_rec [0:N - 1];
	wire [RECW - 1:0] back_mul_out;
	wire [4:0] back_mul_exc;
	localparam [0:0] sv2v_uu_MUL_BACKJ_ext_control_0 = 1'sb0;
	mulRecFN #(
		.expWidth(EXP),
		.sigWidth(SIG)
	) MUL_BACKJ(
		.control(sv2v_uu_MUL_BACKJ_ext_control_0),
		.a(theta[(j < N ? j : 0)]),
		.b(eps_i),
		.roundingMode(RM_RNE),
		.out(back_mul_out),
		.exceptionFlags(back_mul_exc)
	);
	genvar _gv_go_1;
	generate
		for (_gv_go_1 = 0; _gv_go_1 < N; _gv_go_1 = _gv_go_1 + 1) begin : G_BACK_OUT
			localparam go = _gv_go_1;
			hf_rec2f32 u_bof(
				.in_rec(back_vec_rec[go]),
				.out_ieee(back_vec_ieee[((N - 1) - go) * 32+:32])
			);
		end
	endgenerate
	hf_rec2f32 U_XO(
		.in_rec(x_i_eff),
		.out_ieee(x_i_ieee)
	);
	reg [2:0] st;
	reg start_q;
	always @(posedge clk or negedge rst_n)
		if (!rst_n)
			start_q <= 1'b0;
		else
			start_q <= start_tick;
	wire start_edge = start_tick & ~start_q;
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			st <= 3'd0;
			j <= 1'sb0;
			r <= 1'sb0;
			busy_o <= 1'b0;
			done_o <= 1'b0;
			back_vec_valid_o <= 1'b0;
			mu_acc <= rec_zero;
			eps_i <= rec_zero;
			m_i <= rec_zero;
			back_sum <= rec_zero;
			begin : sv2v_autoblock_1
				reg signed [31:0] k;
				for (k = 0; k < N; k = k + 1)
					theta[k] <= theta_preset_rec[k];
			end
			theta[N] <= theta_bias_init;
			begin : sv2v_autoblock_2
				reg signed [31:0] k;
				for (k = 0; k < N; k = k + 1)
					x_col_ieee[k] <= 32'h00000000;
			end
			begin : sv2v_autoblock_3
				reg signed [31:0] k;
				for (k = 0; k < N; k = k + 1)
					back_vec_rec[k] <= rec_zero;
			end
			x_i <= x_i_init_rec;
		end
		else if (state_reset_i) begin
			st <= 3'd0;
			j <= 1'sb0;
			r <= 1'sb0;
			busy_o <= 1'b0;
			done_o <= 1'b0;
			back_vec_valid_o <= 1'b0;
			mu_acc <= rec_zero;
			eps_i <= rec_zero;
			m_i <= rec_zero;
			back_sum <= rec_zero;
			begin : sv2v_autoblock_4
				reg signed [31:0] k;
				for (k = 0; k < N; k = k + 1)
					x_col_ieee[k] <= 32'h00000000;
			end
			begin : sv2v_autoblock_5
				reg signed [31:0] k;
				for (k = 0; k < N; k = k + 1)
					back_vec_rec[k] <= rec_zero;
			end
			x_i <= x_i_init_rec;
		end
		else begin
			done_o <= 1'b0;
			back_vec_valid_o <= 1'b0;
			(* full_case, parallel_case *)
			case (st)
				3'd0: begin
					busy_o <= 1'b0;
					if (start_edge) begin
						busy_o <= 1'b1;
						mu_acc <= rec_zero;
						back_sum <= rec_zero;
						j <= 1'sb0;
						r <= 1'sb0;
						begin : sv2v_autoblock_6
							reg signed [31:0] k;
							for (k = 0; k < N; k = k + 1)
								x_col_ieee[k] <= x_vec_ieee[((N - 1) - k) * 32+:32];
						end
						st <= 3'd1;
					end
				end
				3'd1: begin
					mu_acc <= pred_mac_out;
					if (j == (N_EFF - 1))
						st <= 3'd2;
					else
						j <= j + 1;
				end
				3'd2: begin
					eps_i <= err_sub_out;
					m_i <= mul_ae_out;
					r <= 1'sb0;
					back_sum <= rec_zero;
					st <= 3'd3;
				end
				3'd3: begin
					back_sum <= back_acc_out;
					if (r == (M - 1)) begin
						j <= 1'sb0;
						st <= 3'd4;
					end
					else
						r <= r + 1;
				end
				3'd4: begin
					if (j < N)
						back_vec_rec[j] <= back_mul_out;
					if (j == (N - 1)) begin
						back_vec_valid_o <= 1'b1;
						j <= 1'sb0;
						st <= 3'd5;
					end
					else
						j <= j + 1;
				end
				3'd5: begin
					if (FREEZE_BIAS && (j == N))
						theta[j] <= theta[j];
					else
						theta[j] <= weight_out;
					if (j == (N_EFF - 1))
						st <= 3'd6;
					else
						j <= j + 1;
				end
				3'd6: begin
					if (CLAMP_HARD && x_set_en)
						x_i <= x_obs;
					else
						x_i <= state_out;
					busy_o <= 1'b0;
					done_o <= 1'b1;
					st <= 3'd0;
				end
			endcase
		end
endmodule
`default_nettype wire
module pc_layer (
	clk,
	rst_n,
	start_tick,
	state_reset_i,
	busy_o,
	done_o,
	alpha_ieee,
	gamma_ieee,
	x_set_en_vec,
	x_obs_ieee_vec,
	x_up_ieee,
	back_from_down_ieee,
	back_up_valid_o,
	back_matrix_kn_ieee,
	back_matrix_nk_ieee,
	x_state_ieee
);
	parameter signed [31:0] K = 256;
	parameter signed [31:0] N = 256;
	parameter signed [31:0] M = 256;
	parameter signed [31:0] EXP = 8;
	parameter signed [31:0] SIG = 24;
	parameter [0:0] CLAMP_HARD_THIS_LAYER = 1'b0;
	parameter [2:0] ACT_THIS_LAYER = 3'd1;
	parameter [((K * N) * 32) - 1:0] THETA_PRESET_IEEE_PER_NEURON = {K {{N {32'h00000000}}}};
	parameter [31:0] X_INIT_IEEE_THIS_LAYER = 32'h00000000;
	input wire clk;
	input wire rst_n;
	input wire start_tick;
	input wire state_reset_i;
	output wire busy_o;
	output wire done_o;
	input wire [31:0] alpha_ieee;
	input wire [31:0] gamma_ieee;
	input wire [K - 1:0] x_set_en_vec;
	input wire [(K * 32) - 1:0] x_obs_ieee_vec;
	input wire [(N * 32) - 1:0] x_up_ieee;
	input wire [((M * K) * 32) - 1:0] back_from_down_ieee;
	output wire back_up_valid_o;
	output wire [((K * N) * 32) - 1:0] back_matrix_kn_ieee;
	output wire [((N * K) * 32) - 1:0] back_matrix_nk_ieee;
	output wire [(K * 32) - 1:0] x_state_ieee;
	wire [K - 1:0] busy_vec;
	wire [K - 1:0] done_vec;
	wire [K - 1:0] back_valid_vec;
	wire [31:0] x_i_ieee [0:K - 1];
	reg start_q;
	wire start_edge;
	always @(posedge clk or negedge rst_n)
		if (!rst_n)
			start_q <= 1'b0;
		else
			start_q <= start_tick;
	assign start_edge = start_tick & ~start_q;
	reg [K - 1:0] done_latched;
	always @(posedge clk or negedge rst_n)
		if (!rst_n)
			done_latched <= 1'sb0;
		else if (start_edge)
			done_latched <= 1'sb0;
		else
			done_latched <= done_latched | done_vec;
	reg done_all_q;
	wire done_all_now = &done_latched;
	always @(posedge clk or negedge rst_n)
		if (!rst_n)
			done_all_q <= 1'b0;
		else
			done_all_q <= done_all_now;
	wire done_layer_pulse = done_all_now & ~done_all_q;
	reg [K - 1:0] back_valid_latched;
	always @(posedge clk or negedge rst_n)
		if (!rst_n)
			back_valid_latched <= 1'sb0;
		else if (start_edge)
			back_valid_latched <= 1'sb0;
		else
			back_valid_latched <= back_valid_latched | back_valid_vec;
	assign back_up_valid_o = &back_valid_latched;
	genvar _gv_gi_2;
	genvar _gv_gj_1;
	genvar _gv_gr_1;
	generate
		for (_gv_gi_2 = 0; _gv_gi_2 < K; _gv_gi_2 = _gv_gi_2 + 1) begin : G_NEURON
			localparam gi = _gv_gi_2;
			wire [(M * 32) - 1:0] back_in_ieee_i;
			for (_gv_gr_1 = 0; _gv_gr_1 < M; _gv_gr_1 = _gv_gr_1 + 1) begin : G_FAN_DOWN_COL
				localparam gr = _gv_gr_1;
				assign back_in_ieee_i[((M - 1) - gr) * 32+:32] = back_from_down_ieee[((((M - 1) - gr) * K) + ((K - 1) - gi)) * 32+:32];
			end
			wire [(N * 32) - 1:0] back_vec_ieee_i;
			wire [(N * 32) - 1:0] theta_row_ieee;
			genvar _gv_tj_1;
			for (_gv_tj_1 = 0; _gv_tj_1 < N; _gv_tj_1 = _gv_tj_1 + 1) begin : G_THETA_ROW
				localparam tj = _gv_tj_1;
				assign theta_row_ieee[((N - 1) - tj) * 32+:32] = THETA_PRESET_IEEE_PER_NEURON[((((K - 1) - gi) * N) + ((N - 1) - tj)) * 32+:32];
			end
			neuron_core_single_back #(
				.CLAMP_HARD(CLAMP_HARD_THIS_LAYER),
				.ACT_KIND(ACT_THIS_LAYER),
				.N(N),
				.M(M),
				.EXP(EXP),
				.SIG(SIG),
				.X_I_INIT_IEEE(X_INIT_IEEE_THIS_LAYER),
				.FREEZE_BIAS(1'b0)
			) u_core(
				.clk(clk),
				.rst_n(rst_n),
				.start_tick(start_tick),
				.state_reset_i(state_reset_i),
				.busy_o(busy_vec[gi]),
				.done_o(done_vec[gi]),
				.alpha_ieee(alpha_ieee),
				.gamma_ieee(gamma_ieee),
				.x_set_en(x_set_en_vec[gi]),
				.x_obs_ieee(x_obs_ieee_vec[((K - 1) - gi) * 32+:32]),
				.x_vec_ieee(x_up_ieee),
				.back_in_ieee(back_in_ieee_i),
				.theta_preset_ieee(theta_row_ieee),
				.x_i_ieee(x_i_ieee[gi]),
				.back_vec_valid_o(back_valid_vec[gi]),
				.back_vec_ieee(back_vec_ieee_i)
			);
			for (_gv_gj_1 = 0; _gv_gj_1 < N; _gv_gj_1 = _gv_gj_1 + 1) begin : G_ROW_ASSIGN
				localparam gj = _gv_gj_1;
				assign back_matrix_kn_ieee[((((K - 1) - gi) * N) + ((N - 1) - gj)) * 32+:32] = back_vec_ieee_i[((N - 1) - gj) * 32+:32];
			end
		end
	endgenerate
	genvar _gv_gtn_1;
	genvar _gv_gtk_1;
	generate
		for (_gv_gtn_1 = 0; _gv_gtn_1 < N; _gv_gtn_1 = _gv_gtn_1 + 1) begin : G_TRANSPOSE
			localparam gtn = _gv_gtn_1;
			for (_gv_gtk_1 = 0; _gv_gtk_1 < K; _gv_gtk_1 = _gv_gtk_1 + 1) begin : G_T_COL
				localparam gtk = _gv_gtk_1;
				assign back_matrix_nk_ieee[((((N - 1) - gtn) * K) + ((K - 1) - gtk)) * 32+:32] = back_matrix_kn_ieee[((((K - 1) - gtk) * N) + ((N - 1) - gtn)) * 32+:32];
			end
		end
	endgenerate
	assign busy_o = |busy_vec;
	assign done_o = done_layer_pulse;
	genvar _gv_gx_2;
	generate
		for (_gv_gx_2 = 0; _gv_gx_2 < K; _gv_gx_2 = _gv_gx_2 + 1) begin : genblk3
			localparam gx = _gv_gx_2;
			assign x_state_ieee[((K - 1) - gx) * 32+:32] = x_i_ieee[gx];
		end
	endgenerate
endmodule
`default_nettype none
module pc_network_nlayer (
	clk,
	rst_n,
	start_tick,
	state_reset_i,
	alpha_ieee,
	gamma_ieee,
	x_set_en_all,
	x_obs_flat_all,
	busy_o,
	done_o,
	x_state_flat_all
);
	parameter signed [31:0] NUM_LAYERS = 3;
	parameter signed [31:0] MAX_K = 8;
	parameter signed [(NUM_LAYERS * 32) - 1:0] K_LUT = 96'h000000030000000800000002;
	parameter [NUM_LAYERS - 1:0] REG_BACK_LUT = {NUM_LAYERS {1'b1}};
	parameter signed [31:0] M0 = 0;
	parameter [(NUM_LAYERS * 3) - 1:0] ACT_LUT = {NUM_LAYERS {3'd1}};
	parameter [((K_LUT[(NUM_LAYERS - 1) * 32+:32] * K_LUT[(NUM_LAYERS - 2) * 32+:32]) * 32) - 1:0] THETA_L0_PARAM = {K_LUT[(NUM_LAYERS - 1) * 32+:32] {{K_LUT[(NUM_LAYERS - 2) * 32+:32] {32'h00000000}}}};
	parameter [((K_LUT[(NUM_LAYERS - 2) * 32+:32] * K_LUT[(NUM_LAYERS - 3) * 32+:32]) * 32) - 1:0] THETA_L1_PARAM = {K_LUT[(NUM_LAYERS - 2) * 32+:32] {{K_LUT[(NUM_LAYERS - 3) * 32+:32] {32'h00000000}}}};
	parameter signed [31:0] THETA_L2_WIDTH = 32;
	parameter [((K_LUT[(NUM_LAYERS - 3) * 32+:32] * THETA_L2_WIDTH) * 32) - 1:0] THETA_L2_PARAM = {K_LUT[(NUM_LAYERS - 3) * 32+:32] {{THETA_L2_WIDTH {32'h00000000}}}};
	parameter signed [31:0] EXP = 8;
	parameter signed [31:0] SIG = 24;
	input wire clk;
	input wire rst_n;
	input wire start_tick;
	input wire state_reset_i;
	input wire [31:0] alpha_ieee;
	input wire [31:0] gamma_ieee;
	input wire [(NUM_LAYERS * MAX_K) - 1:0] x_set_en_all;
	input wire [(NUM_LAYERS * (32 * MAX_K)) - 1:0] x_obs_flat_all;
	output wire busy_o;
	output wire done_o;
	output wire [(NUM_LAYERS * (32 * MAX_K)) - 1:0] x_state_flat_all;
	wire [NUM_LAYERS - 1:0] busy_vec;
	wire [NUM_LAYERS - 1:0] done_vec;
	wire [NUM_LAYERS - 1:0] back_valid_vec;
	wire [31:0] x_state_global [0:NUM_LAYERS - 1][0:MAX_K - 1];
	wire [31:0] back_kn_global [0:NUM_LAYERS - 1][0:MAX_K - 1][0:MAX_K - 1];
	wire [31:0] back_nk_global [0:NUM_LAYERS - 1][0:MAX_K - 1][0:MAX_K - 1];
	localparam signed [31:0] M0_EFF = (M0 > 0 ? M0 : 1);
	wire start_tick_int;
	genvar _gv_ul_1;
	function automatic signed [31:0] sv2v_cast_32_signed;
		input reg signed [31:0] inp;
		sv2v_cast_32_signed = inp;
	endfunction
	generate
		for (_gv_ul_1 = 0; _gv_ul_1 < NUM_LAYERS; _gv_ul_1 = _gv_ul_1 + 1) begin : G_LAYER
			localparam ul = _gv_ul_1;
			localparam signed [31:0] K_CUR = K_LUT[((NUM_LAYERS - 1) - ul) * 32+:32];
			localparam signed [31:0] N_CUR = (NUM_LAYERS == 1 ? K_LUT[(NUM_LAYERS - 1) * 32+:32] : (ul == (NUM_LAYERS - 1) ? K_LUT[((NUM_LAYERS - 1) - (NUM_LAYERS - 2)) * 32+:32] : K_LUT[((NUM_LAYERS - 1) - (ul + 1)) * 32+:32]));
			localparam signed [31:0] M_CUR = (ul == 0 ? M0_EFF : K_LUT[((NUM_LAYERS - 1) - (ul - 1)) * 32+:32]);
			localparam [0:0] CLAMP_HARD_THIS = 1'b1;
			localparam [2:0] ACT_THIS = ACT_LUT[((NUM_LAYERS - 1) - ul) * 3+:3];
			wire [K_CUR - 1:0] x_set_en_vec_l;
			wire [(K_CUR * 32) - 1:0] x_obs_ieee_vec_l;
			wire [(N_CUR * 32) - 1:0] x_up_l;
			wire [((M_CUR * K_CUR) * 32) - 1:0] back_from_down_l;
			wire [((K_CUR * N_CUR) * 32) - 1:0] back_kn_l;
			wire [((N_CUR * K_CUR) * 32) - 1:0] back_nk_l;
			wire [(K_CUR * 32) - 1:0] x_state_l;
			genvar _gv_i_2;
			for (_gv_i_2 = 0; _gv_i_2 < K_CUR; _gv_i_2 = _gv_i_2 + 1) begin : G_CLAMP_IMPORT
				localparam i = _gv_i_2;
				assign x_set_en_vec_l[i] = x_set_en_all[(ul * MAX_K) + i];
				assign x_obs_ieee_vec_l[((sv2v_cast_32_signed(K_LUT[((NUM_LAYERS - 1) - _gv_ul_1) * 32+:32]) - 1) - i) * 32+:32] = x_obs_flat_all[(ul * (32 * MAX_K)) + (32 * i)+:32];
			end
			if (NUM_LAYERS == 1) begin : G_SINGLE_PRESYN
				genvar _gv_j_1;
				for (_gv_j_1 = 0; _gv_j_1 < N_CUR; _gv_j_1 = _gv_j_1 + 1) begin : genblk1
					localparam j = _gv_j_1;
					assign x_up_l[((sv2v_cast_32_signed((NUM_LAYERS == 1 ? K_LUT[(NUM_LAYERS - 1) * 32+:32] : (_gv_ul_1 == (NUM_LAYERS - 1) ? K_LUT[((NUM_LAYERS - 1) - (NUM_LAYERS - 2)) * 32+:32] : K_LUT[((NUM_LAYERS - 1) - (_gv_ul_1 + 1)) * 32+:32]))) - 1) - j) * 32+:32] = 32'h00000000;
				end
			end
			else if (ul == (NUM_LAYERS - 1)) begin : G_TOP_PRESYN
				genvar _gv_j_2;
				for (_gv_j_2 = 0; _gv_j_2 < N_CUR; _gv_j_2 = _gv_j_2 + 1) begin : genblk1
					localparam j = _gv_j_2;
					assign x_up_l[((sv2v_cast_32_signed((NUM_LAYERS == 1 ? K_LUT[(NUM_LAYERS - 1) * 32+:32] : (_gv_ul_1 == (NUM_LAYERS - 1) ? K_LUT[((NUM_LAYERS - 1) - (NUM_LAYERS - 2)) * 32+:32] : K_LUT[((NUM_LAYERS - 1) - (_gv_ul_1 + 1)) * 32+:32]))) - 1) - j) * 32+:32] = 32'h00000000;
				end
			end
			else begin : G_MID_PRESYN
				genvar _gv_j_3;
				for (_gv_j_3 = 0; _gv_j_3 < N_CUR; _gv_j_3 = _gv_j_3 + 1) begin : genblk1
					localparam j = _gv_j_3;
					assign x_up_l[((sv2v_cast_32_signed((NUM_LAYERS == 1 ? K_LUT[(NUM_LAYERS - 1) * 32+:32] : (_gv_ul_1 == (NUM_LAYERS - 1) ? K_LUT[((NUM_LAYERS - 1) - (NUM_LAYERS - 2)) * 32+:32] : K_LUT[((NUM_LAYERS - 1) - (_gv_ul_1 + 1)) * 32+:32]))) - 1) - j) * 32+:32] = x_state_global[ul + 1][j];
				end
			end
			if (ul == 0) begin : G_BOTTOM_BACK
				genvar _gv_r_1;
				for (_gv_r_1 = 0; _gv_r_1 < M_CUR; _gv_r_1 = _gv_r_1 + 1) begin : genblk1
					localparam r = _gv_r_1;
					genvar _gv_c_1;
					for (_gv_c_1 = 0; _gv_c_1 < K_CUR; _gv_c_1 = _gv_c_1 + 1) begin : genblk1
						localparam c = _gv_c_1;
						assign back_from_down_l[((((sv2v_cast_32_signed((_gv_ul_1 == 0 ? M0_EFF : K_LUT[((NUM_LAYERS - 1) - (_gv_ul_1 - 1)) * 32+:32])) - 1) - r) * sv2v_cast_32_signed(K_LUT[((NUM_LAYERS - 1) - _gv_ul_1) * 32+:32])) + ((sv2v_cast_32_signed(K_LUT[((NUM_LAYERS - 1) - _gv_ul_1) * 32+:32]) - 1) - c)) * 32+:32] = 32'h00000000;
					end
				end
			end
			else begin : G_UPPER_BACK
				genvar _gv_r_2;
				for (_gv_r_2 = 0; _gv_r_2 < M_CUR; _gv_r_2 = _gv_r_2 + 1) begin : genblk1
					localparam r = _gv_r_2;
					genvar _gv_c_2;
					for (_gv_c_2 = 0; _gv_c_2 < K_CUR; _gv_c_2 = _gv_c_2 + 1) begin : genblk1
						localparam c = _gv_c_2;
						assign back_from_down_l[((((sv2v_cast_32_signed((_gv_ul_1 == 0 ? M0_EFF : K_LUT[((NUM_LAYERS - 1) - (_gv_ul_1 - 1)) * 32+:32])) - 1) - r) * sv2v_cast_32_signed(K_LUT[((NUM_LAYERS - 1) - _gv_ul_1) * 32+:32])) + ((sv2v_cast_32_signed(K_LUT[((NUM_LAYERS - 1) - _gv_ul_1) * 32+:32]) - 1) - c)) * 32+:32] = back_nk_global[ul - 1][c][r];
					end
				end
			end
			localparam [31:0] X_INIT_SEED = 32'h3a83126f;
			if (ul == 0) begin : G_LAYER_INST_L0
				pc_layer #(
					.K(K_CUR),
					.N(N_CUR),
					.M(M_CUR),
					.EXP(EXP),
					.SIG(SIG),
					.CLAMP_HARD_THIS_LAYER(CLAMP_HARD_THIS),
					.ACT_THIS_LAYER(ACT_THIS),
					.THETA_PRESET_IEEE_PER_NEURON(THETA_L0_PARAM),
					.X_INIT_IEEE_THIS_LAYER(X_INIT_SEED)
				) L(
					.clk(clk),
					.rst_n(rst_n),
					.start_tick(start_tick_int),
					.state_reset_i(state_reset_i),
					.busy_o(busy_vec[ul]),
					.done_o(done_vec[ul]),
					.alpha_ieee(alpha_ieee),
					.gamma_ieee(gamma_ieee),
					.x_set_en_vec(x_set_en_vec_l),
					.x_obs_ieee_vec(x_obs_ieee_vec_l),
					.x_up_ieee(x_up_l),
					.back_from_down_ieee(back_from_down_l),
					.back_up_valid_o(back_valid_vec[ul]),
					.back_matrix_kn_ieee(back_kn_l),
					.back_matrix_nk_ieee(back_nk_l),
					.x_state_ieee(x_state_l)
				);
			end
			else if (ul == 1) begin : G_LAYER_INST_L1
				pc_layer #(
					.K(K_CUR),
					.N(N_CUR),
					.M(M_CUR),
					.EXP(EXP),
					.SIG(SIG),
					.CLAMP_HARD_THIS_LAYER(CLAMP_HARD_THIS),
					.ACT_THIS_LAYER(ACT_THIS),
					.THETA_PRESET_IEEE_PER_NEURON(THETA_L1_PARAM),
					.X_INIT_IEEE_THIS_LAYER(X_INIT_SEED)
				) L(
					.clk(clk),
					.rst_n(rst_n),
					.start_tick(start_tick_int),
					.state_reset_i(state_reset_i),
					.busy_o(busy_vec[ul]),
					.done_o(done_vec[ul]),
					.alpha_ieee(alpha_ieee),
					.gamma_ieee(gamma_ieee),
					.x_set_en_vec(x_set_en_vec_l),
					.x_obs_ieee_vec(x_obs_ieee_vec_l),
					.x_up_ieee(x_up_l),
					.back_from_down_ieee(back_from_down_l),
					.back_up_valid_o(back_valid_vec[ul]),
					.back_matrix_kn_ieee(back_kn_l),
					.back_matrix_nk_ieee(back_nk_l),
					.x_state_ieee(x_state_l)
				);
			end
			else if ((ul == 2) && (NUM_LAYERS > 3)) begin : G_LAYER_INST_L2
				pc_layer #(
					.K(K_CUR),
					.N(N_CUR),
					.M(M_CUR),
					.EXP(EXP),
					.SIG(SIG),
					.CLAMP_HARD_THIS_LAYER(CLAMP_HARD_THIS),
					.ACT_THIS_LAYER(ACT_THIS),
					.THETA_PRESET_IEEE_PER_NEURON(THETA_L2_PARAM),
					.X_INIT_IEEE_THIS_LAYER(X_INIT_SEED)
				) L(
					.clk(clk),
					.rst_n(rst_n),
					.start_tick(start_tick_int),
					.state_reset_i(state_reset_i),
					.busy_o(busy_vec[ul]),
					.done_o(done_vec[ul]),
					.alpha_ieee(alpha_ieee),
					.gamma_ieee(gamma_ieee),
					.x_set_en_vec(x_set_en_vec_l),
					.x_obs_ieee_vec(x_obs_ieee_vec_l),
					.x_up_ieee(x_up_l),
					.back_from_down_ieee(back_from_down_l),
					.back_up_valid_o(back_valid_vec[ul]),
					.back_matrix_kn_ieee(back_kn_l),
					.back_matrix_nk_ieee(back_nk_l),
					.x_state_ieee(x_state_l)
				);
			end
			else begin : G_LAYER_INST_LX
				pc_layer #(
					.K(K_CUR),
					.N(N_CUR),
					.M(M_CUR),
					.EXP(EXP),
					.SIG(SIG),
					.CLAMP_HARD_THIS_LAYER(CLAMP_HARD_THIS),
					.ACT_THIS_LAYER(ACT_THIS),
					.X_INIT_IEEE_THIS_LAYER(X_INIT_SEED)
				) L(
					.clk(clk),
					.rst_n(rst_n),
					.start_tick(start_tick_int),
					.state_reset_i(state_reset_i),
					.busy_o(busy_vec[ul]),
					.done_o(done_vec[ul]),
					.alpha_ieee(alpha_ieee),
					.gamma_ieee(gamma_ieee),
					.x_set_en_vec(x_set_en_vec_l),
					.x_obs_ieee_vec(x_obs_ieee_vec_l),
					.x_up_ieee(x_up_l),
					.back_from_down_ieee(back_from_down_l),
					.back_up_valid_o(back_valid_vec[ul]),
					.back_matrix_kn_ieee(back_kn_l),
					.back_matrix_nk_ieee(back_nk_l),
					.x_state_ieee(x_state_l)
				);
			end
			genvar _gv_i2_1;
			for (_gv_i2_1 = 0; _gv_i2_1 < K_CUR; _gv_i2_1 = _gv_i2_1 + 1) begin : G_STATE_EXPORT
				localparam i2 = _gv_i2_1;
				assign x_state_global[ul][i2] = x_state_l[((sv2v_cast_32_signed(K_LUT[((NUM_LAYERS - 1) - _gv_ul_1) * 32+:32]) - 1) - i2) * 32+:32];
				assign x_state_flat_all[(ul * (32 * MAX_K)) + (32 * i2)+:32] = x_state_l[((sv2v_cast_32_signed(K_LUT[((NUM_LAYERS - 1) - _gv_ul_1) * 32+:32]) - 1) - i2) * 32+:32];
			end
			genvar _gv_i2z_1;
			for (_gv_i2z_1 = K_CUR; _gv_i2z_1 < MAX_K; _gv_i2z_1 = _gv_i2z_1 + 1) begin : G_STATE_PAD_EXPORT
				localparam i2z = _gv_i2z_1;
				assign x_state_flat_all[(ul * (32 * MAX_K)) + (32 * i2z)+:32] = 32'h00000000;
			end
			genvar _gv_i3_1;
			for (_gv_i3_1 = 0; _gv_i3_1 < K_CUR; _gv_i3_1 = _gv_i3_1 + 1) begin : G_KN_EXPORT_I
				localparam i3 = _gv_i3_1;
				genvar _gv_j3_1;
				for (_gv_j3_1 = 0; _gv_j3_1 < N_CUR; _gv_j3_1 = _gv_j3_1 + 1) begin : G_KN_EXPORT_J
					localparam j3 = _gv_j3_1;
					assign back_kn_global[ul][i3][j3] = back_kn_l[((((sv2v_cast_32_signed(K_LUT[((NUM_LAYERS - 1) - _gv_ul_1) * 32+:32]) - 1) - i3) * sv2v_cast_32_signed((NUM_LAYERS == 1 ? K_LUT[(NUM_LAYERS - 1) * 32+:32] : (_gv_ul_1 == (NUM_LAYERS - 1) ? K_LUT[((NUM_LAYERS - 1) - (NUM_LAYERS - 2)) * 32+:32] : K_LUT[((NUM_LAYERS - 1) - (_gv_ul_1 + 1)) * 32+:32])))) + ((sv2v_cast_32_signed((NUM_LAYERS == 1 ? K_LUT[(NUM_LAYERS - 1) * 32+:32] : (_gv_ul_1 == (NUM_LAYERS - 1) ? K_LUT[((NUM_LAYERS - 1) - (NUM_LAYERS - 2)) * 32+:32] : K_LUT[((NUM_LAYERS - 1) - (_gv_ul_1 + 1)) * 32+:32]))) - 1) - j3)) * 32+:32];
				end
			end
			genvar _gv_j4_1;
			for (_gv_j4_1 = 0; _gv_j4_1 < N_CUR; _gv_j4_1 = _gv_j4_1 + 1) begin : G_NK_EXPORT_J
				localparam j4 = _gv_j4_1;
				genvar _gv_i4_1;
				for (_gv_i4_1 = 0; _gv_i4_1 < K_CUR; _gv_i4_1 = _gv_i4_1 + 1) begin : G_NK_EXPORT_I
					localparam i4 = _gv_i4_1;
					assign back_nk_global[ul][j4][i4] = back_nk_l[((((sv2v_cast_32_signed((NUM_LAYERS == 1 ? K_LUT[(NUM_LAYERS - 1) * 32+:32] : (_gv_ul_1 == (NUM_LAYERS - 1) ? K_LUT[((NUM_LAYERS - 1) - (NUM_LAYERS - 2)) * 32+:32] : K_LUT[((NUM_LAYERS - 1) - (_gv_ul_1 + 1)) * 32+:32]))) - 1) - j4) * sv2v_cast_32_signed(K_LUT[((NUM_LAYERS - 1) - _gv_ul_1) * 32+:32])) + ((sv2v_cast_32_signed(K_LUT[((NUM_LAYERS - 1) - _gv_ul_1) * 32+:32]) - 1) - i4)) * 32+:32];
				end
			end
		end
	endgenerate
	reg start_q_int;
	always @(posedge clk or negedge rst_n)
		if (!rst_n)
			start_q_int <= 1'b0;
		else
			start_q_int <= start_tick_int;
	wire start_edge_int = start_tick_int & ~start_q_int;
	reg [NUM_LAYERS - 1:0] done_latched;
	always @(posedge clk or negedge rst_n)
		if (!rst_n)
			done_latched <= 1'sb0;
		else if (start_edge_int)
			done_latched <= 1'sb0;
		else
			done_latched <= done_latched | done_vec;
	reg done_q_net;
	wire done_all_now_net = &done_latched;
	always @(posedge clk or negedge rst_n)
		if (!rst_n)
			done_q_net <= 1'b0;
		else
			done_q_net <= done_all_now_net;
	wire done_net_pulse = done_all_now_net & ~done_q_net;
	reg tb_start_q;
	always @(posedge clk or negedge rst_n)
		if (!rst_n)
			tb_start_q <= 1'b0;
		else
			tb_start_q <= start_tick;
	wire tb_start_edge = start_tick & ~tb_start_q;
	reg start_req;
	reg cooldown;
	always @(posedge clk or negedge rst_n)
		if (!rst_n)
			start_req <= 1'b0;
		else begin
			if (tb_start_edge)
				start_req <= 1'b1;
			if ((start_req && ~(|busy_vec)) && !cooldown)
				start_req <= 1'b0;
		end
	always @(posedge clk or negedge rst_n)
		if (!rst_n)
			cooldown <= 1'b0;
		else
			cooldown <= done_net_pulse;
	wire ready = ~(|busy_vec) & ~cooldown;
	wire start_fire = start_req & ready;
	assign start_tick_int = start_fire;
	assign busy_o = |busy_vec;
	assign done_o = done_net_pulse;
endmodule
`default_nettype wire
`default_nettype none
module online_pc_engine_top (
	clk,
	rst_n,
	start_i,
	tick_count_i,
	alpha_ieee_i,
	gamma_ieee_i,
	clamp_top_i,
	clamp_bottom_i,
	reset_state_i,
	top_obs_flat_i,
	bottom_obs_flat_i,
	busy_o,
	done_o,
	bottom_state_flat_o,
	x_state_flat_all_o
);
	reg _sv2v_0;
	parameter signed [31:0] NUM_LAYERS = 3;
	parameter signed [31:0] MAX_K = 8;
	parameter signed [(NUM_LAYERS * 32) - 1:0] K_LUT = 96'h000000020000000300000002;
	parameter signed [31:0] M0 = 0;
	parameter [(NUM_LAYERS * 3) - 1:0] ACT_LUT = 9'h008;
	parameter [((K_LUT[(NUM_LAYERS - 1) * 32+:32] * K_LUT[(NUM_LAYERS - 2) * 32+:32]) * 32) - 1:0] THETA_L0_PARAM = {K_LUT[(NUM_LAYERS - 1) * 32+:32] {{K_LUT[(NUM_LAYERS - 2) * 32+:32] {32'h00000000}}}};
	parameter [((K_LUT[(NUM_LAYERS - 2) * 32+:32] * K_LUT[(NUM_LAYERS - 3) * 32+:32]) * 32) - 1:0] THETA_L1_PARAM = {K_LUT[(NUM_LAYERS - 2) * 32+:32] {{K_LUT[(NUM_LAYERS - 3) * 32+:32] {32'h00000000}}}};
	parameter signed [31:0] THETA_L2_WIDTH = 32;
	parameter [((K_LUT[(NUM_LAYERS - 3) * 32+:32] * THETA_L2_WIDTH) * 32) - 1:0] THETA_L2_PARAM = {K_LUT[(NUM_LAYERS - 3) * 32+:32] {{THETA_L2_WIDTH {32'h00000000}}}};
	parameter signed [31:0] TICK_COUNT_W = 16;
	parameter signed [31:0] EXP = 8;
	parameter signed [31:0] SIG = 24;
	input wire clk;
	input wire rst_n;
	input wire start_i;
	input wire [TICK_COUNT_W - 1:0] tick_count_i;
	input wire [31:0] alpha_ieee_i;
	input wire [31:0] gamma_ieee_i;
	input wire clamp_top_i;
	input wire clamp_bottom_i;
	input wire reset_state_i;
	input wire [(32 * MAX_K) - 1:0] top_obs_flat_i;
	input wire [(32 * MAX_K) - 1:0] bottom_obs_flat_i;
	output wire busy_o;
	output reg done_o;
	output wire [(32 * MAX_K) - 1:0] bottom_state_flat_o;
	output wire [(NUM_LAYERS * (32 * MAX_K)) - 1:0] x_state_flat_all_o;
	localparam signed [31:0] TOP_LAYER = NUM_LAYERS - 1;
	reg [2:0] state_q;
	reg [2:0] state_d;
	reg [TICK_COUNT_W - 1:0] ticks_left_q;
	reg [TICK_COUNT_W - 1:0] ticks_left_d;
	reg [31:0] alpha_q;
	reg [31:0] gamma_q;
	reg clamp_top_q;
	reg clamp_bottom_q;
	reg [(32 * MAX_K) - 1:0] top_obs_q;
	reg [(32 * MAX_K) - 1:0] bottom_obs_q;
	reg net_start_tick;
	reg net_state_reset;
	wire net_busy;
	wire net_done;
	reg [(NUM_LAYERS * MAX_K) - 1:0] x_set_en_all;
	reg [(NUM_LAYERS * (32 * MAX_K)) - 1:0] x_obs_flat_all;
	wire [(NUM_LAYERS * (32 * MAX_K)) - 1:0] x_state_flat_all;
	always @(*) begin
		if (_sv2v_0)
			;
		x_set_en_all = 1'sb0;
		x_obs_flat_all = 1'sb0;
		if (clamp_top_q) begin
			x_obs_flat_all[TOP_LAYER * (32 * MAX_K)+:32 * MAX_K] = top_obs_q;
			begin : sv2v_autoblock_1
				reg signed [31:0] i;
				for (i = 0; i < K_LUT[((NUM_LAYERS - 1) - TOP_LAYER) * 32+:32]; i = i + 1)
					x_set_en_all[(TOP_LAYER * MAX_K) + i] = 1'b1;
			end
		end
		if (clamp_bottom_q) begin
			x_obs_flat_all[0+:32 * MAX_K] = bottom_obs_q;
			begin : sv2v_autoblock_2
				reg signed [31:0] i;
				for (i = 0; i < K_LUT[(NUM_LAYERS - 1) * 32+:32]; i = i + 1)
					x_set_en_all[0 + i] = 1'b1;
			end
		end
	end
	pc_network_nlayer #(
		.NUM_LAYERS(NUM_LAYERS),
		.MAX_K(MAX_K),
		.K_LUT(K_LUT),
		.M0(M0),
		.ACT_LUT(ACT_LUT),
		.THETA_L0_PARAM(THETA_L0_PARAM),
		.THETA_L1_PARAM(THETA_L1_PARAM),
		.THETA_L2_WIDTH(THETA_L2_WIDTH),
		.THETA_L2_PARAM(THETA_L2_PARAM),
		.EXP(EXP),
		.SIG(SIG)
	) u_net(
		.clk(clk),
		.rst_n(rst_n),
		.start_tick(net_start_tick),
		.state_reset_i(net_state_reset),
		.alpha_ieee(alpha_q),
		.gamma_ieee(gamma_q),
		.x_set_en_all(x_set_en_all),
		.x_obs_flat_all(x_obs_flat_all),
		.busy_o(net_busy),
		.done_o(net_done),
		.x_state_flat_all(x_state_flat_all)
	);
	always @(*) begin
		if (_sv2v_0)
			;
		state_d = state_q;
		ticks_left_d = ticks_left_q;
		net_start_tick = 1'b0;
		net_state_reset = 1'b0;
		done_o = 1'b0;
		(* full_case, parallel_case *)
		case (state_q)
			3'd0:
				if (start_i && (tick_count_i != {TICK_COUNT_W {1'sb0}})) begin
					state_d = (reset_state_i ? 3'd1 : 3'd2);
					ticks_left_d = tick_count_i;
				end
				else if (start_i)
					state_d = (reset_state_i ? 3'd1 : 3'd4);
			3'd1: begin
				net_state_reset = 1'b1;
				state_d = (ticks_left_q == {TICK_COUNT_W {1'sb0}} ? 3'd4 : 3'd2);
			end
			3'd2: begin
				net_start_tick = 1'b1;
				state_d = 3'd3;
			end
			3'd3:
				if (net_done) begin
					ticks_left_d = ticks_left_q - {{TICK_COUNT_W - 1 {1'b0}}, 1'b1};
					if (ticks_left_q <= {{TICK_COUNT_W - 1 {1'b0}}, 1'b1})
						state_d = 3'd4;
					else
						state_d = 3'd2;
				end
			3'd4: begin
				done_o = 1'b1;
				state_d = 3'd0;
			end
			default: state_d = 3'd0;
		endcase
	end
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			state_q <= 3'd0;
			ticks_left_q <= 1'sb0;
			alpha_q <= 32'h00000000;
			gamma_q <= 32'h00000000;
			clamp_top_q <= 1'b0;
			clamp_bottom_q <= 1'b0;
			top_obs_q <= 1'sb0;
			bottom_obs_q <= 1'sb0;
		end
		else begin
			state_q <= state_d;
			ticks_left_q <= ticks_left_d;
			if ((state_q == 3'd0) && start_i) begin
				alpha_q <= alpha_ieee_i;
				gamma_q <= gamma_ieee_i;
				clamp_top_q <= clamp_top_i;
				clamp_bottom_q <= clamp_bottom_i;
				top_obs_q <= top_obs_flat_i;
				bottom_obs_q <= bottom_obs_flat_i;
			end
		end
	assign busy_o = (state_q != 3'd0) || net_busy;
	assign bottom_state_flat_o = x_state_flat_all[0+:32 * MAX_K];
	assign x_state_flat_all_o = x_state_flat_all;
	initial _sv2v_0 = 0;
endmodule
`default_nettype wire
`default_nettype none
module aif_mean_square_error4 (
	a0_ieee,
	a1_ieee,
	a2_ieee,
	a3_ieee,
	b0_ieee,
	b1_ieee,
	b2_ieee,
	b3_ieee,
	mse_ieee
);
	input wire [31:0] a0_ieee;
	input wire [31:0] a1_ieee;
	input wire [31:0] a2_ieee;
	input wire [31:0] a3_ieee;
	input wire [31:0] b0_ieee;
	input wire [31:0] b1_ieee;
	input wire [31:0] b2_ieee;
	input wire [31:0] b3_ieee;
	output wire [31:0] mse_ieee;
	localparam [31:0] ONE_QUARTER = 32'h3e800000;
	wire [32:0] a_rec [0:3];
	wire [32:0] b_rec [0:3];
	wire [32:0] diff_rec [0:3];
	wire [32:0] sq_rec [0:3];
	wire [32:0] sum01_rec;
	wire [32:0] sum23_rec;
	wire [32:0] sum_rec;
	wire [32:0] quarter_rec;
	wire [32:0] mse_rec;
	wire [4:0] unused_flags [0:7];
	hf_f2rec32 A0(
		.in_ieee(a0_ieee),
		.out_rec(a_rec[0])
	);
	hf_f2rec32 A1(
		.in_ieee(a1_ieee),
		.out_rec(a_rec[1])
	);
	hf_f2rec32 A2(
		.in_ieee(a2_ieee),
		.out_rec(a_rec[2])
	);
	hf_f2rec32 A3(
		.in_ieee(a3_ieee),
		.out_rec(a_rec[3])
	);
	hf_f2rec32 B0(
		.in_ieee(b0_ieee),
		.out_rec(b_rec[0])
	);
	hf_f2rec32 B1(
		.in_ieee(b1_ieee),
		.out_rec(b_rec[1])
	);
	hf_f2rec32 B2(
		.in_ieee(b2_ieee),
		.out_rec(b_rec[2])
	);
	hf_f2rec32 B3(
		.in_ieee(b3_ieee),
		.out_rec(b_rec[3])
	);
	hf_f2rec32 Q(
		.in_ieee(ONE_QUARTER),
		.out_rec(quarter_rec)
	);
	hf_add32 D0(
		.subOp(1'b1),
		.rnd_mode(3'b000),
		.a_rec(a_rec[0]),
		.b_rec(b_rec[0]),
		.sum_rec(diff_rec[0]),
		.flags(unused_flags[0])
	);
	hf_add32 D1(
		.subOp(1'b1),
		.rnd_mode(3'b000),
		.a_rec(a_rec[1]),
		.b_rec(b_rec[1]),
		.sum_rec(diff_rec[1]),
		.flags(unused_flags[1])
	);
	hf_add32 D2(
		.subOp(1'b1),
		.rnd_mode(3'b000),
		.a_rec(a_rec[2]),
		.b_rec(b_rec[2]),
		.sum_rec(diff_rec[2]),
		.flags(unused_flags[2])
	);
	hf_add32 D3(
		.subOp(1'b1),
		.rnd_mode(3'b000),
		.a_rec(a_rec[3]),
		.b_rec(b_rec[3]),
		.sum_rec(diff_rec[3]),
		.flags(unused_flags[3])
	);
	hf_mul32 S0(
		.rnd_mode(3'b000),
		.a_rec(diff_rec[0]),
		.b_rec(diff_rec[0]),
		.prod_rec(sq_rec[0]),
		.flags(unused_flags[4])
	);
	hf_mul32 S1(
		.rnd_mode(3'b000),
		.a_rec(diff_rec[1]),
		.b_rec(diff_rec[1]),
		.prod_rec(sq_rec[1]),
		.flags(unused_flags[5])
	);
	hf_mul32 S2(
		.rnd_mode(3'b000),
		.a_rec(diff_rec[2]),
		.b_rec(diff_rec[2]),
		.prod_rec(sq_rec[2]),
		.flags(unused_flags[6])
	);
	hf_mul32 S3(
		.rnd_mode(3'b000),
		.a_rec(diff_rec[3]),
		.b_rec(diff_rec[3]),
		.prod_rec(sq_rec[3]),
		.flags(unused_flags[7])
	);
	hf_add32 A01(
		.subOp(1'b0),
		.rnd_mode(3'b000),
		.a_rec(sq_rec[0]),
		.b_rec(sq_rec[1]),
		.sum_rec(sum01_rec),
		.flags()
	);
	hf_add32 A23(
		.subOp(1'b0),
		.rnd_mode(3'b000),
		.a_rec(sq_rec[2]),
		.b_rec(sq_rec[3]),
		.sum_rec(sum23_rec),
		.flags()
	);
	hf_add32 AS(
		.subOp(1'b0),
		.rnd_mode(3'b000),
		.a_rec(sum01_rec),
		.b_rec(sum23_rec),
		.sum_rec(sum_rec),
		.flags()
	);
	hf_mul32 AVG(
		.rnd_mode(3'b000),
		.a_rec(sum_rec),
		.b_rec(quarter_rec),
		.prod_rec(mse_rec),
		.flags()
	);
	hf_rec2f32 OUT(
		.in_rec(mse_rec),
		.out_ieee(mse_ieee)
	);
endmodule
module aif_dot2 (
	a0_ieee,
	a1_ieee,
	b0_ieee,
	b1_ieee,
	dot_ieee
);
	input wire [31:0] a0_ieee;
	input wire [31:0] a1_ieee;
	input wire [31:0] b0_ieee;
	input wire [31:0] b1_ieee;
	output wire [31:0] dot_ieee;
	wire [32:0] a0_rec;
	wire [32:0] a1_rec;
	wire [32:0] b0_rec;
	wire [32:0] b1_rec;
	wire [32:0] p0_rec;
	wire [32:0] p1_rec;
	wire [32:0] dot_rec;
	hf_f2rec32 A0(
		.in_ieee(a0_ieee),
		.out_rec(a0_rec)
	);
	hf_f2rec32 A1(
		.in_ieee(a1_ieee),
		.out_rec(a1_rec)
	);
	hf_f2rec32 B0(
		.in_ieee(b0_ieee),
		.out_rec(b0_rec)
	);
	hf_f2rec32 B1(
		.in_ieee(b1_ieee),
		.out_rec(b1_rec)
	);
	hf_mul32 P0(
		.rnd_mode(3'b000),
		.a_rec(a0_rec),
		.b_rec(b0_rec),
		.prod_rec(p0_rec),
		.flags()
	);
	hf_mul32 P1(
		.rnd_mode(3'b000),
		.a_rec(a1_rec),
		.b_rec(b1_rec),
		.prod_rec(p1_rec),
		.flags()
	);
	hf_add32 SUM(
		.subOp(1'b0),
		.rnd_mode(3'b000),
		.a_rec(p0_rec),
		.b_rec(p1_rec),
		.sum_rec(dot_rec),
		.flags()
	);
	hf_rec2f32 OUT(
		.in_rec(dot_rec),
		.out_ieee(dot_ieee)
	);
endmodule
module aif_scalar_terms (
	pred_next_state_flat_i,
	s_hat_next_flat_i,
	decoded_obs_flat_i,
	obs_next_flat_i,
	next_policy_probs_flat_i,
	next_g_flat_i,
	reward_ieee_i,
	discount_ieee_i,
	epistemic_scale_ieee_i,
	ambiguity_scale_ieee_i,
	transition_error_ieee_o,
	decoder_recon_error_ieee_o,
	bootstrapped_efe_ieee_o,
	epistemic_term_ieee_o,
	ambiguity_term_ieee_o,
	efe_target_ieee_o
);
	input wire [127:0] pred_next_state_flat_i;
	input wire [127:0] s_hat_next_flat_i;
	input wire [127:0] decoded_obs_flat_i;
	input wire [127:0] obs_next_flat_i;
	input wire [63:0] next_policy_probs_flat_i;
	input wire [63:0] next_g_flat_i;
	input wire [31:0] reward_ieee_i;
	input wire [31:0] discount_ieee_i;
	input wire [31:0] epistemic_scale_ieee_i;
	input wire [31:0] ambiguity_scale_ieee_i;
	output wire [31:0] transition_error_ieee_o;
	output wire [31:0] decoder_recon_error_ieee_o;
	output wire [31:0] bootstrapped_efe_ieee_o;
	output wire [31:0] epistemic_term_ieee_o;
	output wire [31:0] ambiguity_term_ieee_o;
	output wire [31:0] efe_target_ieee_o;
	wire [32:0] transition_error_rec;
	wire [32:0] decoder_error_rec;
	wire [32:0] bootstrap_rec;
	wire [32:0] reward_rec;
	wire [32:0] discount_rec;
	wire [32:0] epistemic_scale_rec;
	wire [32:0] ambiguity_scale_rec;
	wire [32:0] epistemic_rec;
	wire [32:0] ambiguity_rec;
	wire [32:0] discounted_bootstrap_rec;
	wire [32:0] reward_plus_epistemic_rec;
	wire [32:0] minus_ambiguity_rec;
	wire [32:0] efe_target_rec;
	aif_mean_square_error4 TRANS_ERR(
		.a0_ieee(s_hat_next_flat_i[0+:32]),
		.a1_ieee(s_hat_next_flat_i[32+:32]),
		.a2_ieee(s_hat_next_flat_i[64+:32]),
		.a3_ieee(s_hat_next_flat_i[96+:32]),
		.b0_ieee(pred_next_state_flat_i[0+:32]),
		.b1_ieee(pred_next_state_flat_i[32+:32]),
		.b2_ieee(pred_next_state_flat_i[64+:32]),
		.b3_ieee(pred_next_state_flat_i[96+:32]),
		.mse_ieee(transition_error_ieee_o)
	);
	aif_mean_square_error4 DEC_ERR(
		.a0_ieee(obs_next_flat_i[0+:32]),
		.a1_ieee(obs_next_flat_i[32+:32]),
		.a2_ieee(obs_next_flat_i[64+:32]),
		.a3_ieee(obs_next_flat_i[96+:32]),
		.b0_ieee(decoded_obs_flat_i[0+:32]),
		.b1_ieee(decoded_obs_flat_i[32+:32]),
		.b2_ieee(decoded_obs_flat_i[64+:32]),
		.b3_ieee(decoded_obs_flat_i[96+:32]),
		.mse_ieee(decoder_recon_error_ieee_o)
	);
	aif_dot2 BOOTSTRAP(
		.a0_ieee(next_policy_probs_flat_i[0+:32]),
		.a1_ieee(next_policy_probs_flat_i[32+:32]),
		.b0_ieee(next_g_flat_i[0+:32]),
		.b1_ieee(next_g_flat_i[32+:32]),
		.dot_ieee(bootstrapped_efe_ieee_o)
	);
	hf_f2rec32 TE(
		.in_ieee(transition_error_ieee_o),
		.out_rec(transition_error_rec)
	);
	hf_f2rec32 DE(
		.in_ieee(decoder_recon_error_ieee_o),
		.out_rec(decoder_error_rec)
	);
	hf_f2rec32 BS(
		.in_ieee(bootstrapped_efe_ieee_o),
		.out_rec(bootstrap_rec)
	);
	hf_f2rec32 RW(
		.in_ieee(reward_ieee_i),
		.out_rec(reward_rec)
	);
	hf_f2rec32 DC(
		.in_ieee(discount_ieee_i),
		.out_rec(discount_rec)
	);
	hf_f2rec32 ES(
		.in_ieee(epistemic_scale_ieee_i),
		.out_rec(epistemic_scale_rec)
	);
	hf_f2rec32 AS(
		.in_ieee(ambiguity_scale_ieee_i),
		.out_rec(ambiguity_scale_rec)
	);
	hf_mul32 M_EP(
		.rnd_mode(3'b000),
		.a_rec(epistemic_scale_rec),
		.b_rec(transition_error_rec),
		.prod_rec(epistemic_rec),
		.flags()
	);
	hf_mul32 M_AM(
		.rnd_mode(3'b000),
		.a_rec(ambiguity_scale_rec),
		.b_rec(decoder_error_rec),
		.prod_rec(ambiguity_rec),
		.flags()
	);
	hf_mul32 M_BT(
		.rnd_mode(3'b000),
		.a_rec(discount_rec),
		.b_rec(bootstrap_rec),
		.prod_rec(discounted_bootstrap_rec),
		.flags()
	);
	hf_rec2f32 EP_OUT(
		.in_rec(epistemic_rec),
		.out_ieee(epistemic_term_ieee_o)
	);
	hf_rec2f32 AM_OUT(
		.in_rec(ambiguity_rec),
		.out_ieee(ambiguity_term_ieee_o)
	);
	hf_add32 ADD_EP(
		.subOp(1'b0),
		.rnd_mode(3'b000),
		.a_rec(reward_rec),
		.b_rec(epistemic_rec),
		.sum_rec(reward_plus_epistemic_rec),
		.flags()
	);
	hf_add32 SUB_AM(
		.subOp(1'b1),
		.rnd_mode(3'b000),
		.a_rec(reward_plus_epistemic_rec),
		.b_rec(ambiguity_rec),
		.sum_rec(minus_ambiguity_rec),
		.flags()
	);
	hf_add32 ADD_BT(
		.subOp(1'b0),
		.rnd_mode(3'b000),
		.a_rec(minus_ambiguity_rec),
		.b_rec(discounted_bootstrap_rec),
		.sum_rec(efe_target_rec),
		.flags()
	);
	hf_rec2f32 TARGET_OUT(
		.in_rec(efe_target_rec),
		.out_ieee(efe_target_ieee_o)
	);
endmodule
`default_nettype wire
`default_nettype none
module aif_engine_top (
	clk,
	rst_n,
	start_i,
	kernel_id_i,
	tick_count_i,
	alpha_ieee_i,
	gamma_ieee_i,
	clamp_top_i,
	clamp_bottom_i,
	reset_state_i,
	top_obs_flat_i,
	bottom_obs_flat_i,
	scalar_capture_i,
	use_scalar_efe_target_i,
	scalar_obs_next_flat_i,
	scalar_next_policy_probs_flat_i,
	scalar_reward_ieee_i,
	scalar_discount_ieee_i,
	scalar_epistemic_scale_ieee_i,
	scalar_ambiguity_scale_ieee_i,
	busy_o,
	done_o,
	kernel_id_o,
	bottom_state_flat_o,
	scalar_transition_error_ieee_o,
	scalar_decoder_recon_error_ieee_o,
	scalar_bootstrapped_efe_ieee_o,
	scalar_epistemic_term_ieee_o,
	scalar_ambiguity_term_ieee_o,
	scalar_efe_target_ieee_o
);
	reg _sv2v_0;
	parameter signed [31:0] HIDDEN = 4;
	parameter signed [31:0] MAX_K = 8;
	parameter signed [31:0] TICK_COUNT_W = 16;
	input wire clk;
	input wire rst_n;
	input wire start_i;
	input wire [2:0] kernel_id_i;
	input wire [TICK_COUNT_W - 1:0] tick_count_i;
	input wire [31:0] alpha_ieee_i;
	input wire [31:0] gamma_ieee_i;
	input wire clamp_top_i;
	input wire clamp_bottom_i;
	input wire reset_state_i;
	input wire [(32 * MAX_K) - 1:0] top_obs_flat_i;
	input wire [(32 * MAX_K) - 1:0] bottom_obs_flat_i;
	input wire [2:0] scalar_capture_i;
	input wire use_scalar_efe_target_i;
	input wire [127:0] scalar_obs_next_flat_i;
	input wire [63:0] scalar_next_policy_probs_flat_i;
	input wire [31:0] scalar_reward_ieee_i;
	input wire [31:0] scalar_discount_ieee_i;
	input wire [31:0] scalar_epistemic_scale_ieee_i;
	input wire [31:0] scalar_ambiguity_scale_ieee_i;
	output wire busy_o;
	output reg done_o;
	output wire [2:0] kernel_id_o;
	output wire [(32 * MAX_K) - 1:0] bottom_state_flat_o;
	output wire [31:0] scalar_transition_error_ieee_o;
	output wire [31:0] scalar_decoder_recon_error_ieee_o;
	output wire [31:0] scalar_bootstrapped_efe_ieee_o;
	output wire [31:0] scalar_epistemic_term_ieee_o;
	output wire [31:0] scalar_ambiguity_term_ieee_o;
	output wire [31:0] scalar_efe_target_ieee_o;
	localparam signed [31:0] NUM_LAYERS = 3;
	localparam signed [95:0] K_ENCODER = {4, HIDDEN, 4};
	localparam signed [95:0] K_DECODER = {4, HIDDEN, 4};
	localparam signed [95:0] K_VALUE = {2, HIDDEN, 4};
	localparam signed [95:0] K_POLICY = {2, HIDDEN, 4};
	localparam signed [95:0] K_TRANSITION = {4, HIDDEN, 6};
	localparam [((4 * HIDDEN) * 32) - 1:0] ENCODER_THETA_L0 = {4 {{HIDDEN {32'h00000000}}}};
	localparam [((HIDDEN * 4) * 32) - 1:0] ENCODER_THETA_L1 = {HIDDEN {{4 {32'h00000000}}}};
	localparam [((4 * HIDDEN) * 32) - 1:0] DECODER_THETA_L0 = {4 {{HIDDEN {32'h00000000}}}};
	localparam [((HIDDEN * 4) * 32) - 1:0] DECODER_THETA_L1 = {HIDDEN {{4 {32'h00000000}}}};
	localparam [((2 * HIDDEN) * 32) - 1:0] VALUE_THETA_L0 = {2 {{HIDDEN {32'h00000000}}}};
	localparam [((HIDDEN * 4) * 32) - 1:0] VALUE_THETA_L1 = {HIDDEN {{4 {32'h00000000}}}};
	localparam [((2 * HIDDEN) * 32) - 1:0] POLICY_THETA_L0 = {2 {{HIDDEN {32'h00000000}}}};
	localparam [((HIDDEN * 4) * 32) - 1:0] POLICY_THETA_L1 = {HIDDEN {{4 {32'h00000000}}}};
	localparam [((4 * HIDDEN) * 32) - 1:0] TRANSITION_THETA_L0 = {4 {{HIDDEN {32'h00000000}}}};
	localparam [((HIDDEN * 6) * 32) - 1:0] TRANSITION_THETA_L1 = {HIDDEN {{6 {32'h00000000}}}};
	localparam [8:0] ACT_OBS = 9'h008;
	localparam [8:0] ACT_Q = 9'h040;
	localparam [8:0] ACT_TRANS = 9'h008;
	reg [1:0] state_q;
	reg [1:0] state_d;
	reg [2:0] kernel_q;
	reg [2:0] kernel_d;
	reg [TICK_COUNT_W - 1:0] ticks_q;
	reg [31:0] alpha_q;
	reg [31:0] gamma_q;
	reg clamp_top_q;
	reg clamp_bottom_q;
	reg reset_state_q;
	reg [(32 * MAX_K) - 1:0] top_q;
	reg [(32 * MAX_K) - 1:0] bottom_q;
	reg [2:0] scalar_capture_q;
	reg [127:0] scalar_pred_next_state_q;
	reg [127:0] scalar_s_hat_next_q;
	reg [127:0] scalar_decoded_obs_q;
	reg [63:0] scalar_next_g_q;
	reg [(32 * MAX_K) - 1:0] bottom_latch_value;
	reg start_encoder;
	reg start_decoder;
	reg start_value;
	reg start_policy;
	reg start_transition;
	wire busy_encoder;
	wire busy_decoder;
	wire busy_value;
	wire busy_policy;
	wire busy_transition;
	wire done_encoder;
	wire done_decoder;
	wire done_value;
	wire done_policy;
	wire done_transition;
	wire [(32 * MAX_K) - 1:0] bottom_encoder;
	wire [(32 * MAX_K) - 1:0] bottom_decoder;
	wire [(32 * MAX_K) - 1:0] bottom_value;
	wire [(32 * MAX_K) - 1:0] bottom_policy;
	wire [(32 * MAX_K) - 1:0] bottom_transition;
	wire [(NUM_LAYERS * (32 * MAX_K)) - 1:0] unused_encoder_all;
	wire [(NUM_LAYERS * (32 * MAX_K)) - 1:0] unused_decoder_all;
	wire [(NUM_LAYERS * (32 * MAX_K)) - 1:0] unused_value_all;
	wire [(NUM_LAYERS * (32 * MAX_K)) - 1:0] unused_policy_all;
	wire [(NUM_LAYERS * (32 * MAX_K)) - 1:0] unused_transition_all;
	reg selected_done;
	reg selected_busy;
	reg [(32 * MAX_K) - 1:0] selected_bottom_flat;
	localparam [2:0] CAPTURE_NONE = 3'd0;
	localparam [2:0] CAPTURE_PRED_NEXT = 3'd1;
	localparam [2:0] CAPTURE_S_HAT_NEXT = 3'd2;
	localparam [2:0] CAPTURE_DECODED = 3'd3;
	localparam [2:0] CAPTURE_NEXT_G = 3'd4;
	always @(*) begin
		if (_sv2v_0)
			;
		bottom_latch_value = bottom_obs_flat_i;
		if ((use_scalar_efe_target_i && (kernel_id_i == 3'd2)) && clamp_bottom_i)
			bottom_latch_value[0+:32] = scalar_efe_target_ieee_o;
	end
	online_pc_engine_top #(
		.NUM_LAYERS(NUM_LAYERS),
		.MAX_K(MAX_K),
		.K_LUT(K_ENCODER),
		.M0(0),
		.ACT_LUT(ACT_OBS),
		.THETA_L0_PARAM(ENCODER_THETA_L0),
		.THETA_L1_PARAM(ENCODER_THETA_L1),
		.TICK_COUNT_W(TICK_COUNT_W)
	) u_encoder(
		.clk(clk),
		.rst_n(rst_n),
		.start_i(start_encoder),
		.tick_count_i(ticks_q),
		.alpha_ieee_i(alpha_q),
		.gamma_ieee_i(gamma_q),
		.clamp_top_i(clamp_top_q),
		.clamp_bottom_i(clamp_bottom_q),
		.reset_state_i(reset_state_q),
		.top_obs_flat_i(top_q),
		.bottom_obs_flat_i(bottom_q),
		.busy_o(busy_encoder),
		.done_o(done_encoder),
		.bottom_state_flat_o(bottom_encoder),
		.x_state_flat_all_o(unused_encoder_all)
	);
	online_pc_engine_top #(
		.NUM_LAYERS(NUM_LAYERS),
		.MAX_K(MAX_K),
		.K_LUT(K_DECODER),
		.M0(0),
		.ACT_LUT(ACT_OBS),
		.THETA_L0_PARAM(DECODER_THETA_L0),
		.THETA_L1_PARAM(DECODER_THETA_L1),
		.TICK_COUNT_W(TICK_COUNT_W)
	) u_decoder(
		.clk(clk),
		.rst_n(rst_n),
		.start_i(start_decoder),
		.tick_count_i(ticks_q),
		.alpha_ieee_i(alpha_q),
		.gamma_ieee_i(gamma_q),
		.clamp_top_i(clamp_top_q),
		.clamp_bottom_i(clamp_bottom_q),
		.reset_state_i(reset_state_q),
		.top_obs_flat_i(top_q),
		.bottom_obs_flat_i(bottom_q),
		.busy_o(busy_decoder),
		.done_o(done_decoder),
		.bottom_state_flat_o(bottom_decoder),
		.x_state_flat_all_o(unused_decoder_all)
	);
	online_pc_engine_top #(
		.NUM_LAYERS(NUM_LAYERS),
		.MAX_K(MAX_K),
		.K_LUT(K_VALUE),
		.M0(0),
		.ACT_LUT(ACT_Q),
		.THETA_L0_PARAM(VALUE_THETA_L0),
		.THETA_L1_PARAM(VALUE_THETA_L1),
		.TICK_COUNT_W(TICK_COUNT_W)
	) u_value(
		.clk(clk),
		.rst_n(rst_n),
		.start_i(start_value),
		.tick_count_i(ticks_q),
		.alpha_ieee_i(alpha_q),
		.gamma_ieee_i(gamma_q),
		.clamp_top_i(clamp_top_q),
		.clamp_bottom_i(clamp_bottom_q),
		.reset_state_i(reset_state_q),
		.top_obs_flat_i(top_q),
		.bottom_obs_flat_i(bottom_q),
		.busy_o(busy_value),
		.done_o(done_value),
		.bottom_state_flat_o(bottom_value),
		.x_state_flat_all_o(unused_value_all)
	);
	online_pc_engine_top #(
		.NUM_LAYERS(NUM_LAYERS),
		.MAX_K(MAX_K),
		.K_LUT(K_POLICY),
		.M0(0),
		.ACT_LUT(ACT_Q),
		.THETA_L0_PARAM(POLICY_THETA_L0),
		.THETA_L1_PARAM(POLICY_THETA_L1),
		.TICK_COUNT_W(TICK_COUNT_W)
	) u_policy(
		.clk(clk),
		.rst_n(rst_n),
		.start_i(start_policy),
		.tick_count_i(ticks_q),
		.alpha_ieee_i(alpha_q),
		.gamma_ieee_i(gamma_q),
		.clamp_top_i(clamp_top_q),
		.clamp_bottom_i(clamp_bottom_q),
		.reset_state_i(reset_state_q),
		.top_obs_flat_i(top_q),
		.bottom_obs_flat_i(bottom_q),
		.busy_o(busy_policy),
		.done_o(done_policy),
		.bottom_state_flat_o(bottom_policy),
		.x_state_flat_all_o(unused_policy_all)
	);
	online_pc_engine_top #(
		.NUM_LAYERS(NUM_LAYERS),
		.MAX_K(MAX_K),
		.K_LUT(K_TRANSITION),
		.M0(0),
		.ACT_LUT(ACT_TRANS),
		.THETA_L0_PARAM(TRANSITION_THETA_L0),
		.THETA_L1_PARAM(TRANSITION_THETA_L1),
		.TICK_COUNT_W(TICK_COUNT_W)
	) u_transition(
		.clk(clk),
		.rst_n(rst_n),
		.start_i(start_transition),
		.tick_count_i(ticks_q),
		.alpha_ieee_i(alpha_q),
		.gamma_ieee_i(gamma_q),
		.clamp_top_i(clamp_top_q),
		.clamp_bottom_i(clamp_bottom_q),
		.reset_state_i(reset_state_q),
		.top_obs_flat_i(top_q),
		.bottom_obs_flat_i(bottom_q),
		.busy_o(busy_transition),
		.done_o(done_transition),
		.bottom_state_flat_o(bottom_transition),
		.x_state_flat_all_o(unused_transition_all)
	);
	aif_scalar_terms u_scalar_terms(
		.pred_next_state_flat_i(scalar_pred_next_state_q),
		.s_hat_next_flat_i(scalar_s_hat_next_q),
		.decoded_obs_flat_i(scalar_decoded_obs_q),
		.obs_next_flat_i(scalar_obs_next_flat_i),
		.next_policy_probs_flat_i(scalar_next_policy_probs_flat_i),
		.next_g_flat_i(scalar_next_g_q),
		.reward_ieee_i(scalar_reward_ieee_i),
		.discount_ieee_i(scalar_discount_ieee_i),
		.epistemic_scale_ieee_i(scalar_epistemic_scale_ieee_i),
		.ambiguity_scale_ieee_i(scalar_ambiguity_scale_ieee_i),
		.transition_error_ieee_o(scalar_transition_error_ieee_o),
		.decoder_recon_error_ieee_o(scalar_decoder_recon_error_ieee_o),
		.bootstrapped_efe_ieee_o(scalar_bootstrapped_efe_ieee_o),
		.epistemic_term_ieee_o(scalar_epistemic_term_ieee_o),
		.ambiguity_term_ieee_o(scalar_ambiguity_term_ieee_o),
		.efe_target_ieee_o(scalar_efe_target_ieee_o)
	);
	always @(*) begin
		if (_sv2v_0)
			;
		(* full_case, parallel_case *)
		case (kernel_q)
			3'd0: begin
				selected_done = done_encoder;
				selected_busy = busy_encoder;
				selected_bottom_flat = bottom_encoder;
			end
			3'd1: begin
				selected_done = done_decoder;
				selected_busy = busy_decoder;
				selected_bottom_flat = bottom_decoder;
			end
			3'd2: begin
				selected_done = done_value;
				selected_busy = busy_value;
				selected_bottom_flat = bottom_value;
			end
			3'd3: begin
				selected_done = done_policy;
				selected_busy = busy_policy;
				selected_bottom_flat = bottom_policy;
			end
			3'd4: begin
				selected_done = done_transition;
				selected_busy = busy_transition;
				selected_bottom_flat = bottom_transition;
			end
			default: begin
				selected_done = 1'b0;
				selected_busy = 1'b0;
				selected_bottom_flat = 1'sb0;
			end
		endcase
	end
	assign bottom_state_flat_o = selected_bottom_flat;
	always @(*) begin
		if (_sv2v_0)
			;
		state_d = state_q;
		kernel_d = kernel_q;
		start_encoder = 1'b0;
		start_decoder = 1'b0;
		start_value = 1'b0;
		start_policy = 1'b0;
		start_transition = 1'b0;
		done_o = 1'b0;
		(* full_case, parallel_case *)
		case (state_q)
			2'd0:
				if (start_i) begin
					kernel_d = kernel_id_i;
					state_d = 2'd1;
				end
			2'd1: begin
				(* full_case, parallel_case *)
				case (kernel_q)
					3'd0: start_encoder = 1'b1;
					3'd1: start_decoder = 1'b1;
					3'd2: start_value = 1'b1;
					3'd3: start_policy = 1'b1;
					3'd4: start_transition = 1'b1;
					default:
						;
				endcase
				state_d = 2'd2;
			end
			2'd2:
				if (selected_done)
					state_d = 2'd3;
			2'd3: begin
				done_o = 1'b1;
				state_d = 2'd0;
			end
			default: state_d = 2'd0;
		endcase
	end
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			state_q <= 2'd0;
			kernel_q <= 3'd0;
			ticks_q <= 1'sb0;
			alpha_q <= 32'h00000000;
			gamma_q <= 32'h00000000;
			clamp_top_q <= 1'b0;
			clamp_bottom_q <= 1'b0;
			reset_state_q <= 1'b0;
			top_q <= 1'sb0;
			bottom_q <= 1'sb0;
			scalar_capture_q <= CAPTURE_NONE;
			scalar_pred_next_state_q <= 1'sb0;
			scalar_s_hat_next_q <= 1'sb0;
			scalar_decoded_obs_q <= 1'sb0;
			scalar_next_g_q <= 1'sb0;
		end
		else begin
			state_q <= state_d;
			kernel_q <= kernel_d;
			if ((state_q == 2'd0) && start_i) begin
				ticks_q <= tick_count_i;
				alpha_q <= alpha_ieee_i;
				gamma_q <= gamma_ieee_i;
				clamp_top_q <= clamp_top_i;
				clamp_bottom_q <= clamp_bottom_i;
				reset_state_q <= reset_state_i;
				top_q <= top_obs_flat_i;
				bottom_q <= bottom_latch_value;
				scalar_capture_q <= scalar_capture_i;
				if (reset_state_i) begin
					scalar_capture_q <= CAPTURE_NONE;
					scalar_pred_next_state_q <= 1'sb0;
					scalar_s_hat_next_q <= 1'sb0;
					scalar_decoded_obs_q <= 1'sb0;
					scalar_next_g_q <= 1'sb0;
				end
			end
			if (((state_q == 2'd2) && selected_done) && !reset_state_q)
				(* full_case, parallel_case *)
				case (scalar_capture_q)
					CAPTURE_PRED_NEXT: scalar_pred_next_state_q <= selected_bottom_flat[127:0];
					CAPTURE_S_HAT_NEXT: scalar_s_hat_next_q <= selected_bottom_flat[127:0];
					CAPTURE_DECODED: scalar_decoded_obs_q <= selected_bottom_flat[127:0];
					CAPTURE_NEXT_G: scalar_next_g_q <= selected_bottom_flat[63:0];
					default:
						;
				endcase
		end
	assign busy_o = (state_q != 2'd0) || selected_busy;
	assign kernel_id_o = kernel_q;
	initial _sv2v_0 = 0;
endmodule
`default_nettype wire
`default_nettype none
module aif_argmax2_f32 (
	a0_ieee,
	a1_ieee,
	action_o,
	action_onehot_flat_o
);
	input wire [31:0] a0_ieee;
	input wire [31:0] a1_ieee;
	output wire action_o;
	output wire [63:0] action_onehot_flat_o;
	localparam [31:0] F32_ZERO = 32'h00000000;
	localparam [31:0] F32_ONE = 32'h3f800000;
	wire [32:0] a0_rec;
	wire [32:0] a1_rec;
	wire lt;
	wire eq;
	wire gt;
	wire unordered;
	hf_f2rec32 A0(
		.in_ieee(a0_ieee),
		.out_rec(a0_rec)
	);
	hf_f2rec32 A1(
		.in_ieee(a1_ieee),
		.out_rec(a1_rec)
	);
	compareRecFN #(
		.expWidth(8),
		.sigWidth(24)
	) CMP(
		.a(a0_rec),
		.b(a1_rec),
		.signaling(1'b0),
		.lt(lt),
		.eq(eq),
		.gt(gt),
		.unordered(unordered),
		.exceptionFlags()
	);
	assign action_o = (lt & ~unordered ? 1'b1 : 1'b0);
	assign action_onehot_flat_o[0+:32] = (action_o ? F32_ZERO : F32_ONE);
	assign action_onehot_flat_o[32+:32] = (action_o ? F32_ONE : F32_ZERO);
endmodule
module aif_environment_loop_top (
	clk,
	rst_n,
	reset_state_i,
	query_ticks_i,
	infer_ticks_i,
	learn_ticks_i,
	alpha_learn_ieee_i,
	gamma_infer_ieee_i,
	discount_ieee_i,
	epistemic_scale_ieee_i,
	ambiguity_scale_ieee_i,
	policy_target_flat_i,
	obs_valid_i,
	obs_ready_o,
	obs_flat_i,
	action_valid_o,
	action_ready_i,
	action_o,
	action_onehot_flat_o,
	policy_logits_flat_o,
	force_action_valid_i,
	force_action_i,
	env_next_valid_i,
	env_next_ready_o,
	env_next_obs_flat_i,
	env_reward_ieee_i,
	env_done_i,
	busy_o,
	done_o,
	episode_done_o,
	internal_op_index_o,
	internal_op_done_o,
	internal_kernel_id_o,
	internal_bottom_state_flat_o,
	scalar_efe_target_ieee_o,
	next_policy_probs_flat_o,
	value_after_learn_flat_o
);
	reg _sv2v_0;
	parameter signed [31:0] HIDDEN = 4;
	parameter signed [31:0] MAX_K = 8;
	parameter signed [31:0] TICK_COUNT_W = 16;
	input wire clk;
	input wire rst_n;
	input wire reset_state_i;
	input wire [TICK_COUNT_W - 1:0] query_ticks_i;
	input wire [TICK_COUNT_W - 1:0] infer_ticks_i;
	input wire [TICK_COUNT_W - 1:0] learn_ticks_i;
	input wire [31:0] alpha_learn_ieee_i;
	input wire [31:0] gamma_infer_ieee_i;
	input wire [31:0] discount_ieee_i;
	input wire [31:0] epistemic_scale_ieee_i;
	input wire [31:0] ambiguity_scale_ieee_i;
	input wire [63:0] policy_target_flat_i;
	input wire obs_valid_i;
	output reg obs_ready_o;
	input wire [127:0] obs_flat_i;
	output reg action_valid_o;
	input wire action_ready_i;
	output wire action_o;
	output wire [63:0] action_onehot_flat_o;
	output wire [63:0] policy_logits_flat_o;
	input wire force_action_valid_i;
	input wire force_action_i;
	input wire env_next_valid_i;
	output reg env_next_ready_o;
	input wire [127:0] env_next_obs_flat_i;
	input wire [31:0] env_reward_ieee_i;
	input wire env_done_i;
	output wire busy_o;
	output reg done_o;
	output wire episode_done_o;
	output wire [4:0] internal_op_index_o;
	output wire internal_op_done_o;
	output wire [2:0] internal_kernel_id_o;
	output wire [(32 * MAX_K) - 1:0] internal_bottom_state_flat_o;
	output wire [31:0] scalar_efe_target_ieee_o;
	output wire [63:0] next_policy_probs_flat_o;
	output wire [63:0] value_after_learn_flat_o;
	localparam signed [31:0] OP_COUNT = 25;
	localparam [31:0] F32_ZERO = 32'h00000000;
	localparam [31:0] F32_ONE = 32'h3f800000;
	localparam [2:0] K_ENCODER = 3'd0;
	localparam [2:0] K_DECODER = 3'd1;
	localparam [2:0] K_VALUE = 3'd2;
	localparam [2:0] K_POLICY = 3'd3;
	localparam [2:0] K_TRANSITION = 3'd4;
	localparam [2:0] CAPTURE_NONE = 3'd0;
	localparam [2:0] CAPTURE_PRED_NEXT = 3'd1;
	localparam [2:0] CAPTURE_S_HAT_NEXT = 3'd2;
	localparam [2:0] CAPTURE_DECODED = 3'd3;
	localparam [2:0] CAPTURE_NEXT_G = 3'd4;
	reg [2:0] state_q;
	reg [2:0] state_d;
	reg [4:0] op_idx_q;
	reg [4:0] op_idx_d;
	reg [127:0] obs_current_q;
	reg [127:0] obs_next_q;
	reg [31:0] reward_q;
	reg done_q;
	reg [127:0] s_current_q;
	reg [127:0] s_next_q;
	reg [63:0] value_current_q;
	reg [63:0] policy_logits_q;
	reg [63:0] next_policy_logits_q;
	reg [63:0] next_policy_probs_q;
	reg [63:0] value_after_learn_q;
	reg action_q;
	reg [63:0] action_onehot_q;
	wire [63:0] argmax_action_onehot;
	wire [63:0] next_argmax_onehot;
	wire argmax_action;
	wire unused_next_argmax_action;
	reg [4:0] episode_reset_mask_q;
	reg engine_start;
	wire engine_busy;
	wire engine_done;
	reg [2:0] engine_kernel_id;
	reg [TICK_COUNT_W - 1:0] engine_ticks;
	reg [31:0] engine_alpha;
	reg [31:0] engine_gamma;
	reg engine_clamp_top;
	reg engine_clamp_bottom;
	reg engine_reset_state;
	reg [(32 * MAX_K) - 1:0] engine_top;
	reg [(32 * MAX_K) - 1:0] engine_bottom;
	reg [2:0] engine_scalar_capture;
	reg engine_use_scalar_target;
	wire [(32 * MAX_K) - 1:0] engine_bottom_state;
	wire [31:0] scalar_transition_error;
	wire [31:0] scalar_decoder_recon_error;
	wire [31:0] scalar_bootstrapped_efe;
	wire [31:0] scalar_epistemic_term;
	wire [31:0] scalar_ambiguity_term;
	function automatic [(32 * MAX_K) - 1:0] pad4;
		input reg [127:0] x;
		begin
			pad4 = 1'sb0;
			pad4[127:0] = x;
		end
	endfunction
	function automatic [(32 * MAX_K) - 1:0] pad2;
		input reg [63:0] x;
		begin
			pad2 = 1'sb0;
			pad2[63:0] = x;
		end
	endfunction
	function automatic [63:0] forced_onehot;
		input reg action;
		begin
			forced_onehot[0+:32] = (action ? F32_ZERO : F32_ONE);
			forced_onehot[32+:32] = (action ? F32_ONE : F32_ZERO);
		end
	endfunction
	function automatic [(32 * MAX_K) - 1:0] transition_top;
		input reg [127:0] state_flat;
		input reg [63:0] action_flat;
		begin
			transition_top = 1'sb0;
			transition_top[0+:32] = state_flat[0+:32];
			transition_top[32+:32] = state_flat[32+:32];
			transition_top[64+:32] = state_flat[64+:32];
			transition_top[96+:32] = state_flat[96+:32];
			transition_top[128+:32] = action_flat[0+:32];
			transition_top[160+:32] = action_flat[32+:32];
		end
	endfunction
	function automatic [4:0] kernel_reset_bit;
		input reg [2:0] kernel_id;
		(* full_case, parallel_case *)
		case (kernel_id)
			K_ENCODER: kernel_reset_bit = 5'b00001;
			K_DECODER: kernel_reset_bit = 5'b00010;
			K_VALUE: kernel_reset_bit = 5'b00100;
			K_POLICY: kernel_reset_bit = 5'b01000;
			K_TRANSITION: kernel_reset_bit = 5'b10000;
			default: kernel_reset_bit = 5'b00000;
		endcase
	endfunction
	aif_argmax2_f32 u_argmax(
		.a0_ieee(policy_logits_q[0+:32]),
		.a1_ieee(policy_logits_q[32+:32]),
		.action_o(argmax_action),
		.action_onehot_flat_o(argmax_action_onehot)
	);
	aif_argmax2_f32 u_next_argmax(
		.a0_ieee(engine_bottom_state[0+:32]),
		.a1_ieee(engine_bottom_state[32+:32]),
		.action_o(unused_next_argmax_action),
		.action_onehot_flat_o(next_argmax_onehot)
	);
	always @(*) begin
		if (_sv2v_0)
			;
		engine_kernel_id = K_ENCODER;
		engine_ticks = query_ticks_i;
		engine_alpha = 32'h00000000;
		engine_gamma = gamma_infer_ieee_i;
		engine_clamp_top = 1'b1;
		engine_clamp_bottom = 1'b0;
		engine_reset_state = reset_state_i;
		engine_top = 1'sb0;
		engine_bottom = 1'sb0;
		engine_scalar_capture = CAPTURE_NONE;
		engine_use_scalar_target = 1'b0;
		(* full_case, parallel_case *)
		case (op_idx_q)
			5'd0: begin
				engine_kernel_id = K_ENCODER;
				engine_top = pad4(obs_current_q);
			end
			5'd1: begin
				engine_kernel_id = K_ENCODER;
				engine_ticks = infer_ticks_i;
				engine_clamp_bottom = 1'b1;
				engine_top = pad4(obs_current_q);
				engine_bottom = pad4(obs_current_q);
			end
			5'd2: begin
				engine_kernel_id = K_ENCODER;
				engine_ticks = learn_ticks_i;
				engine_alpha = alpha_learn_ieee_i;
				engine_gamma = 32'h00000000;
				engine_clamp_bottom = 1'b1;
				engine_top = pad4(obs_current_q);
				engine_bottom = pad4(obs_current_q);
			end
			5'd3: begin
				engine_kernel_id = K_DECODER;
				engine_top = pad4(s_current_q);
			end
			5'd4: begin
				engine_kernel_id = K_DECODER;
				engine_ticks = infer_ticks_i;
				engine_clamp_bottom = 1'b1;
				engine_top = pad4(s_current_q);
				engine_bottom = pad4(obs_current_q);
			end
			5'd5: begin
				engine_kernel_id = K_DECODER;
				engine_ticks = learn_ticks_i;
				engine_alpha = alpha_learn_ieee_i;
				engine_gamma = 32'h00000000;
				engine_clamp_bottom = 1'b1;
				engine_top = pad4(s_current_q);
				engine_bottom = pad4(obs_current_q);
			end
			5'd6: begin
				engine_kernel_id = K_POLICY;
				engine_top = pad4(s_current_q);
			end
			5'd7: begin
				engine_kernel_id = K_TRANSITION;
				engine_top = transition_top(s_current_q, action_onehot_q);
				engine_scalar_capture = CAPTURE_PRED_NEXT;
			end
			5'd8: begin
				engine_kernel_id = K_ENCODER;
				engine_top = pad4(obs_next_q);
				engine_scalar_capture = CAPTURE_S_HAT_NEXT;
			end
			5'd9: begin
				engine_kernel_id = K_ENCODER;
				engine_ticks = infer_ticks_i;
				engine_clamp_bottom = 1'b1;
				engine_top = pad4(obs_next_q);
				engine_bottom = pad4(obs_next_q);
			end
			5'd10: begin
				engine_kernel_id = K_ENCODER;
				engine_ticks = learn_ticks_i;
				engine_alpha = alpha_learn_ieee_i;
				engine_gamma = 32'h00000000;
				engine_clamp_bottom = 1'b1;
				engine_top = pad4(obs_next_q);
				engine_bottom = pad4(obs_next_q);
			end
			5'd11: begin
				engine_kernel_id = K_DECODER;
				engine_top = pad4(s_next_q);
				engine_scalar_capture = CAPTURE_DECODED;
			end
			5'd12: begin
				engine_kernel_id = K_DECODER;
				engine_ticks = infer_ticks_i;
				engine_clamp_bottom = 1'b1;
				engine_top = pad4(s_next_q);
				engine_bottom = pad4(obs_next_q);
			end
			5'd13: begin
				engine_kernel_id = K_DECODER;
				engine_ticks = learn_ticks_i;
				engine_alpha = alpha_learn_ieee_i;
				engine_gamma = 32'h00000000;
				engine_clamp_bottom = 1'b1;
				engine_top = pad4(s_next_q);
				engine_bottom = pad4(obs_next_q);
			end
			5'd14: begin
				engine_kernel_id = K_TRANSITION;
				engine_ticks = infer_ticks_i;
				engine_clamp_bottom = 1'b1;
				engine_top = transition_top(s_current_q, action_onehot_q);
				engine_bottom = pad4(s_next_q);
			end
			5'd15: begin
				engine_kernel_id = K_TRANSITION;
				engine_ticks = learn_ticks_i;
				engine_alpha = alpha_learn_ieee_i;
				engine_gamma = 32'h00000000;
				engine_clamp_bottom = 1'b1;
				engine_top = transition_top(s_current_q, action_onehot_q);
				engine_bottom = pad4(s_next_q);
			end
			5'd16: begin
				engine_kernel_id = K_VALUE;
				engine_top = pad4(s_current_q);
			end
			5'd17: begin
				engine_kernel_id = K_VALUE;
				engine_top = pad4(s_next_q);
				engine_scalar_capture = CAPTURE_NEXT_G;
			end
			5'd18: begin
				engine_kernel_id = K_POLICY;
				engine_top = pad4(s_next_q);
			end
			5'd19: begin
				engine_kernel_id = K_VALUE;
				engine_ticks = infer_ticks_i;
				engine_clamp_bottom = 1'b1;
				engine_use_scalar_target = 1'b1;
				engine_top = pad4(s_current_q);
				engine_bottom = pad2(value_current_q);
			end
			5'd20: begin
				engine_kernel_id = K_VALUE;
				engine_ticks = learn_ticks_i;
				engine_alpha = alpha_learn_ieee_i;
				engine_gamma = 32'h00000000;
				engine_clamp_bottom = 1'b1;
				engine_use_scalar_target = 1'b1;
				engine_top = pad4(s_current_q);
				engine_bottom = pad2(value_current_q);
			end
			5'd21: begin
				engine_kernel_id = K_VALUE;
				engine_top = pad4(s_current_q);
			end
			5'd22: begin
				engine_kernel_id = K_POLICY;
				engine_top = pad4(s_current_q);
			end
			5'd23: begin
				engine_kernel_id = K_POLICY;
				engine_ticks = infer_ticks_i;
				engine_clamp_bottom = 1'b1;
				engine_top = pad4(s_current_q);
				engine_bottom = pad2(policy_target_flat_i);
			end
			5'd24: begin
				engine_kernel_id = K_POLICY;
				engine_ticks = learn_ticks_i;
				engine_alpha = alpha_learn_ieee_i;
				engine_gamma = 32'h00000000;
				engine_clamp_bottom = 1'b1;
				engine_top = pad4(s_current_q);
				engine_bottom = pad2(policy_target_flat_i);
			end
			default:
				;
		endcase
		engine_reset_state = reset_state_i || |(episode_reset_mask_q & kernel_reset_bit(engine_kernel_id));
	end
	localparam [63:0] sv2v_uu_u_engine_ext_scalar_next_policy_probs_flat_i_0 = 1'sb0;
	aif_engine_top #(
		.HIDDEN(HIDDEN),
		.MAX_K(MAX_K),
		.TICK_COUNT_W(TICK_COUNT_W)
	) u_engine(
		.clk(clk),
		.rst_n(rst_n),
		.start_i(engine_start),
		.kernel_id_i(engine_kernel_id),
		.tick_count_i(engine_ticks),
		.alpha_ieee_i(engine_alpha),
		.gamma_ieee_i(engine_gamma),
		.clamp_top_i(engine_clamp_top),
		.clamp_bottom_i(engine_clamp_bottom),
		.reset_state_i(engine_reset_state),
		.top_obs_flat_i(engine_top),
		.bottom_obs_flat_i(engine_bottom),
		.scalar_capture_i(engine_scalar_capture),
		.use_scalar_efe_target_i(engine_use_scalar_target),
		.scalar_obs_next_flat_i(obs_next_q),
		.scalar_next_policy_probs_flat_i((done_q ? sv2v_uu_u_engine_ext_scalar_next_policy_probs_flat_i_0 : next_policy_probs_q)),
		.scalar_reward_ieee_i(reward_q),
		.scalar_discount_ieee_i(discount_ieee_i),
		.scalar_epistemic_scale_ieee_i(epistemic_scale_ieee_i),
		.scalar_ambiguity_scale_ieee_i(ambiguity_scale_ieee_i),
		.busy_o(engine_busy),
		.done_o(engine_done),
		.kernel_id_o(internal_kernel_id_o),
		.bottom_state_flat_o(engine_bottom_state),
		.scalar_transition_error_ieee_o(scalar_transition_error),
		.scalar_decoder_recon_error_ieee_o(scalar_decoder_recon_error),
		.scalar_bootstrapped_efe_ieee_o(scalar_bootstrapped_efe),
		.scalar_epistemic_term_ieee_o(scalar_epistemic_term),
		.scalar_ambiguity_term_ieee_o(scalar_ambiguity_term),
		.scalar_efe_target_ieee_o(scalar_efe_target_ieee_o)
	);
	always @(*) begin
		if (_sv2v_0)
			;
		state_d = state_q;
		op_idx_d = op_idx_q;
		engine_start = 1'b0;
		obs_ready_o = 1'b0;
		action_valid_o = 1'b0;
		env_next_ready_o = 1'b0;
		done_o = 1'b0;
		(* full_case, parallel_case *)
		case (state_q)
			3'd0: begin
				obs_ready_o = 1'b1;
				if (obs_valid_i) begin
					op_idx_d = 5'd0;
					state_d = 3'd1;
				end
			end
			3'd1: begin
				engine_start = 1'b1;
				state_d = 3'd2;
			end
			3'd2:
				if (engine_done)
					state_d = 3'd3;
			3'd3:
				if (op_idx_q == 5'd6)
					state_d = 3'd4;
				else if (op_idx_q == 24)
					state_d = 3'd6;
				else begin
					op_idx_d = op_idx_q + 5'd1;
					state_d = 3'd1;
				end
			3'd4: begin
				action_valid_o = 1'b1;
				if (action_ready_i)
					state_d = 3'd5;
			end
			3'd5: begin
				env_next_ready_o = 1'b1;
				if (env_next_valid_i) begin
					op_idx_d = 5'd7;
					state_d = 3'd1;
				end
			end
			3'd6: begin
				done_o = 1'b1;
				state_d = 3'd0;
			end
			default: state_d = 3'd0;
		endcase
	end
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			state_q <= 3'd0;
			op_idx_q <= 5'd0;
			obs_current_q <= 1'sb0;
			obs_next_q <= 1'sb0;
			reward_q <= 32'h00000000;
			done_q <= 1'b0;
			s_current_q <= 1'sb0;
			s_next_q <= 1'sb0;
			value_current_q <= 1'sb0;
			policy_logits_q <= 1'sb0;
			next_policy_logits_q <= 1'sb0;
			next_policy_probs_q <= forced_onehot(1'b0);
			value_after_learn_q <= 1'sb0;
			action_q <= 1'b0;
			action_onehot_q <= forced_onehot(1'b0);
			episode_reset_mask_q <= 5'b00000;
		end
		else begin
			state_q <= state_d;
			op_idx_q <= op_idx_d;
			if (state_q == 3'd1)
				episode_reset_mask_q <= episode_reset_mask_q & ~kernel_reset_bit(engine_kernel_id);
			if (((state_q == 3'd0) && obs_valid_i) && obs_ready_o)
				obs_current_q <= obs_flat_i;
			if (((state_q == 3'd5) && env_next_valid_i) && env_next_ready_o) begin
				obs_next_q <= env_next_obs_flat_i;
				reward_q <= env_reward_ieee_i;
				done_q <= env_done_i;
			end
			if ((state_q == 3'd6) && done_q)
				episode_reset_mask_q <= 5'b11111;
			if ((state_q == 3'd2) && engine_done)
				(* full_case, parallel_case *)
				case (op_idx_q)
					5'd0: s_current_q <= engine_bottom_state[127:0];
					5'd6: begin
						policy_logits_q <= engine_bottom_state[63:0];
						action_q <= (force_action_valid_i ? force_action_i : argmax_action);
						action_onehot_q <= (force_action_valid_i ? forced_onehot(force_action_i) : argmax_action_onehot);
					end
					5'd8: s_next_q <= engine_bottom_state[127:0];
					5'd18: begin
						next_policy_logits_q <= engine_bottom_state[63:0];
						next_policy_probs_q <= next_argmax_onehot;
					end
					5'd16: value_current_q <= engine_bottom_state[63:0];
					5'd21: value_after_learn_q <= engine_bottom_state[63:0];
					default:
						;
				endcase
		end
	assign busy_o = (state_q != 3'd0) || engine_busy;
	assign episode_done_o = done_q;
	assign internal_op_index_o = op_idx_q;
	assign internal_op_done_o = (state_q == 3'd2) && engine_done;
	assign internal_bottom_state_flat_o = engine_bottom_state;
	assign action_o = action_q;
	assign action_onehot_flat_o = action_onehot_q;
	assign policy_logits_flat_o = policy_logits_q;
	assign next_policy_probs_flat_o = next_policy_probs_q;
	assign value_after_learn_flat_o = value_after_learn_q;
	initial _sv2v_0 = 0;
endmodule
`default_nettype wire