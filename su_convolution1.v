module su_convolution1 #(
    parameter W           = 7,
    parameter H           = 7,
    parameter D           = 1,
    parameter DATAWIDTH   = 16,  // 16-bit sign-magnitude Q10.5
    parameter filsize     = 5,
    parameter num_filters = 1,
    parameter stride      = 1,
    parameter dilation_rate = 1
)(
    input axi_clk,
    input axi_reset_n,

    // AXI4-S slave i/f
    input                   s_axis_valid,
    input  [DATAWIDTH-1:0]  s_axis_data,
    output                  s_axis_ready,  // ready=1 during kernel load; else follows m_axis_ready

    // AXI4-S master i/f
    output                  m_axis_valid,
    output [DATAWIDTH-1:0]  m_axis_data,
    input                   m_axis_ready,
    output reg              m_axis_tlast,

    output reg [$clog2(H*W*D):0] pix_cnt,
    output                       start_padding
);

localparam integer TAPS  = filsize*filsize;
localparam integer ACCW  = DATAWIDTH;  // accumulator is 16-bit SM as well

localparam integer filtersize            = filsize + (filsize-1)*(dilation_rate-1);
localparam integer num_filters_per_group = num_filters/D;

// ---------------- NEW: simple FSM to load kernel then run ----------------
localparam KLOAD = 1'b0;
localparam RUN   = 1'b1;
reg state;

reg [$clog2(filsize*filsize):0] kernel_load_cnt;   // counts 0 .. filsize*filsize-1
wire kload_accept = (state==KLOAD) && s_axis_valid; // ready is 1 in KLOAD
// ------------------------------------------------------------------------

// ---------------- 16-bit sign-magnitude helpers -------------------------
// 16-bit Sign-Magnitude Multiply (Q10.5 × Q10.5 → Q10.5)
function [15:0] sm16_mul;
    input [15:0] a;
    input [15:0] b;

    reg        sa, sb, sr;
    reg [14:0] ma, mb;
    reg [29:0] mul_raw;
    reg [14:0] mul_mag;
begin
    // Extract sign and magnitude
    sa = a[15];
    sb = b[15];
    ma = a[14:0];
    mb = b[14:0];

    // Magnitude multiply: Q10.5 * Q10.5 = Q20.10
    mul_raw = ma * mb;

    // Convert Q20.10 → Q10.5 (shift right by 5; keep 15 bits)
    mul_mag = mul_raw[29:5];  // truncated to 15 LSBs of this slice

    // Result sign = XOR
    sr = sa ^ sb;

    sm16_mul = {sr, mul_mag};
end
endfunction

// 16-bit Sign-Magnitude ADD (Q10.5 + Q10.5 → Q10.5)
function [15:0] sm16_add;
    input [15:0] a;
    input [15:0] b;

    reg        sa, sb, sr;
    reg [14:0] ma, mb, mr;
begin
    sa = a[15];
    sb = b[15];
    ma = a[14:0];
    mb = b[14:0];

    if (sa == sb) begin
        // same sign → add magnitudes
        mr = ma + mb;
        sr = sa;
    end else begin
        // different signs → subtract smaller magnitude from larger
        if (ma >= mb) begin
            mr = ma - mb;
            sr = sa;  // a has larger magnitude
        end else begin
            mr = mb - ma;
            sr = sb;  // b has larger magnitude
        end
    end

    sm16_add = {sr, mr};
end
endfunction
// ------------------------------------------------------------------------

// Line buffers and windows
reg [DATAWIDTH-1:0] linebuff  [0:filtersize-2][0:D-1][0:W-1];
reg [DATAWIDTH-1:0] linebuff1 [0:filtersize-2][0:D-1][0:W-1];

reg [DATAWIDTH-1:0] window  [0:D-1][0:filtersize-1][0:filtersize-1];
reg [DATAWIDTH-1:0] window1 [0:D-1][0:filtersize-1][0:filtersize-1];

// KERNEL now loaded from stream
reg [DATAWIDTH-1:0] kernel [0:num_filters-1][0:filsize-1][0:filsize-1];

reg [DATAWIDTH-1:0] out_feature_all_filters_per_group  [0:num_filters_per_group-1];
reg [DATAWIDTH-1:0] out_feature_all_filters_per_group1 [0:num_filters_per_group-1];

reg sending_outputs;
reg [$clog2(num_filters_per_group):0] depth_out_idx;
wire valid1;
wire valid2;

wire [$clog2(W):0] col_now;
wire [$clog2(D):0] depth_now;
wire [$clog2(H):0] row_now;

assign depth_now = pix_cnt%D;
assign row_now   = (pix_cnt/D)/W;
assign col_now   = (pix_cnt/D)%W;

// ready depends on state
assign s_axis_ready = (state==KLOAD) ? 1'b1 : m_axis_ready;

assign start_padding = pix_cnt>0;
assign m_axis_data   = out_feature_all_filters_per_group[depth_out_idx];

// accept/delay for compute
wire pix_accepted = (state==RUN) && s_axis_valid && s_axis_ready;

assign valid1 = (m_axis_valid && compute_en_d);
assign valid2 = (pix_cnt==H*W*D) ? m_axis_valid : valid1;

reg [$clog2(W):0] col_d;

// Delay row/col/depth and compute-enable
reg [$clog2(D):0] depth_d;
reg [$clog2(H):0] row_d;
reg               compute_en_d;

assign m_axis_valid = ((col_d == 0 | col_d >= filtersize) & (row_d >= filtersize-1) & ((row_d + col_d) > filtersize-1)) || m_axis_tlast ;

wire compute_en_now =
    (state==RUN) && (
      ( (((row_now>=filtersize-1 && col_now>=filtersize-1) || (row_now!=0 && col_now==0)) &&
         (((col_now + 1 - filtersize)%stride)==0) &&
         (((row_now + 1 - filtersize)%stride)==0) &&
         pix_accepted) ) || (pix_cnt == W*H*D-1)
    );

integer i, j, k, m, n;

// --------------- KERNEL LOAD helper indexing ----------------
wire [$clog2(filsize):0] k_r = kernel_load_cnt / filsize;
wire [$clog2(filsize):0] k_c = kernel_load_cnt % filsize;
// ------------------------------------------------------------

always @(posedge axi_clk) begin
    if(!axi_reset_n) begin
        pix_cnt <= 0;

        // State init
        state <= KLOAD;
        kernel_load_cnt <= 0;

        // Clear kernel
        for (i = 0; i < num_filters; i = i + 1)
            for (j = 0; j < filsize; j = j + 1)
                for (k = 0; k < filsize; k = k + 1)
                    kernel[i][j][k] <= {DATAWIDTH{1'b0}};

        sending_outputs <= 1'b0;
        depth_out_idx   <= 0;
        compute_en_d    <= 1'b0;
        row_d <= 0; col_d <= 0; depth_d <= 0;
        m_axis_tlast <= 1'b0;
    end else begin
        // -------------------- STATE: KLOAD --------------------
        if (state==KLOAD) begin
            if (kload_accept) begin
                // Write this tap into kernel[0][k_r][k_c]
                // Also replicate to all filters so existing compute loops work
                for (i=0; i<num_filters; i=i+1)
                    kernel[i][k_r][k_c] <= s_axis_data;

                if (kernel_load_cnt == filsize*filsize-1) begin
                    // Finished loading kernel. Move to RUN on next cycle.
                    kernel_load_cnt <= 0;
                    state <= RUN;
                end else begin
                    kernel_load_cnt <= kernel_load_cnt + 1'b1;
                end
            end

            sending_outputs <= 1'b0;
            depth_out_idx   <= 0;

        end else begin
        // -------------------- STATE: RUN ---------------------
            // Stage 0: accept pixel, update window/line buffers, bump counters
            if (pix_accepted || pix_cnt==H*D*W-1) begin
                if (col_now < W) begin
                    // shift window columns left
                    for (m = 0; m < filtersize; m = m + 1)
                        for (n = 0; n < filtersize-1; n = n + 1) begin
                            window[depth_now][m][n]  <= window[depth_now][m][n+1];
                            window1[depth_now][m][n] <= window1[depth_now][m][n+1];
                        end

                    // fill last column
                    if (filtersize > 1) begin
                        for (m = 0; m < filtersize-1; m = m + 1) begin
                            window[depth_now][m][filtersize-1]  <= linebuff[m][depth_now][col_now];
                            window1[depth_now][m][filtersize-1] <= linebuff1[m][depth_now][col_now];
                        end
                        window[depth_now][filtersize-1][filtersize-1]  <= s_axis_data;
                        window1[depth_now][filtersize-1][filtersize-1] <= s_axis_data;
                    end else begin
                        window[depth_now][0][0]  <= s_axis_data;
                        window1[depth_now][0][0] <= s_axis_data;
                    end

                    // shift line buffers
                    if (filtersize > 1) begin
                        for (m = 0; m < filtersize-2; m = m + 1) begin
                            linebuff[m][depth_now][col_now]  <= linebuff[m+1][depth_now][col_now];
                            linebuff1[m][depth_now][col_now] <= linebuff1[m+1][depth_now][col_now];
                        end
                        linebuff[filtersize-2][depth_now][col_now]  <= s_axis_data;
                        linebuff1[filtersize-2][depth_now][col_now] <= s_axis_data;
                    end

                    // advance pixel counter
                    pix_cnt <= pix_cnt + 1;
                end
            end

            // Latch delayed indices and compute-enable for next cycle compute
            compute_en_d <= compute_en_now;
            row_d   <= row_now;
            col_d   <= col_now;
            depth_d <= depth_now;

            // Stage 1: compute from window UPDATED in the previous clock
            if (compute_en_now || pix_cnt == W*H*D) begin
                for (i = 0; i < num_filters_per_group; i = i + 1) begin : GEN_FILT_SUM
                    integer r, c;
                    reg [ACCW-1:0] acc16;

                    // start from 0 (sign=0, magnitude=0)
                    acc16 = {ACCW{1'b0}};

                    for (r = 0; r < filsize; r = r + 1) begin
                        for (c = 0; c < filsize; c = c + 1) begin
                            acc16 = sm16_add(
                                        acc16,
                                        sm16_mul(
                                            window[depth_d][r*dilation_rate][c*dilation_rate],
                                            kernel[num_filters_per_group*depth_d + i][r][c]
                                        )
                                     );
                        end
                    end
                    out_feature_all_filters_per_group[i] <= acc16;
                end
                sending_outputs <= 1'b1;
                depth_out_idx   <= 0;
            end
        end
    end

    // end-of-frame handling: reset and go back to KLOAD
    if(pix_cnt == W*H*D) begin
        m_axis_tlast <= 1'b1;
        pix_cnt <= 0;

        // State init
        state <= KLOAD;
        kernel_load_cnt <= 0;

        // Clear kernel
        for (i = 0; i < num_filters; i = i + 1)
            for (j = 0; j < filsize; j = j + 1)
                for (k = 0; k < filsize; k = k + 1)
                    kernel[i][j][k] <= {DATAWIDTH{1'b0}};

        sending_outputs <= 1'b0;
        depth_out_idx   <= 0;
        compute_en_d    <= 1'b0;
        row_d <= 0; col_d <= 0; depth_d <= 0;
    end else begin
        m_axis_tlast <= 1'b0;
    end
end

endmodule



