// emg_head_decide — the head board's decision unit (v3, Phase 2d; DESIGN.md D4, D6).
//
// Takes the K + 1 totals the board chain delivers (emg_chain_link: tot_valid, tot_idx, tot_val,
// tot_last), one every 32 cycles, in order: the K class-row totals D_0 .. D_K-1, then the strength
// sum S. Golden model: golden_model.head_decide() and golden_model.ConfirmState.
//   1. scale     each row total is shifted left by its row's power-of-2 scale:  X_c = D_c << sh_c
//                (sh_c = e_c - min e, 0..15), so all rows compare on one scale; 32 + 15 = 47 bits
//   2. argmax    running maximum over the rows as they arrive; a later row wins only if STRICTLY
//                larger (ties keep the lower row, as numpy argmax)
//   3. rest gate on the last word: rest = gate_en and S < T_REST (strength below the user's threshold)
//   4. group     row = rest ? rest_row : best row;  group = rest ? rest_group : group_table[row]
//   5. confirm-M the confirmed group changes to g only after M equal groups in a row (counted over
//                valid decisions only); before the first confirmed group it is 7 ("none")
//   6. command   (v3 Phase 6, 19 Dec 2026, DESIGN.md D22) the hand command after confirm-M, from the
//                user-level study (make_case_v3.py --switch-study .. --switch-study3): Rest holds the hand,
//                a group that is not the one moving the hand must last longer before the hand follows it:
//                  start   after Rest (or before any command): cfg_cmd_start more valid decisions
//                  switch  while another group moves the hand: cfg_cmd_switch more valid decisions
//                (the hand holds meanwhile; the group it last followed stays the one a switch is counted
//                from). cmd_group = the group moving the hand (0..5), or the Rest group's code 6 = hold.
//   7. speed     cmd_speed (0..255, 255 = full speed) = min(ramp, min(255, S >> cfg_spd_sh)) while a command
//                moves the hand, 0 on hold. ramp = cfg_spd_step on the first decision of a command, then
//                + cfg_spd_step per decision (saturating at 255); a new command starts the ramp again.
//                cfg_spd_sh puts full speed at the user's strength (set by the microcontroller at
//                calibration). Golden model: golden_model.CommandState.
//   8. PWM       cmd_pwm = 1 for cmd_speed of every 256 clock cycles (3.9 kHz at 1 MHz), for a motor driver;
//                its counter runs only while cmd_speed > 0.
// in_valid says whether this read-out counts (warm-up over); an invalid one gives no decision and
// does not step confirm-M or the command.
//
// K needs no setting here: the chain's words come in order and tot_last marks the strength sum.
// Settings (from emg_cfg_regs in Phase 3): the 13 row shifts (4 bits each), the 13-entry group
// table (3 bits each), the Rest row (15 = the model has no Rest row) and group, gate on/off, T_REST,
// and M (1..15; 0 acts as 1); the command settings (0x7E4): start and switch counts (0..15), speed shift
// (0..31) and speed step (0..255). Their reset values (0, 0, 0, 255) make the command follow confirm-M at
// once at full speed.
`default_nettype none

module emg_head_decide #(
    parameter KMAX = 13,
    parameter WB   = 32
) (
    input  wire                 clk,
    input  wire                 rst_n,

    // settings
    input  wire [4*KMAX-1:0]    cfg_sh,          // row c's shift in bits [4c +: 4]
    input  wire [3*KMAX-1:0]    cfg_group,       // row c's group in bits [3c +: 3]
    input  wire [3:0]           cfg_rest_row,    // the Rest row (15 = none)
    input  wire [2:0]           cfg_rest_group,  // the group reported on the rest gate
    input  wire                 cfg_gate_en,     // strength gate on
    input  wire [WB-1:0]        cfg_t_rest,      // T_REST (unsigned)
    input  wire [3:0]           cfg_confirm_m,   // M, 1..15 (0 acts as 1)
    input  wire [3:0]           cfg_cmd_start,   // extra valid decisions before a start after Rest
    input  wire [3:0]           cfg_cmd_switch,  // extra valid decisions before a change of moving group
    input  wire [4:0]           cfg_spd_sh,      // speed = S >> cfg_spd_sh, saturating at 255
    input  wire [7:0]           cfg_spd_step,    // speed ramp step per decision

    // totals from the board chain (head)
    input  wire                 tot_valid,
    input  wire [3:0]           tot_idx,
    input  wire signed [WB-1:0] tot_val,
    input  wire                 tot_last,        // the strength sum (word K)
    input  wire                 in_valid,        // this read-out counts (after the warm-up)

    // decision
    output reg                  dec_valid,       // 1-cycle pulse per counted decision
    output reg  [3:0]           dec_row,         // winning row (or the Rest row on the gate)
    output reg  [2:0]           dec_group,       // its group (before confirm-M)
    output reg                  dec_rest,        // the strength gate fired
    output reg  [2:0]           conf_group,      // confirmed group, held (7 = none yet)
    output reg  [2:0]           cmd_group,       // the group moving the hand (0..5), 6 = hold
    output reg  [7:0]           cmd_speed,       // its speed 0..255 (0 on hold)
    output wire                 cmd_pwm          // cmd_speed as a duty cycle out of 256 clock cycles
);
    localparam XB = WB + 15;                        // scaled score width: 47 bits
    localparam [2:0] GROUP_NONE = 3'd7;
    localparam [2:0] HOLD       = 3'd6;             // the Rest group's code: no command, the hand holds

    // ------------------------------------------------------------------ 1-2. scale and argmax
    wire [3:0]           sh_cur = cfg_sh[4*tot_idx +: 4];
    wire signed [XB-1:0] x_ext  = {{(XB-WB){tot_val[WB-1]}}, tot_val};     // sign-extend to 47 bits
    wire signed [XB-1:0] x      = x_ext <<< sh_cur;                         // D_c << sh_c

    reg  signed [XB-1:0] best;
    reg         [3:0]    best_row;

    wire take = (tot_idx == 4'd0) || (x > best);    // row 0 always loads; later rows only if larger

    // ------------------------------------------------------------------ 3-4. gate and group
    wire       rest    = cfg_gate_en && (tot_val < $signed({1'b0, cfg_t_rest}));   // S >= 0, T unsigned
    wire [3:0] row_fin = rest ? cfg_rest_row : best_row;
    wire [2:0] grp_fin = rest ? cfg_rest_group : cfg_group[3*best_row +: 3];

    // ------------------------------------------------------------------ 5. confirm-M
    wire [3:0] m_eff   = (cfg_confirm_m == 4'd0) ? 4'd1 : cfg_confirm_m;
    reg  [2:0] last_g;
    reg        have_last;
    reg  [3:0] run;                                 // equal groups in a row, saturates at 15
    wire       same    = have_last && (grp_fin == last_g);
    wire [3:0] run_nxt = same ? ((run == 4'd15) ? 4'd15 : run + 4'd1) : 4'd1;

    wire [2:0] conf_nxt = (grp_fin != conf_group && run_nxt >= m_eff) ? grp_fin : conf_group;

    // ------------------------------------------------------------------ 6. command
    reg  [2:0] active;                              // the group the hand last followed (HOLD after Rest)
    reg  [2:0] pend;                                // the group waiting to move the hand (HOLD = none)
    reg  [4:0] pcnt;                                // its valid decisions in a row, saturates at 31
    wire       is_cmd   = (conf_nxt < HOLD);        // groups 0..5 move the hand; Rest (6) and none (7) hold
    wire [4:0] pcnt_nxt = (conf_nxt == pend) ? ((pcnt == 5'd31) ? 5'd31 : pcnt + 5'd1) : 5'd1;
    wire [3:0] need     = (active == HOLD) ? cfg_cmd_start : cfg_cmd_switch;
    wire       go       = is_cmd && (conf_nxt == active || pcnt_nxt > {1'b0, need});
    wire [2:0] cmd_nxt  = go ? conf_nxt : HOLD;

    // ------------------------------------------------------------------ 7. speed
    reg  [7:0] ramp;
    wire [WB-1:0] s_sh   = tot_val >> cfg_spd_sh;    // S >= 0 always (a sum of absolute values)
    wire [7:0]    s_spd  = (|s_sh[WB-1:8]) ? 8'd255 : s_sh[7:0];
    wire [8:0]    r_sum  = {1'b0, ramp} + {1'b0, cfg_spd_step};
    wire [7:0]    r_up   = r_sum[8] ? 8'd255 : r_sum[7:0];
    wire [7:0]    r_nxt  = (cmd_nxt == HOLD) ? 8'd0 : ((cmd_nxt == cmd_group) ? r_up : cfg_spd_step);
    wire [7:0]    spd_nxt = (cmd_nxt == HOLD) ? 8'd0 : ((r_nxt < s_spd) ? r_nxt : s_spd);

    // ------------------------------------------------------------------ 8. PWM
    reg  [7:0] pwm_cnt;
    assign cmd_pwm = (pwm_cnt < cmd_speed);
    always @(posedge clk or negedge rst_n)
        if (!rst_n)                 pwm_cnt <= 8'd0;
        else if (cmd_speed == 8'd0) pwm_cnt <= 8'd0;
        else                        pwm_cnt <= pwm_cnt + 8'd1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            best <= 0; best_row <= 4'd0;
            dec_valid <= 1'b0; dec_row <= 4'd0; dec_group <= 3'd0; dec_rest <= 1'b0;
            conf_group <= GROUP_NONE; last_g <= 3'd0; have_last <= 1'b0; run <= 4'd0;
            cmd_group <= HOLD; cmd_speed <= 8'd0; active <= HOLD; pend <= HOLD; pcnt <= 5'd0; ramp <= 8'd0;
        end else begin
            dec_valid <= 1'b0;
            if (tot_valid && !tot_last && take) begin
                best     <= x;
                best_row <= tot_idx;
            end
            if (tot_valid && tot_last && in_valid) begin
                dec_valid <= 1'b1;
                dec_row   <= row_fin;
                dec_group <= grp_fin;
                dec_rest  <= rest;
                last_g    <= grp_fin;
                have_last <= 1'b1;
                run       <= run_nxt;
                conf_group <= conf_nxt;
                cmd_group  <= cmd_nxt;
                cmd_speed  <= spd_nxt;
                ramp       <= r_nxt;
                if (!is_cmd) active <= HOLD;            // Rest: the next command is a start
                else if (go) active <= conf_nxt;        // (while a group waits, active stays)
                if (!is_cmd || go) begin                // Rest, or the hand follows: nothing waits
                    pend <= HOLD;
                    pcnt <= 5'd0;
                end else begin                          // a new group waits for its extra decisions
                    pend <= conf_nxt;
                    pcnt <= pcnt_nxt;
                end
            end
        end
    end
endmodule

`default_nettype wire
