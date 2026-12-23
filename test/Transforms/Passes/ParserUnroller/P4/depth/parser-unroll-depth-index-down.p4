// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll="max-unroll-depth=5" | FileCheck %s
// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll="max-unroll-depth=4" 2>&1 | FileCheck %s --check-prefix=TOODEEP
// j counts down from 4: hs[4] .. hs[0] are in bounds for hs (5); j - 1 then
// wraps to 0xFFFFFFFF, which is out of bounds, so the loop unrolls to 5
// iterations.
// With max-unroll-depth=5 the loop unrolls completely; with 4 it stays rolled.
// TOODEEP: warning: parser loop at state 'loop' needs more than 4 iterations to unroll; skipping. Raise max-unroll-depth to unroll it.
// TOODEEP-LABEL: p4hir.state @loop {
// TOODEEP: to @loop{{$}}
// TOODEEP-NOT: @loop_1
// CHECK-LABEL: p4hir.parser @p(
// CHECK-SAME: %[[ARG0:.*]]: !p4corelib.packet_in {p4hir.dir = #p4hir<dir undir>, p4hir.param_name = "packet"}, %[[ARG1:.*]]: !p4hir.ref<!headers> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "hdr"})() {
// CHECK-NEXT:   %[[J:.*]] = p4hir.variable ["j"] : <!b32i>
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     %[[C4_B32I:.*]] = p4hir.const #int4_b32i{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C4_B32I]] : !b32i) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[CAST]], %[[J]] : <!b32i>
// CHECK-NEXT:     p4hir.transition to @loop{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_5xh_t>
// CHECK-NEXT:       %[[C4_B32I_2:.*]] = p4hir.const #int4_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C4_B32I_2]]] : !p4hir.ref<!arr_5xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_3:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_3]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:     %[[SUB:.*]] = p4hir.binop(sub, %[[VAL]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[SUB]], %[[J]] : <!b32i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL_0]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_5xh_t{{$}}
// CHECK-NEXT:     %[[C4_B32I:.*]] = p4hir.const #int4_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C4_B32I]]] : !arr_5xh_t, !b32i{{$}}
// CHECK-NEXT:     %[[VAL_1:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["val"] : !h_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[VAL_1]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C0_B8I:.*]] = p4hir.const #int0_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C0_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @loop_1{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_1 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_5xh_t>
// CHECK-NEXT:       %[[C3_B32I_2:.*]] = p4hir.const #int3_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C3_B32I_2]]] : !p4hir.ref<!arr_5xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_3:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_3]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:     %[[SUB:.*]] = p4hir.binop(sub, %[[VAL]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[SUB]], %[[J]] : <!b32i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL_0]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_5xh_t{{$}}
// CHECK-NEXT:     %[[C3_B32I:.*]] = p4hir.const #int3_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C3_B32I]]] : !arr_5xh_t, !b32i{{$}}
// CHECK-NEXT:     %[[VAL_1:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["val"] : !h_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[VAL_1]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C0_B8I:.*]] = p4hir.const #int0_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C0_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @loop_2{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_2 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_5xh_t>
// CHECK-NEXT:       %[[C2_B32I_2:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C2_B32I_2]]] : !p4hir.ref<!arr_5xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_3:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_3]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:     %[[SUB:.*]] = p4hir.binop(sub, %[[VAL]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[SUB]], %[[J]] : <!b32i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL_0]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_5xh_t{{$}}
// CHECK-NEXT:     %[[C2_B32I:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C2_B32I]]] : !arr_5xh_t, !b32i{{$}}
// CHECK-NEXT:     %[[VAL_1:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["val"] : !h_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[VAL_1]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C0_B8I:.*]] = p4hir.const #int0_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C0_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @loop_3{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_3 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_5xh_t>
// CHECK-NEXT:       %[[C1_B32I_3:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C1_B32I_3]]] : !p4hir.ref<!arr_5xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_4]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:     %[[SUB:.*]] = p4hir.binop(sub, %[[VAL]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[SUB]], %[[J]] : <!b32i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL_0]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_5xh_t{{$}}
// CHECK-NEXT:     %[[C1_B32I_1:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C1_B32I_1]]] : !arr_5xh_t, !b32i{{$}}
// CHECK-NEXT:     %[[VAL_2:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["val"] : !h_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[VAL_2]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C0_B8I:.*]] = p4hir.const #int0_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C0_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @loop_4{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_4 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_5xh_t>
// CHECK-NEXT:       %[[C0_B32I_2:.*]] = p4hir.const #int0_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C0_B32I_2]]] : !p4hir.ref<!arr_5xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_3:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_3]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:     %[[SUB:.*]] = p4hir.binop(sub, %[[VAL]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[SUB]], %[[J]] : <!b32i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL_0]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_5xh_t{{$}}
// CHECK-NEXT:     %[[C0_B32I:.*]] = p4hir.const #int0_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C0_B32I]]] : !arr_5xh_t, !b32i{{$}}
// CHECK-NEXT:     %[[VAL_1:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["val"] : !h_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[VAL_1]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C0_B8I:.*]] = p4hir.const #int0_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C0_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @start_outOfBound_0{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @accept {
// CHECK-NEXT:     p4hir.parser_accept{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @reject {
// CHECK-NEXT:     p4hir.parser_reject{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @start_outOfBound_0 {
// CHECK-NEXT:     p4hir.parser_reject with error #error_StackOutOfBounds{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.transition to @start{{$}}
// CHECK-NEXT: }

@__corelib
extern packet_in {
    void extract<T>(out T hdr);
}

header h_t { bit<8> val; }

struct headers {
    h_t[5] hs;
}

parser p(packet_in packet, out headers hdr) {
    bit<32> j;

    state start {
        j = 4;
        transition loop;
    }

    state loop {
        packet.extract(hdr.hs[j]);
        j = j - 1;
        transition select(hdr.hs[j + 1].val) {
            0: accept;
            default: loop;
        }
    }
}
