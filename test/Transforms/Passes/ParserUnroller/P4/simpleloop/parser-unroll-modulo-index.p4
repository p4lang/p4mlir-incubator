// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll | FileCheck %s
// The index wraps around the stack: hs[0], hs[1], hs[2], hs[3], hs[0], hs[1],
// and the loop exits when i reaches 6, so nothing is out of bounds.
// (MLIR: floordiv_mod_ub in Affine/unroll.mlir.)
// CHECK-LABEL: p4hir.parser @p(
// CHECK-SAME: %[[ARG0:.*]]: !p4corelib.packet_in {p4hir.dir = #p4hir<dir undir>, p4hir.param_name = "pkt"}, %[[ARG1:.*]]: !p4hir.ref<!headers> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "hdr"})() {
// CHECK-NEXT:   %[[I:.*]] = p4hir.variable ["i"] : <!b8i>
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     %[[C0_B8I:.*]] = p4hir.const #int0_b8i{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C0_B8I]] : !b8i) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[CAST]], %[[I]] : <!b8i>
// CHECK-NEXT:     p4hir.transition to @loop{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_4xh_t>
// CHECK-NEXT:       %[[C0_B32I:.*]] = p4hir.const #int0_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C0_B32I]]] : !p4hir.ref<!arr_4xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_1:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_1]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b8i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL]], %[[C1_B8I]]) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b8i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b8i>
// CHECK-NEXT:     p4hir.transition_select %[[VAL_0]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @loop_1{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_1 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_4xh_t>
// CHECK-NEXT:       %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C1_B32I]]] : !p4hir.ref<!arr_4xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_1:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_1]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b8i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL]], %[[C1_B8I]]) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b8i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b8i>
// CHECK-NEXT:     p4hir.transition_select %[[VAL_0]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @loop_2{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_2 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_4xh_t>
// CHECK-NEXT:       %[[C2_B32I:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C2_B32I]]] : !p4hir.ref<!arr_4xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_1:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_1]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b8i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL]], %[[C1_B8I]]) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b8i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b8i>
// CHECK-NEXT:     p4hir.transition_select %[[VAL_0]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @loop_3{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_3 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_4xh_t>
// CHECK-NEXT:       %[[C3_B32I:.*]] = p4hir.const #int3_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C3_B32I]]] : !p4hir.ref<!arr_4xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_1:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_1]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b8i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL]], %[[C1_B8I]]) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b8i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b8i>
// CHECK-NEXT:     p4hir.transition_select %[[VAL_0]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @loop_4{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_4 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_4xh_t>
// CHECK-NEXT:       %[[C0_B32I:.*]] = p4hir.const #int0_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C0_B32I]]] : !p4hir.ref<!arr_4xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_1:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_1]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b8i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL]], %[[C1_B8I]]) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b8i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b8i>
// CHECK-NEXT:     p4hir.transition_select %[[VAL_0]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @loop_5{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_5 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_4xh_t>
// CHECK-NEXT:       %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C1_B32I]]] : !p4hir.ref<!arr_4xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_1:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_1]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b8i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL]], %[[C1_B8I]]) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b8i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b8i>
// CHECK-NEXT:     p4hir.transition_select %[[VAL_0]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C6_B8I:.*]] = p4hir.const #int6_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C6_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @accept {
// CHECK-NEXT:     p4hir.parser_accept{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @reject {
// CHECK-NEXT:     p4hir.parser_reject{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.transition to @start{{$}}
// CHECK-NEXT: }

@__corelib
extern packet_in {
    void extract<T>(out T hdr);
}

header h_t { bit<8> val; }

struct headers {
    h_t[4] hs;
}

parser p(packet_in pkt, out headers hdr) {
    bit<8> i;

    state start {
        i = 0;
        transition loop;
    }

    state loop {
        pkt.extract(hdr.hs[i % 4]);
        i = i + 1;
        transition select(i) {
            6: accept;
            default: loop;
        }
    }
}
