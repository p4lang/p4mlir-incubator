// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll | FileCheck %s
// The exit is a select on the boolean i < 3: hs[0], hs[1], hs[2] are extracted
// and the third iteration only accepts.
// (MLIR: loop_nest_symbolic_and_min_upper_bound, multi_upper_bound in
// Affine/unroll.mlir.)
// CHECK-LABEL: p4hir.parser @p(
// CHECK-SAME: %[[ARG0:.*]]: !p4corelib.packet_in {p4hir.dir = #p4hir<dir undir>, p4hir.param_name = "pkt"}, %[[ARG1:.*]]: !p4hir.ref<!headers> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "hdr"})() {
// CHECK-NEXT:   %[[I:.*]] = p4hir.variable ["i"] : <!b32i>
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     %[[C0_B32I:.*]] = p4hir.const #int0_b32i{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C0_B32I]] : !b32i) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[CAST]], %[[I]] : <!b32i>
// CHECK-NEXT:     p4hir.transition to @loop{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:       %[[C0_B32I:.*]] = p4hir.const #int0_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C0_B32I]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_1:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_1]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b32i>
// CHECK-NEXT:     %[[C3:.*]] = p4hir.const #int3_infint{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C3]] : !infint) : !b32i{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[LT:.*]] = p4hir.cmp(lt, %[[VAL_0]] : !b32i, %[[CAST]] : !b32i)
// CHECK-NEXT:     p4hir.transition_select %[[LT]] : !p4hir.bool {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[TRUE:.*]] = p4hir.const #true{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[TRUE]]) : !p4hir.set<!p4hir.bool>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!p4hir.bool>
// CHECK-NEXT:       } to @loop_1{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_1 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:       %[[C1_B32I_1:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C1_B32I_1]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b32i>
// CHECK-NEXT:     %[[C3:.*]] = p4hir.const #int3_infint{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C3]] : !infint) : !b32i{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[LT:.*]] = p4hir.cmp(lt, %[[VAL_0]] : !b32i, %[[CAST]] : !b32i)
// CHECK-NEXT:     p4hir.transition_select %[[LT]] : !p4hir.bool {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[TRUE:.*]] = p4hir.const #true{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[TRUE]]) : !p4hir.set<!p4hir.bool>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!p4hir.bool>
// CHECK-NEXT:       } to @loop_2{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_2 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:       %[[C2_B32I:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C2_B32I]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_1:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_1]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b32i>
// CHECK-NEXT:     %[[C3:.*]] = p4hir.const #int3_infint{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C3]] : !infint) : !b32i{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[LT:.*]] = p4hir.cmp(lt, %[[VAL_0]] : !b32i, %[[CAST]] : !b32i)
// CHECK-NEXT:     p4hir.transition_select %[[LT]] : !p4hir.bool {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[FALSE:.*]] = p4hir.const #false{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[FALSE]]) : !p4hir.set<!p4hir.bool>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!p4hir.bool>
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
    h_t[8] hs;
}

parser p(packet_in pkt, out headers hdr) {
    bit<32> i;

    state start {
        i = 0;
        transition loop;
    }

    state loop {
        pkt.extract(hdr.hs[i]);
        i = i + 1;
        transition select(i < 3) {
            true: loop;
            false: accept;
        }
    }
}
