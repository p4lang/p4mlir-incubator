// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll="max-unroll-depth=4" | FileCheck %s
// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll="max-unroll-depth=3" 2>&1 | FileCheck %s --check-prefix=TOODEEP
// @fill extracts 2 headers into hs (6) before @loop, so @loop needs
// (6 - 2) / 1 = 4 iterations, not the stack size 6.
// With max-unroll-depth=4 the loop unrolls completely; with 3 it stays rolled.
// TOODEEP: warning: parser loop at state 'loop' needs more than 3 iterations to unroll; skipping. Raise max-unroll-depth to unroll it.
// TOODEEP-LABEL: p4hir.state @loop {
// TOODEEP: to @loop{{$}}
// TOODEEP-NOT: @loop_1
// CHECK-LABEL: p4hir.parser @p(
// CHECK-SAME: %[[ARG0:.*]]: !p4corelib.packet_in {p4hir.dir = #p4hir<dir undir>, p4hir.param_name = "packet"}, %[[ARG1:.*]]: !p4hir.ref<!headers> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "hdr"})() {
// CHECK-NEXT:   %[[N:.*]] = p4hir.variable ["n"] : <!b8i>
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     %[[C0_B8I:.*]] = p4hir.const #int0_b8i{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C0_B8I]] : !b8i) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[CAST]], %[[N]] : <!b8i>
// CHECK-NEXT:     p4hir.transition to @fill{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @fill {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[N]] : <!b8i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL]], %[[C1_B8I]]) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[N]] : <!b8i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[N]] : <!b8i>
// CHECK-NEXT:     p4hir.transition_select %[[VAL_0]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @fill_1{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @fill_1 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[N]] : <!b8i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL]], %[[C1_B8I]]) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[N]] : <!b8i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[N]] : <!b8i>
// CHECK-NEXT:     p4hir.transition_select %[[VAL_0]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C2_B8I:.*]] = p4hir.const #int2_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C2_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @loop{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_6xh_t{{$}}
// CHECK-NEXT:     %[[C2_B32I:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C2_B32I]]] : !arr_6xh_t, !b32i{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["val"] : !h_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[VAL_0]] : !b8i {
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
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_6xh_t{{$}}
// CHECK-NEXT:     %[[C3_B32I:.*]] = p4hir.const #int3_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C3_B32I]]] : !arr_6xh_t, !b32i{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["val"] : !h_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[VAL_0]] : !b8i {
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
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_6xh_t{{$}}
// CHECK-NEXT:     %[[C4_B32I:.*]] = p4hir.const #int4_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C4_B32I]]] : !arr_6xh_t, !b32i{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["val"] : !h_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[VAL_0]] : !b8i {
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
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_6xh_t{{$}}
// CHECK-NEXT:     %[[C5_B32I:.*]] = p4hir.const #int5_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C5_B32I]]] : !arr_6xh_t, !b32i{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["val"] : !h_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[VAL_0]] : !b8i {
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
    h_t[6] hs;
}

parser p(packet_in packet, out headers hdr) {
    bit<8> n;

    state start {
        n = 0;
        transition fill;
    }

    state fill {
        packet.extract(hdr.hs.next);
        n = n + 1;
        transition select(n) {
            2: loop;
            default: fill;
        }
    }

    state loop {
        packet.extract(hdr.hs.next);
        transition select(hdr.hs.last.val) {
            0: accept;
            default: loop;
        }
    }
}
