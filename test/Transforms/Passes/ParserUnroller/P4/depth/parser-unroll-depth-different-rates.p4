// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll="max-unroll-depth=4" | FileCheck %s
// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll="max-unroll-depth=3" 2>&1 | FileCheck %s --check-prefix=TOODEEP
// Two stacks advanced at different rates: big (8) gets two extracts per
// iteration, small (6) one. big runs out after 4 iterations while small is
// only at index 4, so the bound is min(8 / 2, 6 / 1) = 4, not the smaller
// stack size 6.
// With max-unroll-depth=4 the loop unrolls completely; with 3 it stays rolled.
// TOODEEP: warning: parser loop at state 'loop' needs more than 3 iterations to unroll; skipping. Raise max-unroll-depth to unroll it.
// TOODEEP-LABEL: p4hir.state @loop {
// TOODEEP: to @loop{{$}}
// TOODEEP-NOT: @loop_1
// CHECK-LABEL: p4hir.parser @p(
// CHECK-SAME: %[[ARG0:.*]]: !p4corelib.packet_in {p4hir.dir = #p4hir<dir undir>, p4hir.param_name = "packet"}, %[[ARG1:.*]]: !p4hir.ref<!headers> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "hdr"})() {
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     p4hir.transition to @loop{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[BIG_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["big"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[BIG_FIELD_REF]] : !p4hir.ref<!hs_8xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["nextIndex"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[BIG_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["big"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[BIG_FIELD_REF]] : !p4hir.ref<!hs_8xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["nextIndex"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[SMALL_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["small"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[SMALL_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[SMALL_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[SMALL_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[SMALL:.*]] = p4hir.struct_extract %[[VAL]]["small"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[SMALL]]["data"] : !hs_6xh_t{{$}}
// CHECK-NEXT:     %[[C0_B32I:.*]] = p4hir.const #int0_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C0_B32I]]] : !arr_6xh_t, !b32i{{$}}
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
// CHECK-NEXT:       %[[BIG_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["big"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[BIG_FIELD_REF]] : !p4hir.ref<!hs_8xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["nextIndex"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[BIG_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["big"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[BIG_FIELD_REF]] : !p4hir.ref<!hs_8xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["nextIndex"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[SMALL_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["small"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[SMALL_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[SMALL_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[SMALL_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[SMALL:.*]] = p4hir.struct_extract %[[VAL]]["small"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[SMALL]]["data"] : !hs_6xh_t{{$}}
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C1_B32I]]] : !arr_6xh_t, !b32i{{$}}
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
// CHECK-NEXT:       %[[BIG_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["big"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[BIG_FIELD_REF]] : !p4hir.ref<!hs_8xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["nextIndex"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[BIG_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["big"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[BIG_FIELD_REF]] : !p4hir.ref<!hs_8xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["nextIndex"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[SMALL_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["small"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[SMALL_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[SMALL_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[SMALL_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[SMALL:.*]] = p4hir.struct_extract %[[VAL]]["small"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[SMALL]]["data"] : !hs_6xh_t{{$}}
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
// CHECK-NEXT:       } to @loop_3{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_3 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[BIG_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["big"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[BIG_FIELD_REF]] : !p4hir.ref<!hs_8xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["nextIndex"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[BIG_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["big"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[BIG_FIELD_REF]] : !p4hir.ref<!hs_8xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[BIG_FIELD_REF]]["nextIndex"] : <!hs_8xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[SMALL_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["small"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[SMALL_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[SMALL_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[SMALL_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[SMALL:.*]] = p4hir.struct_extract %[[VAL]]["small"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[SMALL]]["data"] : !hs_6xh_t{{$}}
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
    h_t[8] big;
    h_t[6] small;
}

parser p(packet_in packet, out headers hdr) {
    state start {
        transition loop;
    }

    state loop {
        packet.extract(hdr.big.next);
        packet.extract(hdr.big.next);
        packet.extract(hdr.small.next);
        transition select(hdr.small.last.val) {
            0: accept;
            default: loop;
        }
    }
}
