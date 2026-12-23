// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll="max-unroll-depth=3" | FileCheck %s
// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll="max-unroll-depth=2" 2>&1 | FileCheck %s --check-prefix=TOODEEP
// One iteration is @loop followed by @one (2 extracts) or @two (3 extracts),
// so there is no single rate. Clones are keyed by nextIndex and shared between
// paths: the longest chain is loop@0 -> one -> loop@2 -> one -> loop@4 -> one,
// 3 iterations, although the shortest path to each clone is shorter.
// With max-unroll-depth=3 the loop unrolls completely; with 2 it stays rolled.
// TOODEEP: warning: parser loop at state 'loop' needs more than 2 iterations to unroll; skipping. Raise max-unroll-depth to unroll it.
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
// CHECK-NEXT:         %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C1_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @one{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @two{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @one {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @loop_1{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @two {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @loop_2{{$}}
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
// CHECK-NEXT:         %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C1_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @one_1{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @two_1{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @one_1 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @loop_3{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @two_1 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @loop_4{{$}}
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
// CHECK-NEXT:         %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C1_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @one_2{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @two_2{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @one_2 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @loop_4{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @two_2 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @start_outOfBound_0{{$}}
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
// CHECK-NEXT:         %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C1_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @one_3{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @two_3{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @one_3 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @start_outOfBound_0{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_4 {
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
// CHECK-NEXT:         %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C1_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @start_outOfBound_0{{$}}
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
// CHECK-NEXT:   p4hir.state @two_3 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_6xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_6xh_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_6xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @start_outOfBound_0{{$}}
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
    state start {
        transition loop;
    }

    state loop {
        packet.extract(hdr.hs.next);
        transition select(hdr.hs.last.val) {
            0: accept;
            1: one;
            default: two;
        }
    }

    state one {
        packet.extract(hdr.hs.next);
        transition loop;
    }

    state two {
        packet.extract(hdr.hs.next);
        packet.extract(hdr.hs.next);
        transition loop;
    }
}
