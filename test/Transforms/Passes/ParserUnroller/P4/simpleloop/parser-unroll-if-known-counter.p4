// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll | FileCheck %s
// The if condition depends only on the counter i, which is known in every
// iteration, so only the taken branch runs: j is 2 after the first iteration
// and grows by 1 afterwards. The loop unrolls for hs[2] .. hs[7] and the
// iteration that would extract hs[8] is out of bounds. i is part of the clone
// key because it selects the branch.
// CHECK-LABEL: p4hir.parser @p(
// CHECK-SAME: %[[ARG0:.*]]: !p4corelib.packet_in {p4hir.dir = #p4hir<dir undir>, p4hir.param_name = "pkt"}, %[[ARG1:.*]]: !p4hir.ref<!headers> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "hdr"})() {
// CHECK-NEXT:   %[[I:.*]] = p4hir.variable ["i"] : <!b32i>
// CHECK-NEXT:   %[[J:.*]] = p4hir.variable ["j"] : <!b32i>
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     %[[C0_B32I:.*]] = p4hir.const #int0_b32i{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C0_B32I]] : !b32i) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[CAST]], %[[I]] : <!b32i>
// CHECK-NEXT:     %[[C0_B32I_0:.*]] = p4hir.const #int0_b32i{{$}}
// CHECK-NEXT:     %[[CAST_1:.*]] = p4hir.cast(%[[C0_B32I_0]] : !b32i) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[CAST_1]], %[[J]] : <!b32i>
// CHECK-NEXT:     p4hir.transition to @loop{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop {
// CHECK-NEXT:     %[[C0:.*]] = p4hir.const #int0_infint{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C0]] : !infint) : !b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[EQ:.*]] = p4hir.cmp(eq, %[[VAL]] : !b32i, %[[CAST]] : !b32i)
// CHECK-NEXT:     p4hir.if %[[EQ]] {
// CHECK-NEXT:       %[[C2_B32I_3:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD_5:.*]] = p4hir.binop(add, %[[VAL_4]], %[[C2_B32I_3]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD_5]], %[[J]] : <!b32i>
// CHECK-NEXT:     } else {
// CHECK-NEXT:       %[[C1_B32I_3:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD_5:.*]] = p4hir.binop(add, %[[VAL_4]], %[[C1_B32I_3]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD_5]], %[[J]] : <!b32i>
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:       %[[C2_B32I_3:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C2_B32I_3]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_4]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL_0]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b32i>
// CHECK-NEXT:     %[[VAL_1:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL_1]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_8xh_t{{$}}
// CHECK-NEXT:     %[[C2_B32I:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C2_B32I]]] : !arr_8xh_t, !b32i{{$}}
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
// CHECK-NEXT:       } to @loop_1{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_1 {
// CHECK-NEXT:     %[[C0:.*]] = p4hir.const #int0_infint{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C0]] : !infint) : !b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[EQ:.*]] = p4hir.cmp(eq, %[[VAL]] : !b32i, %[[CAST]] : !b32i)
// CHECK-NEXT:     p4hir.if %[[EQ]] {
// CHECK-NEXT:       %[[C2_B32I:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:       %[[VAL_3:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD_4:.*]] = p4hir.binop(add, %[[VAL_3]], %[[C2_B32I]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD_4]], %[[J]] : <!b32i>
// CHECK-NEXT:     } else {
// CHECK-NEXT:       %[[C1_B32I_3:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD_5:.*]] = p4hir.binop(add, %[[VAL_4]], %[[C1_B32I_3]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD_5]], %[[J]] : <!b32i>
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:       %[[C3_B32I_3:.*]] = p4hir.const #int3_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C3_B32I_3]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_4]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL_0]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b32i>
// CHECK-NEXT:     %[[VAL_1:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL_1]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_8xh_t{{$}}
// CHECK-NEXT:     %[[C3_B32I:.*]] = p4hir.const #int3_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C3_B32I]]] : !arr_8xh_t, !b32i{{$}}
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
// CHECK-NEXT:       } to @loop_2{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_2 {
// CHECK-NEXT:     %[[C0:.*]] = p4hir.const #int0_infint{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C0]] : !infint) : !b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[EQ:.*]] = p4hir.cmp(eq, %[[VAL]] : !b32i, %[[CAST]] : !b32i)
// CHECK-NEXT:     p4hir.if %[[EQ]] {
// CHECK-NEXT:       %[[C2_B32I:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:       %[[VAL_3:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD_4:.*]] = p4hir.binop(add, %[[VAL_3]], %[[C2_B32I]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD_4]], %[[J]] : <!b32i>
// CHECK-NEXT:     } else {
// CHECK-NEXT:       %[[C1_B32I_3:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD_5:.*]] = p4hir.binop(add, %[[VAL_4]], %[[C1_B32I_3]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD_5]], %[[J]] : <!b32i>
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:       %[[C4_B32I_3:.*]] = p4hir.const #int4_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C4_B32I_3]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_4]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL_0]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b32i>
// CHECK-NEXT:     %[[VAL_1:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL_1]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_8xh_t{{$}}
// CHECK-NEXT:     %[[C4_B32I:.*]] = p4hir.const #int4_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C4_B32I]]] : !arr_8xh_t, !b32i{{$}}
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
// CHECK-NEXT:       } to @loop_3{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_3 {
// CHECK-NEXT:     %[[C0:.*]] = p4hir.const #int0_infint{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C0]] : !infint) : !b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[EQ:.*]] = p4hir.cmp(eq, %[[VAL]] : !b32i, %[[CAST]] : !b32i)
// CHECK-NEXT:     p4hir.if %[[EQ]] {
// CHECK-NEXT:       %[[C2_B32I:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:       %[[VAL_3:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD_4:.*]] = p4hir.binop(add, %[[VAL_3]], %[[C2_B32I]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD_4]], %[[J]] : <!b32i>
// CHECK-NEXT:     } else {
// CHECK-NEXT:       %[[C1_B32I_3:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD_5:.*]] = p4hir.binop(add, %[[VAL_4]], %[[C1_B32I_3]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD_5]], %[[J]] : <!b32i>
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:       %[[C5_B32I_3:.*]] = p4hir.const #int5_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C5_B32I_3]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_4]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL_0]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b32i>
// CHECK-NEXT:     %[[VAL_1:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL_1]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_8xh_t{{$}}
// CHECK-NEXT:     %[[C5_B32I:.*]] = p4hir.const #int5_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C5_B32I]]] : !arr_8xh_t, !b32i{{$}}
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
// CHECK-NEXT:     %[[C0:.*]] = p4hir.const #int0_infint{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C0]] : !infint) : !b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[EQ:.*]] = p4hir.cmp(eq, %[[VAL]] : !b32i, %[[CAST]] : !b32i)
// CHECK-NEXT:     p4hir.if %[[EQ]] {
// CHECK-NEXT:       %[[C2_B32I:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:       %[[VAL_3:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD_4:.*]] = p4hir.binop(add, %[[VAL_3]], %[[C2_B32I]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD_4]], %[[J]] : <!b32i>
// CHECK-NEXT:     } else {
// CHECK-NEXT:       %[[C1_B32I_3:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD_5:.*]] = p4hir.binop(add, %[[VAL_4]], %[[C1_B32I_3]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD_5]], %[[J]] : <!b32i>
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:       %[[C6_B32I_3:.*]] = p4hir.const #int6_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C6_B32I_3]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_4]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL_0]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b32i>
// CHECK-NEXT:     %[[VAL_1:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL_1]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_8xh_t{{$}}
// CHECK-NEXT:     %[[C6_B32I:.*]] = p4hir.const #int6_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C6_B32I]]] : !arr_8xh_t, !b32i{{$}}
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
// CHECK-NEXT:       } to @loop_5{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_5 {
// CHECK-NEXT:     %[[C0:.*]] = p4hir.const #int0_infint{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C0]] : !infint) : !b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[EQ:.*]] = p4hir.cmp(eq, %[[VAL]] : !b32i, %[[CAST]] : !b32i)
// CHECK-NEXT:     p4hir.if %[[EQ]] {
// CHECK-NEXT:       %[[C2_B32I:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:       %[[VAL_3:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD_4:.*]] = p4hir.binop(add, %[[VAL_3]], %[[C2_B32I]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD_4]], %[[J]] : <!b32i>
// CHECK-NEXT:     } else {
// CHECK-NEXT:       %[[C1_B32I_3:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD_5:.*]] = p4hir.binop(add, %[[VAL_4]], %[[C1_B32I_3]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD_5]], %[[J]] : <!b32i>
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_8xh_t>
// CHECK-NEXT:       %[[C7_B32I_3:.*]] = p4hir.const #int7_b32i{{$}}
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[C7_B32I_3]]] : !p4hir.ref<!arr_8xh_t>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_4:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL_4]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[ADD:.*]] = p4hir.binop(add, %[[VAL_0]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     p4hir.assign %[[ADD]], %[[I]] : <!b32i>
// CHECK-NEXT:     %[[VAL_1:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HS:.*]] = p4hir.struct_extract %[[VAL_1]]["hs"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HS]]["data"] : !hs_8xh_t{{$}}
// CHECK-NEXT:     %[[C7_B32I:.*]] = p4hir.const #int7_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C7_B32I]]] : !arr_8xh_t, !b32i{{$}}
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
// CHECK-NEXT:       } to @loop_6{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @accept {
// CHECK-NEXT:     p4hir.parser_accept{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @reject {
// CHECK-NEXT:     p4hir.parser_reject{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop_6 {
// CHECK-NEXT:     %[[C0:.*]] = p4hir.const #int0_infint{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C0]] : !infint) : !b32i{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[I]] : <!b32i>
// CHECK-NEXT:     %[[EQ:.*]] = p4hir.cmp(eq, %[[VAL]] : !b32i, %[[CAST]] : !b32i)
// CHECK-NEXT:     p4hir.if %[[EQ]] {
// CHECK-NEXT:       %[[C2_B32I:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:       %[[VAL_0:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD:.*]] = p4hir.binop(add, %[[VAL_0]], %[[C2_B32I]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD]], %[[J]] : <!b32i>
// CHECK-NEXT:     } else {
// CHECK-NEXT:       %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:       %[[VAL_0:.*]] = p4hir.read %[[J]] : <!b32i>
// CHECK-NEXT:       %[[ADD:.*]] = p4hir.binop(add, %[[VAL_0]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:       p4hir.assign %[[ADD]], %[[J]] : <!b32i>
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
    h_t[8] hs;
}

parser p(packet_in pkt, out headers hdr) {
    bit<32> i;
    bit<32> j;

    state start {
        i = 0;
        j = 0;
        transition loop;
    }

    state loop {
        if (i == 0) {
            j = j + 2;
        } else {
            j = j + 1;
        }
        pkt.extract(hdr.hs[j]);
        i = i + 1;
        transition select(hdr.hs[j].val) {
            0: accept;
            default: loop;
        }
    }
}
