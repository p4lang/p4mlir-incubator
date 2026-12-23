// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll | FileCheck %s
// Adapted from p4c testdata/p4_16_samples/gauntlet_parser_test_4.p4.
// The second extract runs only when h1[0].x == 1, so the stack advances by 1
// or 2 per iteration. The if is split into states (@start_pre_0 selects on
// the condition, @start_true_0 holds the then branch, both join in
// @start_post_0) and each branch is tracked separately:
//   start: h1[0], x != 1 -> lastIndex 0 -> accept
//                 x == 1 -> h1[1], lastIndex 1 -> start_1 -> out of bounds
// CHECK-LABEL: p4hir.parser @P(
// CHECK-SAME: %[[ARG0:.*]]: !p4corelib.packet_in {p4hir.dir = #p4hir<dir undir>, p4hir.param_name = "p"}, %[[ARG1:.*]]: !p4hir.ref<!Headers> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "h"})() {
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     p4hir.transition to @start_pre_0{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @start_pre_0 {
// CHECK-NEXT:     %[[H1_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["h1"] : <!Headers>
// CHECK-NEXT:     p4hir.header_stack_extract_next %[[H1_FIELD_REF]] : !p4hir.ref<!hs_2xH> {
// CHECK-NEXT:       %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H1_FIELD_REF]]["data"] : <!hs_2xH>
// CHECK-NEXT:       %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H1_FIELD_REF]]["nextIndex"] : <!hs_2xH>
// CHECK-NEXT:       %[[VAL_0:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:       %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_0]]] : !p4hir.ref<!arr_2xH>, !b32i{{$}}
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!H>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!H> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL_1:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!H>
// CHECK-NEXT:       p4hir.assign %[[VAL_1]], %[[ELT_REF]] : <!H>
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!Headers>
// CHECK-NEXT:     %[[H1:.*]] = p4hir.struct_extract %[[VAL]]["h1"] : !Headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[H1]]["data"] : !hs_2xH{{$}}
// CHECK-NEXT:     %[[C0_B32I:.*]] = p4hir.const #int0_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C0_B32I]]] : !arr_2xH, !b32i{{$}}
// CHECK-NEXT:     %[[X:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["x"] : !H{{$}}
// CHECK-NEXT:     %[[C1:.*]] = p4hir.const #int1_infint{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C1]] : !infint) : !b8i{{$}}
// CHECK-NEXT:     %[[EQ:.*]] = p4hir.cmp(eq, %[[X]] : !b8i, %[[CAST]] : !b8i)
// CHECK-NEXT:     p4hir.transition_select %[[EQ]] : !p4hir.bool {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[TRUE:.*]] = p4hir.const #true{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[TRUE]]) : !p4hir.set<!p4hir.bool>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!p4hir.bool>
// CHECK-NEXT:       } to @start_true_0{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @start_post_0{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @start_true_0 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[H1_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["h1"] : <!Headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[H1_FIELD_REF]] : !p4hir.ref<!hs_2xH> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H1_FIELD_REF]]["data"] : <!hs_2xH>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H1_FIELD_REF]]["nextIndex"] : <!hs_2xH>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_2xH>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!H>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!H> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!H>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[ELT_REF]] : <!H>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @start_post_0_1{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @start_post_0 {
// CHECK-NEXT:     %[[C0_B32I:.*]] = p4hir.const #int0_b32i{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[C0_B32I]] : !b32i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C0_B32I_0:.*]] = p4hir.const #int0_b32i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C0_B32I_0]]) : !p4hir.set<!b32i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b32i>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @start_1 {
// CHECK-NEXT:     p4hir.transition to @start_outOfBound_0{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @start_post_0_1 {
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[C1_B32I]] : !b32i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @start_1{{$}}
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
    T lookahead<T>();
}

header H {
    bit<8> x;
}

struct Headers {
    H[2] h1;
}

parser P(packet_in p, out Headers h) {
    state start {
        p.extract(h.h1.next);
        if (h.h1[0].x == 1) {
            p.extract(h.h1.next);
        }
        transition select(h.h1.lastIndex) {
            0: accept;
            _: start;
        }
    }
}
