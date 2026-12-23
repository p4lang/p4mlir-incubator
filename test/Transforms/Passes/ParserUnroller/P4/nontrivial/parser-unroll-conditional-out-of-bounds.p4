// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll | FileCheck %s
// hs is full when @maybe is entered, but the extract that overflows it runs only
// when a.val == 1. The state must stay as it is: the extract inside the if
// raises StackOutOfBounds at run time only on that branch, while a.val != 1
// accepts. @maybe must not be replaced by a StackOutOfBounds reject.
// CHECK-LABEL: p4hir.parser @p(
// CHECK-SAME: %[[ARG0:.*]]: !p4corelib.packet_in {p4hir.dir = #p4hir<dir undir>, p4hir.param_name = "pkt"}, %[[ARG1:.*]]: !p4hir.ref<!headers> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "hdr"})() {
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[A_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["a"] : <!headers>
// CHECK-NEXT:       %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:       p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       %[[VAL:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:       p4hir.assign %[[VAL]], %[[A_FIELD_REF]] : <!h_t>
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_1xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_1xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_1xh_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_1xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @maybe{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @maybe {
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[A:.*]] = p4hir.struct_extract %[[VAL]]["a"] : !headers{{$}}
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.struct_extract %[[A]]["val"] : !h_t{{$}}
// CHECK-NEXT:     %[[C1:.*]] = p4hir.const #int1_infint{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C1]] : !infint) : !b8i{{$}}
// CHECK-NEXT:     %[[EQ:.*]] = p4hir.cmp(eq, %[[VAL_0]] : !b8i, %[[CAST]] : !b8i)
// CHECK-NEXT:     p4hir.if %[[EQ]] {
// CHECK-NEXT:       p4hir.scope {
// CHECK-NEXT:         %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:         p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_1xh_t> {
// CHECK-NEXT:           %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_1xh_t>
// CHECK-NEXT:           %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_1xh_t>
// CHECK-NEXT:           %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:           %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_1xh_t>, !b32i{{$}}
// CHECK-NEXT:           %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:           p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:           %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:           p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:         }
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @accept{{$}}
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
    T lookahead<T>();
}

header h_t { bit<8> val; }

struct headers {
    h_t[1] hs;
    h_t a;
}

parser p(packet_in pkt, out headers hdr) {
    state start {
        pkt.extract(hdr.a);
        pkt.extract(hdr.hs.next);
        transition maybe;
    }

    state maybe {
        if (hdr.a.val == 1) {
            pkt.extract(hdr.hs.next);
        }
        transition accept;
    }
}
