// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll | FileCheck %s
// m doubles every iteration (1, 2, 4, 8, 16) and the loop exits when it
// reaches 0x10: 4 iterations, before the stack of 9 overflows.
// (LLVM: shifted-tripcount.ll.)
// CHECK-LABEL: p4hir.parser @p(
// CHECK-SAME: %[[ARG0:.*]]: !p4corelib.packet_in {p4hir.dir = #p4hir<dir undir>, p4hir.param_name = "pkt"}, %[[ARG1:.*]]: !p4hir.ref<!headers> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "hdr"})() {
// CHECK-NEXT:   %[[M:.*]] = p4hir.variable ["m"] : <!b8i>
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:     %[[CAST:.*]] = p4hir.cast(%[[C1_B8I]] : !b8i) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[CAST]], %[[M]] : <!b8i>
// CHECK-NEXT:     p4hir.transition to @loop{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @loop {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hs"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_9xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_9xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_9xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_9xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1:.*]] = p4hir.const #int1_infint{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[M]] : <!b8i>
// CHECK-NEXT:     %[[SHL:.*]] = p4hir.shl(%[[VAL]], %[[C1]] : !infint) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[SHL]], %[[M]] : <!b8i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[M]] : <!b8i>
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
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_9xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_9xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_9xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_9xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1:.*]] = p4hir.const #int1_infint{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[M]] : <!b8i>
// CHECK-NEXT:     %[[SHL:.*]] = p4hir.shl(%[[VAL]], %[[C1]] : !infint) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[SHL]], %[[M]] : <!b8i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[M]] : <!b8i>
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
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_9xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_9xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_9xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_9xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1:.*]] = p4hir.const #int1_infint{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[M]] : <!b8i>
// CHECK-NEXT:     %[[SHL:.*]] = p4hir.shl(%[[VAL]], %[[C1]] : !infint) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[SHL]], %[[M]] : <!b8i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[M]] : <!b8i>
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
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HS_FIELD_REF]] : !p4hir.ref<!hs_9xh_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["data"] : <!hs_9xh_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HS_FIELD_REF]]["nextIndex"] : <!hs_9xh_t>
// CHECK-NEXT:         %[[VAL_1:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_1]]] : !p4hir.ref<!arr_9xh_t>, !b32i{{$}}
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!h_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!h_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_2:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!h_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_2]], %[[ELT_REF]] : <!h_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[C1:.*]] = p4hir.const #int1_infint{{$}}
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[M]] : <!b8i>
// CHECK-NEXT:     %[[SHL:.*]] = p4hir.shl(%[[VAL]], %[[C1]] : !infint) : !b8i{{$}}
// CHECK-NEXT:     p4hir.assign %[[SHL]], %[[M]] : <!b8i>
// CHECK-NEXT:     %[[VAL_0:.*]] = p4hir.read %[[M]] : <!b8i>
// CHECK-NEXT:     p4hir.transition_select %[[VAL_0]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C16_B8I:.*]] = p4hir.const #int16_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C16_B8I]]) : !p4hir.set<!b8i>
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
    h_t[9] hs;
}

parser p(packet_in pkt, out headers hdr) {
    bit<8> m;

    state start {
        m = 1;
        transition loop;
    }

    state loop {
        pkt.extract(hdr.hs.next);
        m = m << 1;
        transition select(m) {
            0x10: accept;
            default: loop;
        }
    }
}
