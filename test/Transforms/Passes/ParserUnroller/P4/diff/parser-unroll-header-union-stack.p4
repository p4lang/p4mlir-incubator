// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll | FileCheck %s
// A stack of header unions: every option advances opts.next, so the loop
// unrolls for all 3 elements and the 4th option is out of bounds.
// p4c ParsersUnroll (p4test --loopsUnroll) stops after 2 iterations: start2
// goes to stateOutOfBound, so a packet with 3 options is rejected although
// the stack has room for it (same for spec-ex19.p4 with 10 elements).
// CHECK-LABEL: p4hir.parser @p(
// CHECK-SAME: %[[ARG0:.*]]: !p4corelib.packet_in {p4hir.dir = #p4hir<dir undir>, p4hir.param_name = "pkt"}, %[[ARG1:.*]]: !p4hir.ref<!headers> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "hdr"})() {
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     %[[LOOKAHEAD:.*]] = p4corelib.packet_lookahead %[[ARG0]] : !p4corelib.packet_in -> !b8i{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[LOOKAHEAD]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C0_B8I:.*]] = p4hir.const #int0_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C0_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @parse_end{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C1_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @parse_nop{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @reject{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_end {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[OPTS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["opts"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[OPTS_FIELD_REF]] : !p4hir.ref<!hs_3xopt_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[OPTS_FIELD_REF]]["data"] : <!hs_3xopt_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[OPTS_FIELD_REF]]["nextIndex"] : <!hs_3xopt_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_3xopt_t>, !b32i{{$}}
// CHECK-NEXT:         %[[END_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ELT_REF]]["end"] : <!opt_t>
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!opt_end_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!opt_end_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!opt_end_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[END_FIELD_REF]] : <!opt_end_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @accept{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_end_1 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[OPTS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["opts"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[OPTS_FIELD_REF]] : !p4hir.ref<!hs_3xopt_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[OPTS_FIELD_REF]]["data"] : <!hs_3xopt_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[OPTS_FIELD_REF]]["nextIndex"] : <!hs_3xopt_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_3xopt_t>, !b32i{{$}}
// CHECK-NEXT:         %[[END_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ELT_REF]]["end"] : <!opt_t>
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!opt_end_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!opt_end_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!opt_end_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[END_FIELD_REF]] : <!opt_end_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @accept{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_end_2 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[OPTS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["opts"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[OPTS_FIELD_REF]] : !p4hir.ref<!hs_3xopt_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[OPTS_FIELD_REF]]["data"] : <!hs_3xopt_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[OPTS_FIELD_REF]]["nextIndex"] : <!hs_3xopt_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_3xopt_t>, !b32i{{$}}
// CHECK-NEXT:         %[[END_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ELT_REF]]["end"] : <!opt_t>
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!opt_end_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!opt_end_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!opt_end_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[END_FIELD_REF]] : <!opt_end_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @accept{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_nop {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[OPTS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["opts"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[OPTS_FIELD_REF]] : !p4hir.ref<!hs_3xopt_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[OPTS_FIELD_REF]]["data"] : <!hs_3xopt_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[OPTS_FIELD_REF]]["nextIndex"] : <!hs_3xopt_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_3xopt_t>, !b32i{{$}}
// CHECK-NEXT:         %[[NOP_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ELT_REF]]["nop"] : <!opt_t>
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!opt_nop_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!opt_nop_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!opt_nop_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[NOP_FIELD_REF]] : <!opt_nop_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @start_1{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @start_1 {
// CHECK-NEXT:     %[[LOOKAHEAD:.*]] = p4corelib.packet_lookahead %[[ARG0]] : !p4corelib.packet_in -> !b8i{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[LOOKAHEAD]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C0_B8I:.*]] = p4hir.const #int0_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C0_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @parse_end_1{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C1_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @parse_nop_1{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @reject{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_nop_1 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[OPTS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["opts"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[OPTS_FIELD_REF]] : !p4hir.ref<!hs_3xopt_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[OPTS_FIELD_REF]]["data"] : <!hs_3xopt_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[OPTS_FIELD_REF]]["nextIndex"] : <!hs_3xopt_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_3xopt_t>, !b32i{{$}}
// CHECK-NEXT:         %[[NOP_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ELT_REF]]["nop"] : <!opt_t>
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!opt_nop_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!opt_nop_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!opt_nop_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[NOP_FIELD_REF]] : <!opt_nop_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @start_2{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @start_2 {
// CHECK-NEXT:     %[[LOOKAHEAD:.*]] = p4corelib.packet_lookahead %[[ARG0]] : !p4corelib.packet_in -> !b8i{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[LOOKAHEAD]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C0_B8I:.*]] = p4hir.const #int0_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C0_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @parse_end_2{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C1_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @parse_nop_2{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @reject{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_nop_2 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[OPTS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["opts"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[OPTS_FIELD_REF]] : !p4hir.ref<!hs_3xopt_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[OPTS_FIELD_REF]]["data"] : <!hs_3xopt_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[OPTS_FIELD_REF]]["nextIndex"] : <!hs_3xopt_t>
// CHECK-NEXT:         %[[VAL:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL]]] : !p4hir.ref<!arr_3xopt_t>, !b32i{{$}}
// CHECK-NEXT:         %[[NOP_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ELT_REF]]["nop"] : <!opt_t>
// CHECK-NEXT:         %[[HDR_OUT_ARG:.*]] = p4hir.variable ["hdr_out_arg"] : <!opt_nop_t>
// CHECK-NEXT:         p4corelib.extract_header %[[HDR_OUT_ARG]] : <!opt_nop_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[HDR_OUT_ARG]] : <!opt_nop_t>
// CHECK-NEXT:         p4hir.assign %[[VAL_0]], %[[NOP_FIELD_REF]] : <!opt_nop_t>
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @start_3{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @start_3 {
// CHECK-NEXT:     %[[LOOKAHEAD:.*]] = p4corelib.packet_lookahead %[[ARG0]] : !p4corelib.packet_in -> !b8i{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[LOOKAHEAD]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C0_B8I:.*]] = p4hir.const #int0_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C0_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @start_outOfBound_0{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C1_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @start_outOfBound_0{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @reject{{$}}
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

header opt_end_t { bit<8> kind; }
header opt_nop_t { bit<8> kind; }

header_union opt_t {
    opt_end_t end;
    opt_nop_t nop;
}

struct headers {
    opt_t[3] opts;
}

parser p(packet_in pkt, out headers hdr) {
    state start {
        transition select(pkt.lookahead<bit<8>>()) {
            0: parse_end;
            1: parse_nop;
        }
    }

    state parse_end {
        pkt.extract(hdr.opts.next.end);
        transition accept;
    }

    state parse_nop {
        pkt.extract(hdr.opts.next.nop);
        transition start;
    }
}
