// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-copyin-copyout-elimination -p4hir-inline-parsers -p4hir-wrap-extract-next -p4hir-parser-unroll | FileCheck %s
// Adapted from p4c testdata/p4_16_samples/subparser-with-header-stack-bmv2.p4.
// The sub-parser extracts h2[0]; once it is inlined (after copy-in/copy-out
// elimination, as in the front-end pipeline) the main loop continues at h2[1]
// and unrolls through h2[4]. The extract in the inlined sub-parser writes
// h2[nextIndex] directly, without a temporary, and must still be recognized
// as hs.next.
// CHECK-LABEL: p4hir.parser @subParserImpl(
// CHECK-SAME: %[[ARG0:.*]]: !p4corelib.packet_in {p4hir.dir = #p4hir<dir undir>, p4hir.param_name = "pkt"}, %[[ARG1:.*]]: !p4hir.ref<!headers> {p4hir.dir = #p4hir<dir inout>, p4hir.param_name = "hdr"}, %[[ARG2:.*]]: !p4hir.ref<!b8i> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "ret_next_hdr_type"})() {
// CHECK-NEXT:   %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[H2_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["h2"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[H2_FIELD_REF]] : !p4hir.ref<!hs_5xh2_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H2_FIELD_REF]]["data"] : <!hs_5xh2_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H2_FIELD_REF]]["nextIndex"] : <!hs_5xh2_t>
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_0]]] : !p4hir.ref<!arr_5xh2_t>, !b32i{{$}}
// CHECK-NEXT:         p4corelib.extract_header %[[ELT_REF]] : <!h2_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[H2:.*]] = p4hir.struct_extract %[[VAL]]["h2"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[H2]]["data"] : !hs_5xh2_t{{$}}
// CHECK-NEXT:     %[[NEXTINDEX:.*]] = p4hir.struct_extract %[[H2]]["nextIndex"] : !hs_5xh2_t{{$}}
// CHECK-NEXT:     %[[SUB:.*]] = p4hir.binop(sub, %[[NEXTINDEX]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[SUB]]] : !arr_5xh2_t, !b32i{{$}}
// CHECK-NEXT:     %[[NEXT_HDR_TYPE:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["next_hdr_type"] : !h2_t{{$}}
// CHECK-NEXT:     p4hir.assign %[[NEXT_HDR_TYPE]], %[[ARG2]] : <!b8i>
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
// CHECK-LABEL: p4hir.parser @parserI(
// CHECK-SAME: %[[ARG0:.*]]: !p4corelib.packet_in {p4hir.dir = #p4hir<dir undir>, p4hir.param_name = "pkt"}, %[[ARG1:.*]]: !p4hir.ref<!headers> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "hdr"})() {
// CHECK-NEXT:   %[[SET:.*]] = p4hir.const #set_const_of_int2_b8i{{$}}
// CHECK-NEXT:   %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:   %[[MY_NEXT_HDR_TYPE:.*]] = p4hir.variable ["my_next_hdr_type"] : <!b8i>
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[H1_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["h1"] : <!headers>
// CHECK-NEXT:       p4corelib.extract_header %[[H1_FIELD_REF]] : <!h1_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[H1:.*]] = p4hir.struct_extract %[[VAL]]["h1"] : !headers{{$}}
// CHECK-NEXT:     %[[NEXT_HDR_TYPE:.*]] = p4hir.struct_extract %[[H1]]["next_hdr_type"] : !h1_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[NEXT_HDR_TYPE]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @parse_first_h2{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_first_h2 {
// CHECK-NEXT:     p4hir.transition to @parse_first_h2_pre_0{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_first_h2_pre_0 {
// CHECK-NEXT:     p4hir.transition to @subp.start{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @subp.start {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[H2_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["h2"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[H2_FIELD_REF]] : !p4hir.ref<!hs_5xh2_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H2_FIELD_REF]]["data"] : <!hs_5xh2_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H2_FIELD_REF]]["nextIndex"] : <!hs_5xh2_t>
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_0]]] : !p4hir.ref<!arr_5xh2_t>, !b32i{{$}}
// CHECK-NEXT:         p4corelib.extract_header %[[ELT_REF]] : <!h2_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[H2:.*]] = p4hir.struct_extract %[[VAL]]["h2"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[H2]]["data"] : !hs_5xh2_t{{$}}
// CHECK-NEXT:     %[[C0_B32I:.*]] = p4hir.const #int0_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C0_B32I]]] : !arr_5xh2_t, !b32i{{$}}
// CHECK-NEXT:     %[[NEXT_HDR_TYPE:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["next_hdr_type"] : !h2_t{{$}}
// CHECK-NEXT:     p4hir.assign %[[NEXT_HDR_TYPE]], %[[MY_NEXT_HDR_TYPE]] : <!b8i>
// CHECK-NEXT:     p4hir.transition to @subp.accept{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @subp.accept {
// CHECK-NEXT:     p4hir.transition to @parse_first_h2_post_0{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @subp.reject {
// CHECK-NEXT:     p4hir.parser_reject{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_first_h2_post_0 {
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[MY_NEXT_HDR_TYPE]] : <!b8i>
// CHECK-NEXT:     p4hir.transition_select %[[VAL]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @parse_other_h2{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_other_h2 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[H2_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["h2"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[H2_FIELD_REF]] : !p4hir.ref<!hs_5xh2_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H2_FIELD_REF]]["data"] : <!hs_5xh2_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H2_FIELD_REF]]["nextIndex"] : <!hs_5xh2_t>
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_0]]] : !p4hir.ref<!arr_5xh2_t>, !b32i{{$}}
// CHECK-NEXT:         p4corelib.extract_header %[[ELT_REF]] : <!h2_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[H2:.*]] = p4hir.struct_extract %[[VAL]]["h2"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[H2]]["data"] : !hs_5xh2_t{{$}}
// CHECK-NEXT:     %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C1_B32I]]] : !arr_5xh2_t, !b32i{{$}}
// CHECK-NEXT:     %[[NEXT_HDR_TYPE:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["next_hdr_type"] : !h2_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[NEXT_HDR_TYPE]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @parse_other_h2_1{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_other_h2_1 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[H2_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["h2"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[H2_FIELD_REF]] : !p4hir.ref<!hs_5xh2_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H2_FIELD_REF]]["data"] : <!hs_5xh2_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H2_FIELD_REF]]["nextIndex"] : <!hs_5xh2_t>
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_0]]] : !p4hir.ref<!arr_5xh2_t>, !b32i{{$}}
// CHECK-NEXT:         p4corelib.extract_header %[[ELT_REF]] : <!h2_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[H2:.*]] = p4hir.struct_extract %[[VAL]]["h2"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[H2]]["data"] : !hs_5xh2_t{{$}}
// CHECK-NEXT:     %[[C2_B32I:.*]] = p4hir.const #int2_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C2_B32I]]] : !arr_5xh2_t, !b32i{{$}}
// CHECK-NEXT:     %[[NEXT_HDR_TYPE:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["next_hdr_type"] : !h2_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[NEXT_HDR_TYPE]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @parse_other_h2_2{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_other_h2_2 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[H2_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["h2"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[H2_FIELD_REF]] : !p4hir.ref<!hs_5xh2_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H2_FIELD_REF]]["data"] : <!hs_5xh2_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H2_FIELD_REF]]["nextIndex"] : <!hs_5xh2_t>
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_0]]] : !p4hir.ref<!arr_5xh2_t>, !b32i{{$}}
// CHECK-NEXT:         p4corelib.extract_header %[[ELT_REF]] : <!h2_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[H2:.*]] = p4hir.struct_extract %[[VAL]]["h2"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[H2]]["data"] : !hs_5xh2_t{{$}}
// CHECK-NEXT:     %[[C3_B32I:.*]] = p4hir.const #int3_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C3_B32I]]] : !arr_5xh2_t, !b32i{{$}}
// CHECK-NEXT:     %[[NEXT_HDR_TYPE:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["next_hdr_type"] : !h2_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[NEXT_HDR_TYPE]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @parse_other_h2_3{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_other_h2_3 {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[H2_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["h2"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[H2_FIELD_REF]] : !p4hir.ref<!hs_5xh2_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H2_FIELD_REF]]["data"] : <!hs_5xh2_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[H2_FIELD_REF]]["nextIndex"] : <!hs_5xh2_t>
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_0]]] : !p4hir.ref<!arr_5xh2_t>, !b32i{{$}}
// CHECK-NEXT:         p4corelib.extract_header %[[ELT_REF]] : <!h2_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[H2:.*]] = p4hir.struct_extract %[[VAL]]["h2"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[H2]]["data"] : !hs_5xh2_t{{$}}
// CHECK-NEXT:     %[[C4_B32I:.*]] = p4hir.const #int4_b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[C4_B32I]]] : !arr_5xh2_t, !b32i{{$}}
// CHECK-NEXT:     %[[NEXT_HDR_TYPE:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["next_hdr_type"] : !h2_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[NEXT_HDR_TYPE]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @start_outOfBound_0{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @accept{{$}}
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

header h1_t {
    bit<8> next_hdr_type;
}

header h2_t {
    bit<8> next_hdr_type;
}

struct headers {
    h1_t    h1;
    h2_t[5] h2;
}

parser subParserImpl(packet_in pkt, inout headers hdr, out bit<8> ret_next_hdr_type) {
    state start {
        pkt.extract(hdr.h2.next);
        ret_next_hdr_type = hdr.h2.last.next_hdr_type;
        transition accept;
    }
}

parser parserI(packet_in pkt, out headers hdr) {
    subParserImpl() subp;
    bit<8> my_next_hdr_type;

    state start {
        pkt.extract(hdr.h1);
        transition select(hdr.h1.next_hdr_type) {
            2: parse_first_h2;
            default: accept;
        }
    }

    state parse_first_h2 {
        subp.apply(pkt, hdr, my_next_hdr_type);
        transition select(my_next_hdr_type) {
            2: parse_other_h2;
            default: accept;
        }
    }

    state parse_other_h2 {
        pkt.extract(hdr.h2.next);
        transition select(hdr.h2.last.next_hdr_type) {
            2: parse_other_h2;
            default: accept;
        }
    }
}
