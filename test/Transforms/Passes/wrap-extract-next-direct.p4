// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-copyin-copyout-elimination -p4hir-wrap-extract-next | FileCheck %s
// After copy-in/copy-out elimination the extract writes data[nextIndex]
// directly instead of going through a temporary; it is still hs.next and is
// wrapped. Plain header extracts stay as they are.
// CHECK-LABEL: p4hir.parser @p(
// CHECK-SAME: %[[ARG0:.*]]: !p4corelib.packet_in {p4hir.dir = #p4hir<dir undir>, p4hir.param_name = "packet"}, %[[ARG1:.*]]: !p4hir.ref<!headers> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "hdr"})() {
// CHECK-NEXT:   %[[SET:.*]] = p4hir.const #set_const_of_int0_b8i{{$}}
// CHECK-NEXT:   %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:   %[[C1_B32I:.*]] = p4hir.const #int1_b32i{{$}}
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[ETH_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["eth"] : <!headers>
// CHECK-NEXT:       p4corelib.extract_header %[[ETH_FIELD_REF]] : <!eth_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:     p4hir.transition to @parse_hops{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @parse_hops {
// CHECK-NEXT:     p4hir.scope {
// CHECK-NEXT:       %[[HOPS_FIELD_REF:.*]] = p4hir.struct_field_ref %[[ARG1]]["hops"] : <!headers>
// CHECK-NEXT:       p4hir.header_stack_extract_next %[[HOPS_FIELD_REF]] : !p4hir.ref<!hs_3xhop_t> {
// CHECK-NEXT:         %[[DATA_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HOPS_FIELD_REF]]["data"] : <!hs_3xhop_t>
// CHECK-NEXT:         %[[NEXTINDEX_FIELD_REF:.*]] = p4hir.struct_field_ref %[[HOPS_FIELD_REF]]["nextIndex"] : <!hs_3xhop_t>
// CHECK-NEXT:         %[[VAL_0:.*]] = p4hir.read %[[NEXTINDEX_FIELD_REF]] : <!b32i>
// CHECK-NEXT:         %[[ELT_REF:.*]] = p4hir.array_element_ref %[[DATA_FIELD_REF]][%[[VAL_0]]] : !p4hir.ref<!arr_3xhop_t>, !b32i{{$}}
// CHECK-NEXT:         p4corelib.extract_header %[[ELT_REF]] : <!hop_t> from %[[ARG0]] : !p4corelib.packet_in{{$}}
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[VAL:.*]] = p4hir.read %[[ARG1]] : <!headers>
// CHECK-NEXT:     %[[HOPS:.*]] = p4hir.struct_extract %[[VAL]]["hops"] : !headers{{$}}
// CHECK-NEXT:     %[[DATA:.*]] = p4hir.struct_extract %[[HOPS]]["data"] : !hs_3xhop_t{{$}}
// CHECK-NEXT:     %[[NEXTINDEX:.*]] = p4hir.struct_extract %[[HOPS]]["nextIndex"] : !hs_3xhop_t{{$}}
// CHECK-NEXT:     %[[SUB:.*]] = p4hir.binop(sub, %[[NEXTINDEX]], %[[C1_B32I]]) : !b32i{{$}}
// CHECK-NEXT:     %[[ARRAY_ELT:.*]] = p4hir.array_get %[[DATA]][%[[SUB]]] : !arr_3xhop_t, !b32i{{$}}
// CHECK-NEXT:     %[[PORT:.*]] = p4hir.struct_extract %[[ARRAY_ELT]]["port"] : !hop_t{{$}}
// CHECK-NEXT:     p4hir.transition_select %[[PORT]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @parse_hops{{$}}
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
    T lookahead<T>();
}

header eth_t {
    bit<16> etherType;
}

header hop_t {
    bit<8> port;
}

struct headers {
    eth_t    eth;
    hop_t[3] hops;
}

parser p(packet_in packet, out headers hdr) {
    state start {
        packet.extract(hdr.eth);
        transition parse_hops;
    }

    state parse_hops {
        packet.extract(hdr.hops.next);
        transition select(hdr.hops.last.port) {
            0: accept;
            default: parse_hops;
        }
    }
}
