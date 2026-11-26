// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll | FileCheck %s
// hdr.hs.lastIndex is read before the first extract, when nextIndex is 0.
// That read yields an unspecified value (here nextIndex - 1 = -1), not an
// error, so the loop still extracts hs[0..2] and records the previous
// lastIndex (-1, 0, 1); the 4th iteration overflows and rejects.
// p4c computes lastIndex from header validity and treats "no valid header" as
// StackOutOfBounds, so the whole loop becomes `transition stateOutOfBound`:
//   warning: hdr.hs.lastIndex: error StackOutOfBounds will be triggered
// CHECK-LABEL: p4hir.state @loop {
// CHECK:   %[[M1:.*]] = p4hir.const #int-1_b32i
// CHECK-NEXT:   p4hir.assign %[[M1]], %{{.*}} : <!b32i>
// CHECK:   p4hir.header_stack_extract_next
// CHECK:   %[[I0:.*]] = p4hir.const #int0_b32i
// CHECK-NEXT:   p4hir.array_element_ref %{{.*}}[%[[I0]]] : !p4hir.ref<!arr_3xidx_t>, !b32i
// CHECK:   } to @accept{{$}}
// CHECK:   } to @loop_1{{$}}
// CHECK-LABEL: p4hir.state @loop_1 {
// CHECK:   %[[P0:.*]] = p4hir.const #int0_b32i
// CHECK-NEXT:   p4hir.assign %[[P0]], %{{.*}} : <!b32i>
// CHECK:   p4hir.header_stack_extract_next
// CHECK:   %[[I1:.*]] = p4hir.const #int1_b32i
// CHECK-NEXT:   p4hir.array_element_ref %{{.*}}[%[[I1]]] : !p4hir.ref<!arr_3xidx_t>, !b32i
// CHECK:   } to @accept{{$}}
// CHECK:   } to @loop_2{{$}}
// CHECK-LABEL: p4hir.state @loop_2 {
// CHECK:   %[[P1:.*]] = p4hir.const #int1_b32i
// CHECK-NEXT:   p4hir.assign %[[P1]], %{{.*}} : <!b32i>
// CHECK:   p4hir.header_stack_extract_next
// CHECK:   %[[I2:.*]] = p4hir.const #int2_b32i
// CHECK-NEXT:   p4hir.array_element_ref %{{.*}}[%[[I2]]] : !p4hir.ref<!arr_3xidx_t>, !b32i
// CHECK:   } to @accept{{$}}
// CHECK:   } to @loop_3{{$}}
// CHECK-LABEL: p4hir.state @loop_3 {
// CHECK:   %[[P2:.*]] = p4hir.const #int2_b32i
// CHECK-NEXT:   p4hir.assign %[[P2]], %{{.*}} : <!b32i>
// CHECK-NOT:   p4hir.header_stack_extract_next
// CHECK:   p4hir.transition to @start_outOfBound_0{{$}}

@__corelib
extern packet_in {
    void extract<T>(out T hdr);
}

header h_t { bit<8> f; }
header idx_t { bit<32> v; }

struct headers {
    h_t[3] hs;
    idx_t[3] before;
}

parser p(packet_in pkt, out headers hdr) {
    state start {
        transition loop;
    }

    state loop {
        bit<32> before = hdr.hs.lastIndex;
        pkt.extract(hdr.hs.next);
        hdr.before[hdr.hs.lastIndex].setValid();
        hdr.before[hdr.hs.lastIndex].v = before;
        transition select(hdr.hs.last.f) {
            0: accept;
            default: loop;
        }
    }
}
