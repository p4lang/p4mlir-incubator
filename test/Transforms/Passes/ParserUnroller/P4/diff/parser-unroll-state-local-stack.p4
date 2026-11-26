// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll | FileCheck %s
// hs is declared inside the loop state, so every entry gets a fresh stack:
// hs.next is always hs[0] and hs.last is always hs[0]. The loop is bounded
// only by the packet, so it must stay rolled.
// p4c ParsersUnroll (p4test --loopsUnroll) treats hs as persistent, clones
// loop for hs[0] and hs[1], then transitions to a clone it never creates:
//   error: loop2: declaration not found
// CHECK-LABEL: p4hir.parser @p(
// CHECK: p4hir.state @start {
// CHECK-NEXT:   p4hir.transition to @loop{{$}}
// CHECK: p4hir.state @loop {
// CHECK:   p4hir.header_stack_extract_next %{{.*}} : !p4hir.ref<!hs_2xh_t>
// CHECK:   } to @accept{{$}}
// CHECK:   } to @loop{{$}}
// CHECK-NOT: @loop_1
// CHECK-NOT: outOfBound

@__corelib
extern packet_in {
    void extract<T>(out T hdr);
}

header h_t { bit<8> f; }

struct headers {
    h_t h;
}

parser p(packet_in pkt, out headers hdr) {
    state start {
        transition loop;
    }

    state loop {
        h_t[2] hs;
        pkt.extract(hs.next);
        hdr.h = hs.last;
        transition select(hs.last.f) {
            0: accept;
            default: loop;
        }
    }
}
