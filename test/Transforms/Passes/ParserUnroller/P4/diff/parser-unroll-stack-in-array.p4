// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll 2>&1 | FileCheck %s
// The stack lives inside an array element (hdr.arr[0].hs), so its identity
// cannot be resolved: we warn and leave the loop rolled.
// p4c ParsersUnroll (p4test --loopsUnroll) crashes on the same program:
//   Compiler Bug: Invalid stack variable hdr.arr[0].hs
// (without --loopsUnroll p4test compiles it fine).
// CHECK: warning: cannot determine identity of header stack accessed in state 'loop'; not unrolling this loop
// CHECK-NOT: warning
// CHECK-LABEL: p4hir.parser @p(
// CHECK: p4hir.state @start {
// CHECK-NEXT:   p4hir.transition to @loop{{$}}
// CHECK: p4hir.state @loop {
// CHECK:   p4hir.header_stack_extract_next %{{.*}} : !p4hir.ref<!hs_4xh_t>
// CHECK:   } to @accept{{$}}
// CHECK:   } to @loop{{$}}
// CHECK-NOT: @loop_1
// CHECK-NOT: outOfBound

@__corelib
extern packet_in {
    void extract<T>(out T hdr);
}

header h_t { bit<8> f; }

struct wrap_t {
    h_t[4] hs;
}

struct headers {
    wrap_t[2] arr;
}

parser p(packet_in pkt, out headers hdr) {
    state start {
        transition loop;
    }

    state loop {
        pkt.extract(hdr.arr[0].hs.next);
        transition select(hdr.arr[0].hs.last.f) {
            0: accept;
            default: loop;
        }
    }
}
