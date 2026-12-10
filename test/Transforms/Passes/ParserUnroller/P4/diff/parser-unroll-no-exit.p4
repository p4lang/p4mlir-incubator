// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | sed 's/__corelib = \[\]/corelib/g' | p4mlir-opt -lower-to-p4corelib -p4hir-wrap-extract-next -p4hir-parser-unroll | FileCheck %s
// The loop never reaches accept: it extracts into hs until the stack
// overflows. We unroll it into three extracts (indices 0, 1, 2) followed by a
// StackOutOfBounds reject, which is what the parser does at runtime.
// p4c rejects the program in the frontend before unrolling:
//   error: parser p: Parser never reaches accept or reject state
// CHECK-LABEL: p4hir.parser @p(
// CHECK: p4hir.state @start {
// CHECK-NEXT:   p4hir.transition to @loop{{$}}
// CHECK: p4hir.state @loop {
// CHECK:   p4hir.header_stack_extract_next %{{.*}} : !p4hir.ref<!hs_3xh_t>
// CHECK:   p4hir.transition to @loop_1{{$}}
// CHECK: p4hir.state @loop_1 {
// CHECK:   p4hir.header_stack_extract_next %{{.*}} : !p4hir.ref<!hs_3xh_t>
// CHECK:   p4hir.transition to @loop_2{{$}}
// CHECK: p4hir.state @loop_2 {
// CHECK:   p4hir.header_stack_extract_next %{{.*}} : !p4hir.ref<!hs_3xh_t>
// CHECK:   p4hir.transition to @start_outOfBound_0{{$}}
// CHECK-NOT: @loop_3
// CHECK: p4hir.state @start_outOfBound_0 {
// CHECK-NEXT:   p4hir.parser_reject with error #error_StackOutOfBounds

@__corelib
extern packet_in {
    void extract<T>(out T hdr);
}

header h_t { bit<8> f; }

struct headers {
    h_t[3] hs;
}

parser p(packet_in pkt, out headers hdr) {
    state start {
        transition loop;
    }

    state loop {
        pkt.extract(hdr.hs.next);
        transition loop;
    }
}
