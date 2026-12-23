// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-opt %s -p4hir-parser-unroll="max-unroll-depth=4" 2>&1 | FileCheck %s
// RUN: p4mlir-opt %s -p4hir-parser-unroll="max-unroll-depth=3" 2>&1 | FileCheck %s --check-prefix=TOODEEP

!b32i = !p4hir.bit<32>
!validity_bit = !p4hir.validity.bit
!hdr = !p4hir.header<"hdr", __valid: !validity_bit>
!arr_4xhdr = !p4hir.array<4x!hdr>
!hs4 = !p4hir.header_stack<4x!hdr>

// The loop needs 4 iterations to fill the stack: max-unroll-depth=4 unrolls
// it, max-unroll-depth=3 keeps it rolled.

// CHECK-NOT: warning
// CHECK: p4hir.state @parse_loop {
// CHECK:   p4hir.header_stack_extract_next
// CHECK:   p4hir.transition to @parse_loop_1
// CHECK: p4hir.state @parse_loop_1 {
// CHECK:   p4hir.header_stack_extract_next
// CHECK:   p4hir.transition to @parse_loop_2
// CHECK: p4hir.state @parse_loop_2 {
// CHECK:   p4hir.header_stack_extract_next
// CHECK:   p4hir.transition to @parse_loop_3
// CHECK: p4hir.state @parse_loop_3 {
// CHECK:   p4hir.header_stack_extract_next
// CHECK:   p4hir.transition to @start_outOfBound_0
// CHECK-NOT: @parse_loop_4

// TOODEEP: warning: parser loop at state 'parse_loop' needs more than 3 iterations to unroll; skipping. Raise max-unroll-depth to unroll it.
// TOODEEP: p4hir.state @parse_loop {
// TOODEEP:   p4hir.transition to @parse_loop{{$}}
// TOODEEP-NOT: @parse_loop_1
module @test_max_depth_limit {
    p4hir.parser @MaxDepthParser()() {
        %stack = p4hir.variable ["stack"] : <!hs4>
        p4hir.state @start {
            p4hir.transition to @parse_loop
        }
        p4hir.state @parse_loop {
            p4hir.header_stack_extract_next %stack : !p4hir.ref<!hs4>
            p4hir.transition to @parse_loop
        }
        p4hir.state @accept {
            p4hir.parser_accept
        }
        p4hir.state @reject {
            p4hir.parser_reject
        }
        p4hir.transition to @start
    }
}
