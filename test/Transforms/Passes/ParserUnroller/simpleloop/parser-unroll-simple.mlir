// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-opt %s -p4hir-parser-unroll | FileCheck %s

// start -> a -> b -> a  (back-edge), a extracts into hs2.
// Two iterations fill the stack; b_1's back-edge is out of bounds.

!validity_bit = !p4hir.validity.bit
!hdr = !p4hir.header<"hdr", __valid: !validity_bit>
!arr_2xhdr = !p4hir.array<2x!hdr>
!hs2 = !p4hir.header_stack<2x!hdr>

// CHECK-LABEL: @test_simple_loop
module @test_simple_loop {
    // CHECK: p4hir.parser @SimpleLoop
    p4hir.parser @SimpleLoop()() {
        %stack = p4hir.variable ["stack"] : <!hs2>
        // CHECK: p4hir.state @start {
        // CHECK:   p4hir.transition to @a{{$}}
        p4hir.state @start {
            p4hir.transition to @a
        }
        // CHECK: p4hir.state @a {
        // CHECK:   p4hir.header_stack_extract_next
        // CHECK:   p4hir.transition to @b{{$}}
        p4hir.state @a {
            p4hir.header_stack_extract_next %stack : !p4hir.ref<!hs2>
            p4hir.transition to @b
        }
        // CHECK: p4hir.state @b {
        // CHECK:   p4hir.transition to @a_1{{$}}
        // CHECK: p4hir.state @a_1 {
        // CHECK:   p4hir.header_stack_extract_next
        // CHECK:   p4hir.transition to @b_1{{$}}
        // CHECK: p4hir.state @b_1 {
        // CHECK:   p4hir.transition to @start_outOfBound_0{{$}}
        // CHECK-NOT: @a_2
        p4hir.state @b {
            p4hir.transition to @a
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
