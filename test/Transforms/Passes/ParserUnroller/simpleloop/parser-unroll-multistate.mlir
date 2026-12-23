// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-opt %s -p4hir-parser-unroll | FileCheck %s

// start -> a -> b -> c -> a  (back-edge), a and c each extract into hs4.
// Each iteration advances the stack by 2, so two iterations fill it and
// c_1's back-edge is out of bounds.

!validity_bit = !p4hir.validity.bit
!hdr = !p4hir.header<"hdr", __valid: !validity_bit>
!arr_4xhdr = !p4hir.array<4x!hdr>
!hs4 = !p4hir.header_stack<4x!hdr>

// CHECK-LABEL: @test_multistate_loop
module @test_multistate_loop {
    // CHECK: p4hir.parser @MultiStateLoop
    p4hir.parser @MultiStateLoop()() {
        %stack = p4hir.variable ["stack"] : <!hs4>
        // CHECK: p4hir.state @start {
        // CHECK:   p4hir.transition to @a{{$}}
        p4hir.state @start {
            p4hir.transition to @a
        }
        // CHECK: p4hir.state @a {
        // CHECK:   p4hir.header_stack_extract_next
        // CHECK:   p4hir.transition to @b{{$}}
        p4hir.state @a {
            p4hir.header_stack_extract_next %stack : !p4hir.ref<!hs4>
            p4hir.transition to @b
        }
        // CHECK: p4hir.state @b {
        // CHECK:   p4hir.transition to @c{{$}}
        p4hir.state @b {
            p4hir.transition to @c
        }
        // CHECK: p4hir.state @c {
        // CHECK:   p4hir.header_stack_extract_next
        // CHECK:   p4hir.transition to @a_1{{$}}
        // CHECK: p4hir.state @a_1 {
        // CHECK:   p4hir.header_stack_extract_next
        // CHECK:   p4hir.transition to @b_1{{$}}
        // CHECK: p4hir.state @b_1 {
        // CHECK:   p4hir.transition to @c_1{{$}}
        // CHECK: p4hir.state @c_1 {
        // CHECK:   p4hir.header_stack_extract_next
        // CHECK:   p4hir.transition to @start_outOfBound_0{{$}}
        // CHECK-NOT: @a_2
        p4hir.state @c {
            p4hir.header_stack_extract_next %stack : !p4hir.ref<!hs4>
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
