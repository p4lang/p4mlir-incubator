// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-opt %s -p4hir-parser-unroll | FileCheck %s

// start -> a -+-> b -> a  (back-edge)
//             +-> c -> a  (back-edge)
//             +-> d -> a  (back-edge)
// b, c and d each extract into hs2, so every branch advances the stack by 1.
// After two iterations a_2 has no room left and all its edges are out of
// bounds.

!validity_bit = !p4hir.validity.bit
!hdr = !p4hir.header<"hdr", __valid: !validity_bit>
!arr_2xhdr = !p4hir.array<2x!hdr>
!hs2 = !p4hir.header_stack<2x!hdr>
!b2 = !p4hir.bit<2>

#int0_b2 = #p4hir.int<0> : !b2
#int1_b2 = #p4hir.int<1> : !b2

// CHECK-LABEL: @test_branching_3_loop
module @test_branching_3_loop {
    // CHECK: p4hir.parser @Branching3Loop
    p4hir.parser @Branching3Loop(%cond: !b2)() {
        %stack = p4hir.variable ["stack"] : <!hs2>
        // CHECK: p4hir.state @start {
        // CHECK:   p4hir.transition to @a{{$}}
        p4hir.state @start {
            p4hir.transition to @a
        }
        // CHECK: p4hir.state @a {
        // CHECK:   } to @b{{$}}
        // CHECK:   } to @c{{$}}
        // CHECK:   } to @d{{$}}
        p4hir.state @a {
            p4hir.transition_select %cond : !b2 {
                p4hir.select_case {
                    %c0 = p4hir.const #int0_b2
                    %s0 = p4hir.set (%c0) : !p4hir.set<!b2>
                    p4hir.yield %s0 : !p4hir.set<!b2>
                } to @b
                p4hir.select_case {
                    %c1 = p4hir.const #int1_b2
                    %s1 = p4hir.set (%c1) : !p4hir.set<!b2>
                    p4hir.yield %s1 : !p4hir.set<!b2>
                } to @c
                p4hir.select_case {
                    %everything = p4hir.const #p4hir.universal_set : !p4hir.set<!p4hir.dontcare>
                    p4hir.yield %everything : !p4hir.set<!p4hir.dontcare>
                } to @d
            }
        }
        // CHECK: p4hir.state @b {
        // CHECK:   p4hir.header_stack_extract_next
        // CHECK:   p4hir.transition to @a_1{{$}}
        p4hir.state @b {
            p4hir.header_stack_extract_next %stack : !p4hir.ref<!hs2>
            p4hir.transition to @a
        }
        // CHECK: p4hir.state @c {
        // CHECK:   p4hir.header_stack_extract_next
        // CHECK:   p4hir.transition to @a_1{{$}}
        p4hir.state @c {
            p4hir.header_stack_extract_next %stack : !p4hir.ref<!hs2>
            p4hir.transition to @a
        }
        // CHECK: p4hir.state @d {
        // CHECK:   p4hir.header_stack_extract_next
        // CHECK:   p4hir.transition to @a_1{{$}}
        // CHECK: p4hir.state @a_1 {
        // CHECK:   } to @b_1{{$}}
        // CHECK:   } to @c_1{{$}}
        // CHECK:   } to @d_1{{$}}
        // CHECK: p4hir.state @b_1 {
        // CHECK:   p4hir.header_stack_extract_next
        // CHECK:   p4hir.transition to @a_2{{$}}
        // CHECK: p4hir.state @c_1 {
        // CHECK:   p4hir.header_stack_extract_next
        // CHECK:   p4hir.transition to @a_2{{$}}
        // CHECK: p4hir.state @d_1 {
        // CHECK:   p4hir.header_stack_extract_next
        // CHECK:   p4hir.transition to @a_2{{$}}
        // CHECK: p4hir.state @a_2 {
        // CHECK:   } to @start_outOfBound_0{{$}}
        // CHECK:   } to @start_outOfBound_0{{$}}
        // CHECK:   } to @start_outOfBound_0{{$}}
        // CHECK-NOT: @b_2
        // CHECK-NOT: @c_2
        // CHECK-NOT: @d_2
        p4hir.state @d {
            p4hir.header_stack_extract_next %stack : !p4hir.ref<!hs2>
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
