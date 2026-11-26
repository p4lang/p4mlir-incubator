// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-opt %s -p4hir-parser-unroll -verify-diagnostics | FileCheck %s

//     start ->A
//     A ->B,D
//     B ->C
//     C ->D
//     D ->E,C,A
//     E ->F,B
//     F -> accept   
//     

!validity_bit = !p4hir.validity.bit
!hdr = !p4hir.header<"hdr", __valid: !validity_bit>
!arr_2xhdr = !p4hir.array<2x!hdr>
!hs2 = !p4hir.header_stack<2x!hdr>
!b2 = !p4hir.bit<2>
!b32 = !p4hir.bit<32>
#int0_b2 = #p4hir.int<0> : !b2

// CHECK-LABEL: @test_irreducible
module @test_irreducible {
    p4hir.parser @Irreducible(%cond: !b2)() {
        %stack = p4hir.variable ["hs1"] : <!hs2>
        p4hir.state @start {
            p4hir.transition to @A
        }
        // expected-warning@below {{parser loop at state 'A' cannot be unrolled: the number of iterations is unknown}}
        p4hir.state @A {
            p4hir.transition_select %cond : !b2 {
                p4hir.select_case {
                    %c0 = p4hir.const #int0_b2
                    %s0 = p4hir.set (%c0) : !p4hir.set<!b2>
                    p4hir.yield %s0 : !p4hir.set<!b2>
                } to @B
                p4hir.select_case {
                    %c0 = p4hir.const #int0_b2
                    %s0 = p4hir.set (%c0) : !p4hir.set<!b2>
                    p4hir.yield %s0 : !p4hir.set<!b2>
                } to @D
                p4hir.select_case {
                    %everything = p4hir.const #p4hir.universal_set : !p4hir.set<!p4hir.dontcare>
                    p4hir.yield %everything : !p4hir.set<!p4hir.dontcare>
                } to @accept
            }
        }
        p4hir.state @B {
            p4hir.header_stack_extract_next %stack : !p4hir.ref<!hs2>
            p4hir.transition to @C
        }
        p4hir.state @C {
            p4hir.header_stack_extract_next %stack : !p4hir.ref<!hs2>
            p4hir.transition to @D
        }
        // expected-warning@below {{parser loop at state 'D_1' cannot be unrolled: the number of iterations is unknown}}
        // expected-warning@below {{parser loop at state 'D_2' cannot be unrolled: the number of iterations is unknown}}
        p4hir.state @D {
            p4hir.transition_select %cond : !b2 {
                p4hir.select_case {
                    %c0 = p4hir.const #int0_b2
                    %s0 = p4hir.set (%c0) : !p4hir.set<!b2>
                    p4hir.yield %s0 : !p4hir.set<!b2>
                } to @E
                p4hir.select_case {
                    %c0 = p4hir.const #int0_b2
                    %s0 = p4hir.set (%c0) : !p4hir.set<!b2>
                    p4hir.yield %s0 : !p4hir.set<!b2>
                } to @C
                p4hir.select_case {
                    %everything = p4hir.const #p4hir.universal_set : !p4hir.set<!p4hir.dontcare>
                    p4hir.yield %everything : !p4hir.set<!p4hir.dontcare>
                } to @A
            }
        }
        p4hir.state @E {
            p4hir.transition_select %cond : !b2 {
                p4hir.select_case {
                    %c0 = p4hir.const #int0_b2
                    %s0 = p4hir.set (%c0) : !p4hir.set<!b2>
                    p4hir.yield %s0 : !p4hir.set<!b2>
                } to @F
                p4hir.select_case {
                    %everything = p4hir.const #p4hir.universal_set : !p4hir.set<!p4hir.dontcare>
                    p4hir.yield %everything : !p4hir.set<!p4hir.dontcare>
                } to @B
            }
        }
        p4hir.state @F {
            p4hir.transition to @accept
        }
        p4hir.state @accept {
            p4hir.parser_accept
        }
        p4hir.state @reject {
            p4hir.parser_reject
        }
        p4hir.transition to @start
    }

    // CHECK-LABEL: p4hir.state @A {
    // CHECK:         } to @B
    // CHECK:         } to @D
    // CHECK:         } to @accept
    // CHECK-LABEL: p4hir.state @B {
    // CHECK:         p4hir.header_stack_extract_next
    // CHECK:         p4hir.transition to @C
    // CHECK-LABEL: p4hir.state @C {
    // CHECK:         p4hir.header_stack_extract_next
    // CHECK:         p4hir.transition to @D_1
    // CHECK-LABEL: p4hir.state @D {
    // CHECK:         } to @E
    // CHECK:         } to @C_1
    // CHECK:         } to @A
    // CHECK-LABEL: p4hir.state @E {
    // CHECK:         } to @F
    // CHECK:         } to @B
    // CHECK-LABEL: p4hir.state @A_1 {
    // CHECK:         } to @start_outOfBound_0
    // CHECK:         } to @D_1
    // CHECK:         } to @accept
    // CHECK-LABEL: p4hir.state @B_1 {
    // CHECK:         p4hir.header_stack_extract_next
    // CHECK:         p4hir.transition to @start_outOfBound_0
    // CHECK-LABEL: p4hir.state @C_1 {
    // CHECK:         p4hir.header_stack_extract_next
    // CHECK:         p4hir.transition to @D_2
    // CHECK-LABEL: p4hir.state @D_1 {
    // CHECK:         } to @E_1
    // CHECK:         } to @start_outOfBound_0
    // CHECK:         } to @A_1
    // CHECK-LABEL: p4hir.state @E_1 {
    // CHECK:         } to @F
    // CHECK:         } to @start_outOfBound_0
    // CHECK-LABEL: p4hir.state @A_2 {
    // CHECK:         } to @B_1
    // CHECK:         } to @D_2
    // CHECK:         } to @accept
    // CHECK-LABEL: p4hir.state @D_2 {
    // CHECK:         } to @E_2
    // CHECK:         } to @C
    // CHECK:         } to @A_2
    // CHECK-LABEL: p4hir.state @E_2 {
    // CHECK:         } to @F
    // CHECK:         } to @B_1

    // CHECK-NOT: p4hir.state @B_2
    // CHECK-NOT: p4hir.state @A_3
    // CHECK-NOT: p4hir.state @C_2
}
