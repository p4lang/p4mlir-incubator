// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-opt %s -p4hir-parser-unroll -verify-diagnostics | FileCheck %s


!b32i = !p4hir.bit<32>
!validity_bit = !p4hir.validity.bit
!hdr = !p4hir.header<"hdr", __valid: !validity_bit>
!arr_2xhdr = !p4hir.array<2x!hdr>
!arr_4xhdr = !p4hir.array<4x!hdr>
!hs2 = !p4hir.header_stack<2x!hdr>
!hs4 = !p4hir.header_stack<4x!hdr>

// Two-state SCC that advances two different stacks: @stateA extracts into
// the 4-element "big" stack, @stateB into the 2-element "small" one. Each
// iteration advances both by one, so "small" overflows first: the third
// @stateB visit (index 2) goes out of bounds although "big" still has room.

module @test_conflicting_stack_sizes {
    // CHECK-LABEL: p4hir.parser @ConflictingSizeParser(
    // CHECK-SAME: )() {
    // CHECK-NEXT:   %[[BIG:.*]] = p4hir.variable ["big"] : <!hs_4xhdr>
    // CHECK-NEXT:   %[[SMALL:.*]] = p4hir.variable ["small"] : <!hs_2xhdr>
    // CHECK-NEXT:   p4hir.state @start {
    // CHECK-NEXT:     p4hir.transition to @stateA{{$}}
    // CHECK-NEXT:   }
    // CHECK-NEXT:   p4hir.state @stateA {
    // CHECK-NEXT:     p4hir.header_stack_extract_next %[[BIG]] : !p4hir.ref<!hs_4xhdr>
    // CHECK-NEXT:     p4hir.transition to @stateB{{$}}
    // CHECK-NEXT:   }
    // CHECK-NEXT:   p4hir.state @stateB {
    // CHECK-NEXT:     p4hir.header_stack_extract_next %[[SMALL]] : !p4hir.ref<!hs_2xhdr>
    // CHECK-NEXT:     p4hir.transition to @stateA_1{{$}}
    // CHECK-NEXT:   }
    // CHECK-NEXT:   p4hir.state @stateA_1 {
    // CHECK-NEXT:     p4hir.header_stack_extract_next %[[BIG]] : !p4hir.ref<!hs_4xhdr>
    // CHECK-NEXT:     p4hir.transition to @stateB_1{{$}}
    // CHECK-NEXT:   }
    // CHECK-NEXT:   p4hir.state @stateB_1 {
    // CHECK-NEXT:     p4hir.header_stack_extract_next %[[SMALL]] : !p4hir.ref<!hs_2xhdr>
    // CHECK-NEXT:     p4hir.transition to @stateA_2{{$}}
    // CHECK-NEXT:   }
    // CHECK-NEXT:   p4hir.state @stateA_2 {
    // CHECK-NEXT:     p4hir.header_stack_extract_next %[[BIG]] : !p4hir.ref<!hs_4xhdr>
    // CHECK-NEXT:     p4hir.transition to @start_outOfBound_0{{$}}
    // CHECK-NEXT:   }
    // CHECK-NEXT:   p4hir.state @accept {
    // CHECK-NEXT:     p4hir.parser_accept{{$}}
    // CHECK-NEXT:   }
    // CHECK-NEXT:   p4hir.state @reject {
    // CHECK-NEXT:     p4hir.parser_reject{{$}}
    // CHECK-NEXT:   }
    // CHECK-NEXT:   p4hir.state @start_outOfBound_0 {
    // CHECK-NEXT:     p4hir.parser_reject with error #error_StackOutOfBounds{{$}}
    // CHECK-NEXT:   }
    // CHECK-NEXT:   p4hir.transition to @start{{$}}
    // CHECK-NEXT: }
    p4hir.parser @ConflictingSizeParser()() {
        %big = p4hir.variable ["big"] : <!hs4>
        %small = p4hir.variable ["small"] : <!hs2>
        p4hir.state @start {
            p4hir.transition to @stateA
        }
        p4hir.state @stateA {
            p4hir.header_stack_extract_next %big : !p4hir.ref<!hs4>
            p4hir.transition to @stateB
        }
        p4hir.state @stateB {
            p4hir.header_stack_extract_next %small : !p4hir.ref<!hs2>
            p4hir.transition to @stateA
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
