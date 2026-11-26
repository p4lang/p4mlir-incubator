// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-translate --typeinference-only %s | FileCheck %s
// A select without a default case rejects with error.NoMatch: the synthesized
// default case goes to a noMatch state that rejects with the program's error
// type. noMatch is renamed if the parser already has a state with that name,
// and no state is added when every select has a default case.
// CHECK: !error = !p4hir.error<NoMatch, StackOutOfBounds, BadHeader>
// CHECK-NOT: !p4hir.error<
// CHECK: #error_NoMatch = #p4hir.error<NoMatch, !error> : !error
// CHECK-LABEL: p4hir.parser @p1(
// CHECK-SAME: %[[ARG0:.*]]: !b8i {p4hir.dir = #p4hir<dir in>, p4hir.param_name = "foo"}, %[[ARG1:.*]]: !p4hir.ref<!p4hir.bool> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "matches"})() {
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     p4hir.transition_select %[[ARG0]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C1_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @next{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @noMatch{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @next {
// CHECK-NEXT:     %[[TRUE:.*]] = p4hir.const #true{{$}}
// CHECK-NEXT:     p4hir.assign %[[TRUE]], %[[ARG1]] : <!p4hir.bool>
// CHECK-NEXT:     p4hir.transition to @accept{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @accept {
// CHECK-NEXT:     p4hir.parser_accept{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @reject {
// CHECK-NEXT:     p4hir.parser_reject{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @noMatch {
// CHECK-NEXT:     p4hir.parser_reject with error #error_NoMatch{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.transition to @start{{$}}
// CHECK-NEXT: }
// CHECK-LABEL: p4hir.parser @p2(
// CHECK-SAME: %[[ARG0:.*]]: !b8i {p4hir.dir = #p4hir<dir in>, p4hir.param_name = "foo"}, %[[ARG1:.*]]: !p4hir.ref<!p4hir.bool> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "matches"})() {
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     p4hir.transition_select %[[ARG0]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C1_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @noMatch{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @noMatch_0{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @noMatch {
// CHECK-NEXT:     %[[FALSE:.*]] = p4hir.const #false{{$}}
// CHECK-NEXT:     p4hir.assign %[[FALSE]], %[[ARG1]] : <!p4hir.bool>
// CHECK-NEXT:     p4hir.transition to @accept{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @accept {
// CHECK-NEXT:     p4hir.parser_accept{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @reject {
// CHECK-NEXT:     p4hir.parser_reject{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @noMatch_0 {
// CHECK-NEXT:     p4hir.parser_reject with error #error_NoMatch{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.transition to @start{{$}}
// CHECK-NEXT: }
// CHECK-LABEL: p4hir.parser @p3(
// CHECK-SAME: %[[ARG0:.*]]: !b8i {p4hir.dir = #p4hir<dir in>, p4hir.param_name = "foo"}, %[[ARG1:.*]]: !p4hir.ref<!p4hir.bool> {p4hir.dir = #p4hir<dir out>, p4hir.param_name = "matches"})() {
// CHECK-NEXT:   p4hir.state @start {
// CHECK-NEXT:     p4hir.transition_select %[[ARG0]] : !b8i {
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[C1_B8I:.*]] = p4hir.const #int1_b8i{{$}}
// CHECK-NEXT:         %[[SET:.*]] = p4hir.set (%[[C1_B8I]]) : !p4hir.set<!b8i>
// CHECK-NEXT:         p4hir.yield %[[SET]] : !p4hir.set<!b8i>
// CHECK-NEXT:       } to @accept{{$}}
// CHECK-NEXT:       p4hir.select_case {
// CHECK-NEXT:         %[[EVERYTHING:.*]] = p4hir.const #everything{{$}}
// CHECK-NEXT:         p4hir.yield %[[EVERYTHING]] : !p4hir.set<!p4hir.dontcare>
// CHECK-NEXT:       } to @reject{{$}}
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @accept {
// CHECK-NEXT:     p4hir.parser_accept{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.state @reject {
// CHECK-NEXT:     p4hir.parser_reject{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   p4hir.transition to @start{{$}}
// CHECK-NEXT: }

error { NoMatch, StackOutOfBounds, BadHeader }

parser p1(in bit<8> foo, out bool matches) {
    state start {
        transition select(foo) {
            1: next;
        }
    }

    state next {
        matches = true;
        transition accept;
    }
}

parser p2(in bit<8> foo, out bool matches) {
    state start {
        transition select(foo) {
            1: noMatch;
        }
    }

    state noMatch {
        matches = false;
        transition accept;
    }
}

parser p3(in bit<8> foo, out bool matches) {
    state start {
        transition select(foo) {
            1: accept;
            default: reject;
        }
    }
}
