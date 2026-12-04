// SPDX-FileCopyrightText: 2025 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-opt  --p4hir-inline-controls --canonicalize %s | FileCheck %s

// Table properties must keep their names when a control is inlined.

!b8i = !p4hir.bit<8>
#int1_b8i = #p4hir.int<1> : !b8i
!infint = !p4hir.infint
#int10_infint = #p4hir.int<10> : !infint

// CHECK-LABEL: module
module @p4_main {
  p4hir.control @Callee()() {
    p4hir.func action @a1() {
      p4hir.return
    }
    p4hir.table @t {
      p4hir.table_actions {
        p4hir.table_action @a1() {
          p4hir.call @a1 () : () -> ()
        }
      }
      p4hir.table_default_action {
        p4hir.call @a1 () : () -> ()
      }
      %priority_delta = p4hir.table_property "priority_delta" {
        %c10 = p4hir.const #int10_infint
        p4hir.yield %c10 : !infint
      } : !infint
    }
    p4hir.control_apply {
    }
  }
  // CHECK-LABEL: p4hir.control @Caller
  p4hir.control @Caller()() {
    p4hir.instantiate @p4_main::@Callee () as @c

    // CHECK-LABEL: p4hir.table @c.t
    // CHECK:         p4hir.table_actions {
    // CHECK:           p4hir.table_action @a1() {
    // CHECK:         p4hir.table_default_action {
    // CHECK:         p4hir.table_property "priority_delta" {
    // CHECK-NOT:     c.priority_delta
    p4hir.control_apply {
      p4hir.apply @c() : () -> ()
    }
  }
}
