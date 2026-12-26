// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

// RUN: p4mlir-opt --p4hir-inline-controls %s | FileCheck %s

!b8i = !p4hir.bit<8>
!S = !p4hir.struct<"S", field: !b8i>
module @p4_main {
  p4hir.control @Child(%arg0: !p4hir.ref<!b8i> {p4hir.dir = #p4hir<dir inout>})() {
    p4hir.control_local @param = %arg0 : !p4hir.ref<!b8i>
    %value = p4hir.read %arg0 : <!b8i>
    p4hir.control_local @snapshot = %value : !b8i
    p4hir.control_apply {
      p4hir.assign %value, %arg0 : <!b8i>
    }
  }

  p4hir.control @Derived(%arg0: !p4hir.ref<!S> {p4hir.dir = #p4hir<dir inout>})() {
    p4hir.control_local @base = %arg0 : !p4hir.ref<!S>
    %field = p4hir.struct_field_ref %arg0["field"] : <!S>
    p4hir.control_local @part = %field : !p4hir.ref<!b8i>
    p4hir.control_apply {
      %one = p4hir.const #p4hir.int<1> : !b8i
      p4hir.assign %one, %field : <!b8i>
    }
  }

  // CHECK-LABEL: p4hir.control @Parent
  // CHECK: %[[PARAM:.*]] = p4hir.variable
  // CHECK: %[[SNAPSHOT:.*]] = p4hir.variable
  // CHECK: p4hir.control_apply
  // CHECK: p4hir.assign %{{.*}}, %[[PARAM]]
  // CHECK: %[[VALUE:.*]] = p4hir.read %[[PARAM]]
  // CHECK: p4hir.assign %[[VALUE]], %[[SNAPSHOT]]
  p4hir.control @Parent()() {
    p4hir.instantiate @p4_main::@Child () as @child
    p4hir.instantiate @p4_main::@Derived () as @derived
    p4hir.control_apply {
      %v = p4hir.variable ["v"] : <!b8i>
      p4hir.apply @child(%v) : (!p4hir.ref<!b8i>) -> ()
      // CHECK: %[[S:.*]] = p4hir.variable ["s"]
      // CHECK: %[[REF:.*]] = p4hir.struct_field_ref %[[BASE:[^ ]+]]["field"]
      // CHECK: p4hir.assign %{{.*}}, %[[PART:[^ ]+]] : <!b8i>
      // CHECK: %[[FIELD:.*]] = p4hir.read %[[PART]]
      // CHECK: p4hir.assign %[[FIELD]], %[[REF]]
      // CHECK: %[[RESULT:.*]] = p4hir.read %[[BASE]]
      // CHECK: p4hir.assign %[[RESULT]], %[[S]]
      %s = p4hir.variable ["s"] : <!S>
      p4hir.apply @derived(%s) : (!p4hir.ref<!S>) -> ()
    }
  }
}
