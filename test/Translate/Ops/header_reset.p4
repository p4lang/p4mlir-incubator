/*
 * SPDX-FileCopyrightText: 2026 The P4 Language Consortium
 *
 * SPDX-License-Identifier: Apache-2.0
 */

// RUN: p4mlir-translate --typeinference-only %s | FileCheck %s
// RUN: p4mlir-translate --typeinference-only %s | p4mlir-opt --p4hir-inline-controls --p4hir-inline-parsers | FileCheck %s --check-prefix=INLINE
// RUN: p4mlir-translate --typeinference-only --run-mlir-frontend %s | FileCheck %s --check-prefix=PIPE

header H { bit<8> x; }
struct Inner { H h; }
struct Outer { bit<8> tag; Inner inner; }

// CHECK-LABEL: p4hir.func @fresh
// CHECK: %[[INVALID:.*]] = p4hir.const #invalid
// CHECK: %[[BIT:.*]] = p4hir.struct_field_ref %arg0["__valid"]
// CHECK: p4hir.assign %[[INVALID]], %[[BIT]]
// CHECK-NOT: p4hir.assign
// CHECK: p4hir.read
bool fresh(out H h, inout H existing) {
    return existing.isValid() || h.isValid();
}

// CHECK-LABEL: p4hir.func action @locals
// CHECK: %[[LOCAL:.*]] = p4hir.variable ["local"]
// CHECK: %[[INVALID:.*]] = p4hir.const #invalid
// CHECK: %[[BIT:.*]] = p4hir.struct_field_ref %[[LOCAL]]["__valid"]
// CHECK: p4hir.assign %[[INVALID]], %[[BIT]]
// CHECK: %[[VALID:.*]] = p4hir.const #valid
// CHECK: %[[VALUE:.*]] = p4hir.struct ({{.*}}, %[[VALID]]) : !H
// CHECK: %[[INIT:.*]] = p4hir.variable ["initialized", init]
// CHECK-NEXT: p4hir.assign %[[VALUE]], %[[INIT]]
// CHECK-NOT: #invalid
// CHECK: %[[COPY:.*]] = p4hir.variable ["copied", init]
// CHECK-NEXT: p4hir.assign %arg0, %[[COPY]] : <!H>
// CHECK-NOT: #invalid
// CHECK: p4hir.return
action locals(in H src) {
    H local;
    H initialized = { 42 };
    H copied = src;
}

// CHECK-LABEL: p4hir.func action @nested
// CHECK-NOT: ["tag"]
// CHECK: %[[INNER:.*]] = p4hir.struct_field_ref %arg0["inner"]
// CHECK: %[[HDR:.*]] = p4hir.struct_field_ref %[[INNER]]["h"]
// CHECK: %[[INVALID:.*]] = p4hir.const #invalid
// CHECK: %[[BIT:.*]] = p4hir.struct_field_ref %[[HDR]]["__valid"]
// CHECK: p4hir.assign %[[INVALID]], %[[BIT]]
// CHECK: %[[PAIR:.*]] = p4hir.variable ["pair"]
// CHECK: %[[INVALID:.*]] = p4hir.const #invalid
// CHECK: %[[H:.*]] = p4hir.struct ({{.*}}, %[[INVALID]]) : !H
// CHECK: %[[T:.*]] = p4hir.tuple(%[[H]], {{.*}})
// CHECK: p4hir.assign %[[T]], %[[PAIR]]
// CHECK: p4hir.variable ["scalar"]
// CHECK-NEXT: p4hir.return
action nested(out Outer result) {
    tuple<H, bool> pair;
    bit<32> scalar;
}

// CHECK-LABEL: p4hir.control @Child
// CHECK: p4hir.struct_field_ref %arg0["__valid"]
// CHECK: %[[LOCAL:.*]] = p4hir.variable ["local"]
// CHECK: p4hir.struct_field_ref %[[LOCAL]]["__valid"]
// CHECK: p4hir.control_apply
control Child(out H result) {
    H local;
    apply {
        result = local;
        local.setValid();
    }
}

// INLINE-LABEL: p4hir.control @Parent
// INLINE: %[[OUT_INVALID:.*]] = p4hir.const #invalid
// INLINE: %[[OUT:.*]] = p4hir.variable {{.*}} : <!H>
// INLINE: %[[LOCAL:.*]] = p4hir.variable {{.*}} : <!H>
// INLINE: %[[INVALID:.*]] = p4hir.const #invalid
// INLINE: p4hir.control_apply
// INLINE: %[[OBIT:.*]] = p4hir.struct_field_ref %[[OUT]]["__valid"]
// INLINE: p4hir.assign %[[OUT_INVALID]], %[[OBIT]]
// INLINE: %[[LBIT:.*]] = p4hir.struct_field_ref %[[LOCAL]]["__valid"]
// INLINE: p4hir.assign %[[INVALID]], %[[LBIT]]
// INLINE: p4hir.read %[[LOCAL]]
// INLINE: %[[OBIT:.*]] = p4hir.struct_field_ref %[[OUT]]["__valid"]
// INLINE: p4hir.assign %[[OUT_INVALID]], %[[OBIT]]
// INLINE: %[[LBIT:.*]] = p4hir.struct_field_ref %[[LOCAL]]["__valid"]
// INLINE: p4hir.assign %[[INVALID]], %[[LBIT]]
// INLINE: p4hir.read %[[LOCAL]]
control Parent(inout H first, inout H second) {
    Child() child;
    apply {
        child.apply(first);
        child.apply(second);
    }
}

// The action sees the caller's original header until its out argument is copied back.
// PIPE-LABEL: p4hir.control @Capture
// PIPE: %[[H:.*]] = p4hir.variable ["h"]
// PIPE: p4hir.func action @inspect(%[[ARG:[^:]+]]:
// PIPE: %[[INVALID:.*]] = p4hir.const #invalid
// PIPE: %[[BIT:.*]] = p4hir.struct_field_ref %[[ARG]]["__valid"]
// PIPE: p4hir.assign %[[INVALID]], %[[BIT]]
// PIPE: %[[CAPTURED:.*]] = p4hir.symbol_ref @Capture_h$
// PIPE: p4hir.struct_field_ref %[[CAPTURED]]["__valid"]
// PIPE: p4hir.control_apply
// PIPE: %[[TEMP:.*]] = p4hir.variable ["x_out_arg"]
// PIPE: p4hir.call @inspect (%[[TEMP]])
// PIPE: %[[VALUE:.*]] = p4hir.read %[[TEMP]]
// PIPE: p4hir.assign %[[VALUE]], %[[H]]
// PIPE: p4hir.call @set (%[[H]])
// PIPE: p4hir.call @relay (%x_out_arg
control Capture(out bool seen, out H result) {
    H h;
    action inspect(out H x) {
        seen = h.isValid();
        x.setValid();
    }
    action set(out H x) {
        x.setValid();
    }
    action relay(out H x) {
        inspect(x);
    }
    apply {
        h.setValid();
        inspect(h);
        set(h);
        relay(h);
        result = h;
    }
}

// CHECK-LABEL: p4hir.parser @Sub
// CHECK: %[[BIT:.*]] = p4hir.struct_field_ref %arg0["__valid"]
// CHECK: p4hir.assign %{{.*}}, %[[BIT]]
// CHECK: %[[LOCAL:.*]] = p4hir.variable ["local"]
// CHECK: p4hir.struct_field_ref %[[LOCAL]]["__valid"]
// CHECK: p4hir.state @start
parser Sub(out H result) {
    H local;
    state start {
        result = local;
        local.setValid();
        transition accept;
    }
}

// INLINE-LABEL: p4hir.parser @Main
// INLINE: %[[LOCAL:.*]] = p4hir.variable {{.*}} : <!H>
// INLINE: %[[INVALID:.*]] = p4hir.const #invalid
// INLINE: %[[BIT:.*]] = p4hir.struct_field_ref %[[LOCAL]]["__valid"]
// INLINE: p4hir.assign %[[INVALID]], %[[BIT]]
// INLINE: p4hir.read %[[LOCAL]]
// INLINE: p4hir.transition to
// INLINE: %[[BIT:.*]] = p4hir.struct_field_ref %[[LOCAL]]["__valid"]
// INLINE: p4hir.assign %[[INVALID]], %[[BIT]]
// INLINE: p4hir.read %[[LOCAL]]
parser Main(inout H first, inout H second) {
    Sub() sub;
    state start {
        sub.apply(first);
        sub.apply(second);
        transition accept;
    }
}
