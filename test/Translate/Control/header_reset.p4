/*
 * SPDX-FileCopyrightText: 2026 The P4 Language Consortium
 *
 * SPDX-License-Identifier: Apache-2.0
 */

// RUN: p4mlir-translate %s | FileCheck %s
// RUN: p4mlir-translate --excludeFrontendPasses ResetHeaders %s | FileCheck %s

header H { bit<8> field; }
type bit<8> Tag;
header Tagged { Tag tag; }
struct Mixed { Tag tag; H h; varbit<32> payload; }
control Pipe(out H result, out bool valid, out H generic, out Tagged element, out H nested);
parser Parse(in bool again, out H result);

bool observe(out H h) {
    return h.isValid();
}

void copyOut<T>(out T x, out T y) {
    y = x;
}

void readMixed(out Mixed value, out H result) {
    result = value.h;
}

// CHECK-LABEL: p4hir.control @C(
// CHECK: p4hir.control_apply
// CHECK: %[[INVALID:.*]] = p4hir.const #invalid
// CHECK: %[[BIT:.*]] = p4hir.struct_field_ref %[[LOCAL:[^ ]+]]["__valid"]
// CHECK: p4hir.assign %[[INVALID]], %[[BIT]]
// CHECK: p4hir.read %[[LOCAL]] : <!H>
// CHECK: %[[RESET:.*]] = p4hir.const #invalid
// CHECK: %[[OUT:.*]] = p4hir.struct_field_ref %[[ARG:[^ ]+]]["__valid"]
// CHECK: p4hir.assign %[[RESET]], %[[OUT]]
// CHECK: %[[READ:.*]] = p4hir.struct_field_ref %[[ARG]]["__valid"]
// CHECK: p4hir.read %[[READ]]
// CHECK: p4hir.assign %{{.*}}, %arg0 : <!H>
// CHECK: %[[RESET:.*]] = p4hir.const #invalid
// CHECK: %[[BIT:.*]] = p4hir.struct_field_ref %[[X:[^ ]+]]["__valid"]
// CHECK: p4hir.assign %[[RESET]], %[[BIT]]
// CHECK: %[[COPY:.*]] = p4hir.read %[[X]] : <!H>
// CHECK: p4hir.assign %[[COPY]], %[[Y:[^ ]+]] : <!H>
// CHECK: %[[RESULT:.*]] = p4hir.read %[[Y]] : <!H>
// CHECK: p4hir.assign %[[RESULT]], %arg2 : <!H>
// CHECK: %[[DATA:.*]] = p4hir.struct_field_ref %{{.*}}["data"]
// CHECK: %[[ELT:.*]] = p4hir.array_element_ref %[[DATA]]
// CHECK: %[[INVALID:.*]] = p4hir.const #invalid
// CHECK: %[[BIT:.*]] = p4hir.struct_field_ref %[[ELT]]["__valid"]
// CHECK: p4hir.assign %[[INVALID]], %[[BIT]]
// CHECK: p4hir.struct_field_ref %{{.*}}["nextIndex"]
// CHECK-NOT: ["tag"]
// CHECK-NOT: ["payload"]
// CHECK: %[[HDR:.*]] = p4hir.struct_field_ref %{{.*}}["h"]
// CHECK: %[[INVALID:.*]] = p4hir.const #invalid
// CHECK: %[[BIT:.*]] = p4hir.struct_field_ref %[[HDR]]["__valid"]
// CHECK: p4hir.assign %[[INVALID]], %[[BIT]]
// CHECK: p4hir.read %{{.*}} : <!H>
control C(out H result, out bool valid, out H generic, out Tagged element, out H nested) {
    H local;
    H copy = local;
    apply {
        H tmp;
        tmp.setValid();
        valid = observe(tmp);
        result = copy;

        H original = { 1 };
        copyOut<H>(original, generic);

        Tagged[2] stack;
        element = stack[0];

        Mixed mixed;
        readMixed(mixed, nested);
    }
}

// CHECK-LABEL: p4hir.parser @P(
// CHECK: p4hir.state @repeat
// CHECK: %[[INVALID:.*]] = p4hir.const #invalid
// CHECK: %[[BIT:.*]] = p4hir.struct_field_ref %[[LOCAL:[^ ]+]]["__valid"]
// CHECK: p4hir.assign %[[INVALID]], %[[BIT]]
// CHECK: p4hir.read %[[LOCAL]] : <!H>
parser P(in bool again, out H result) {
    state start { transition repeat; }
    state repeat {
        H local;
        result = local;
        local.setValid();
        transition select(again) {
            true: repeat;
            default: accept;
        }
    }
}

package Top(Parse p, Pipe pipe);
Top(P(), C()) main;
