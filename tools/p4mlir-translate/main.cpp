// SPDX-FileCopyrightText: 2025 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

/*
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

#include <cstdlib>
#include <iostream>

#include "frontends/common/constantFolding.h"
#include "frontends/common/parseInput.h"
#include "frontends/common/parser_options.h"
#include "frontends/p4/checkCoreMethods.h"
#include "frontends/p4/checkNamedArgs.h"
#include "frontends/p4/createBuiltins.h"
#include "frontends/p4/defaultArguments.h"
#include "frontends/p4/defaultValues.h"
#include "frontends/p4/deprecated.h"
#include "frontends/p4/directCalls.h"
#include "frontends/p4/entryPriorities.h"
#include "frontends/p4/frontend.h"
#include "frontends/p4/getV1ModelVersion.h"
#include "frontends/p4/removeOpAssign.h"
#include "frontends/p4/removeReturns.h"
#include "frontends/p4/specialize.h"
#include "frontends/p4/specializeGenericFunctions.h"
#include "frontends/p4/specializeGenericTypes.h"
#include "frontends/p4/staticAssert.h"
#include "frontends/p4/structInitializers.h"
#include "frontends/p4/tableKeyNames.h"
#include "frontends/p4/toP4/toP4.h"
#include "frontends/p4/typeChecking/bindVariables.h"
#include "frontends/p4/validateMatchAnnotations.h"
#include "frontends/p4/validateParsedProgram.h"
#include "frontends/p4/validateStringAnnotations.h"
#include "frontends/p4/validateValueSets.h"
#include "gc/gc.h"
#include "ir/dump.h"
#include "ir/ir.h"
#include "ir/visitor.h"
#include "lib/compile_context.h"
#include "lib/crash.h"
#include "lib/error.h"
#include "lib/gc.h"
#include "options.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/SourceMgr.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Pass/PassManager.h"
#include "p4mlir/Common/Registration.h"
#include "p4mlir/Dialect/P4CoreLib/P4CoreLib_Dialect.h"
#include "p4mlir/Dialect/P4HIR/P4HIR_Dialect.h"
#include "p4mlir/Dialect/P4HIR/Pipelines/Passes.h"
#include "p4mlir/P4C/translate.h"
#pragma GCC diagnostic pop

namespace {
void log_dump(const P4::IR::Node *node, const char *head) {
    if (node && LOGGING(1)) {
        if (head)
            std::cout << '+' << std::setw(strlen(head) + 6) << std::setfill('-') << "+\n| " << head
                      << " |\n"
                      << '+' << std::setw(strlen(head) + 3) << "+" << std::endl
                      << std::setfill(' ');
        if (LOGGING(2))
            dump(node);
        else
            std::cout << *node << std::endl;
    }
}

// P4C hoists declarations, specializes generic functions and inlines calls before
// translation. Carry the reset at its execution point as a typed intrinsic, not
// as `...`: the latter also initializes every unrelated field of a struct.
// '$' cannot occur in a P4 source identifier.
const P4::cstring resetName("$p4mlir_reset");

class PreserveHeaderResets : public P4::Transform, public P4::ResolutionContext {
    llvm::DenseSet<const P4::IR::Type *> headerTypes;
    bool used = false;

    const P4::IR::Expression *reset(const P4::IR::Node *node, const P4::IR::Type *type) {
        using namespace P4::IR;
        used = true;
        return new MethodCallExpression(node->srcInfo, new PathExpression(resetName),
                                        new Vector<Type>{type}, new Vector<Argument>());
    }

    const P4::IR::Node *postorder(P4::IR::P4Program *program) override {
        if (!used) return program;
        using namespace P4::IR;
        auto *params = new TypeParameters({new Type_Var("T")});
        auto *type = new Type_Method(params, new Type_Name("T"), new ParameterList(), resetName);
        auto *pure = new Annotation(Annotation::pureAnnotation, {});
        auto *method = new Method(resetName, type, Vector<Annotation>{pure});
        program->objects.insert(program->objects.begin(), method);
        return program;
    }

    bool containsHeader(const P4::IR::Type *type) {
        using namespace P4::IR;
        if (auto name = type->to<Type_Name>()) {
            auto decl = resolvePath(name->path, true);
            // A type variable may become a header only after specialization.
            return decl && (decl->is<Type_Var>() || headerTypes.contains(decl->to<Type>()));
        }
        if (auto array = type->to<Type_Array>()) return containsHeader(array->elementType);
        if (auto tuple = type->to<Type_Tuple>())
            return llvm::any_of(tuple->components, [&](auto *t) { return containsHeader(t); });
        if (auto spec = type->to<Type_Specialized>())
            return containsHeader(spec->baseType) ||
                   llvm::any_of(*spec->arguments, [&](auto *t) { return containsHeader(t); });
        return headerTypes.contains(type);
    }

    const P4::IR::Node *postorder(P4::IR::Type_StructLike *type) override {
        if (type->is<P4::IR::Type_Header>() || type->is<P4::IR::Type_HeaderUnion>() ||
            llvm::any_of(type->fields, [&](auto *f) { return containsHeader(f->type); }))
            headerTypes.insert(getOriginal<P4::IR::Type_StructLike>());
        return type;
    }

    const P4::IR::Node *postorder(P4::IR::Type_Typedef *type) override {
        if (containsHeader(type->type)) headerTypes.insert(getOriginal<P4::IR::Type_Typedef>());
        return type;
    }

    const P4::IR::Node *postorder(P4::IR::Declaration_Variable *decl) override {
        if (!decl->initializer && !getContext()->node->is<P4::IR::ForInStatement>() &&
            containsHeader(decl->type))
            decl->initializer = reset(decl, decl->type);
        return decl;
    }

    const P4::IR::Node *postorder(P4::IR::BlockStatement *body) override {
        const auto *parent = getContext()->node;
        const auto *function = parent->to<P4::IR::IFunctional>();
        if (!function) return body;
        for (auto *param : function->getParameters()->parameters) {
            if (param->direction != P4::IR::Direction::Out || !containsHeader(param->type))
                continue;
            auto *assign = new P4::IR::AssignmentStatement(
                param->srcInfo, new P4::IR::PathExpression(param->name), reset(param, param->type));
            body->components.insert(body->components.begin(), assign);
        }
        return body;
    }
};

class FrontEndConverter : public P4::P4MLIR::P4HIRConverter {
    static bool isReset(const P4::IR::Expression *expr) {
        auto *call = expr->to<P4::IR::MethodCallExpression>();
        auto *path = call ? call->method->to<P4::IR::PathExpression>() : nullptr;
        return path && path->path->name == resetName;
    }

 public:
    FrontEndConverter(mlir::OpBuilder &builder, P4::TypeMap *typeMap)
        : P4HIRConverter(builder, typeMap, /*defaultInitialize=*/true) {
        explicitHeaderResets = true;
    }

    using P4HIRConverter::preorder;

    bool preorder(const P4::IR::Method *method) override {
        return method->name != resetName && P4HIRConverter::preorder(method);
    }

    bool preorder(const P4::IR::AssignmentStatement *assign) override {
        if (!isReset(assign->right)) return P4HIRConverter::preorder(assign);
        emitHeaderReset(getLoc(assign), resolveReference(assign->left));
        return false;
    }

    bool preorder(const P4::IR::MethodCallExpression *call) override {
        if (!isReset(call)) return P4HIRConverter::preorder(call);
        // Def-use simplification can drop a dead assignment but retain its call.
        if (getParent<P4::IR::MethodCallStatement>()) return false;
        setValue(call, buildResetValue(getLoc(call), getOrCreateType(call)));
        return false;
    }
};

/** Changes the value of strictStruct in the typeMap */
class SetStrictStruct : public P4::Inspector {
    P4::TypeMap *typeMap;
    bool strictStruct;

 public:
    SetStrictStruct(P4::TypeMap *typeMap, bool strict) : typeMap(typeMap), strictStruct(strict) {}
    bool preorder(const P4::IR::P4Program *) override { return false; }
    Visitor::profile_t init_apply(const P4::IR::Node *node) override {
        typeMap->setStrictStruct(strictStruct);
        return Inspector::init_apply(node);
    }
};

}  // namespace

int main(int argc, char *const argv[]) {
    setup_gc_logging();
    P4::setup_signals();

    P4::AutoCompileContext autoP4MLIRTranslateContext(new P4::MLIR::TranslateContext);
    auto &options = P4::MLIR::TranslateContext::get().options();
    options.langVersion = P4::CompilerOptions::FrontendVersion::P4_16;

    if (options.process(argc, argv) == nullptr || P4::errorCount() > 0) return EXIT_FAILURE;

    options.setInputFile();
    const auto *program = P4::parseP4File(options);

    if (program == nullptr || P4::errorCount() > 0) return EXIT_FAILURE;

    log_dump(program, "Parsed program");
    auto hook = options.getDebugHook();
    P4::TypeMap typeMap;
    if (!options.parseOnly) {
        if (options.typeinferenceOnly) {
            P4::FrontEndPolicy policy;

            P4::ParseAnnotations *parseAnnotations = policy.getParseAnnotations();
            if (!parseAnnotations) parseAnnotations = new P4::ParseAnnotations();

            P4::PassManager passes({
                new P4::P4V1::GetV1ModelVersion,
                // Parse annotations
                new P4::ParseAnnotationBodies(parseAnnotations, &typeMap),
                // Simple checks on parsed program
                new P4::ValidateParsedProgram(),
                // Synthesize some built-in constructs
                new P4::CreateBuiltins(),
                new P4::CheckShadowing(),
                // First pass of constant folding, before types are known --
                // may be needed to compute types.
                new P4::ConstantFolding(policy.getConstantFoldingPolicy()),
                // Validate @name/@deprecated/@noWarn. Should run after constant folding.
                new P4::ValidateStringAnnotations(),
                new P4::InstantiateDirectCalls(),
                new P4::Deprecated(),
                new P4::CheckNamedArgs(),
                // Type checking and type inference.  Also inserts
                // explicit casts where implicit casts exist.
                new SetStrictStruct(&typeMap, true),  // Next pass uses strict struct checking
                new P4::TypeInference(&typeMap, false, false),  // insert casts, don't check arrays
                new SetStrictStruct(&typeMap, false),
                new P4::ValidateMatchAnnotations(&typeMap),
                new P4::ValidateValueSets(),
                new P4::DefaultValues(&typeMap),
                new P4::BindTypeVariables(&typeMap),
                new P4::EntryPriorities(),
                new P4::PassRepeated({
                    new P4::SpecializeGenericTypes(&typeMap),
                    new P4::DefaultArguments(
                        &typeMap),  // add default argument values to parameters
                    new SetStrictStruct(&typeMap, true),  // Next pass uses strict struct checking
                    new P4::TypeInference(&typeMap, false),  // more casts may be needed
                    new SetStrictStruct(&typeMap, false),
                    new P4::SpecializeGenericFunctions(&typeMap),
                }),
                new P4::CheckCoreMethods(&typeMap),
                new P4::StaticAssert(&typeMap),
                new P4::StructInitializers(&typeMap),  // TODO: Decide if we can do the same at MLIR
                                                       // level to reduce GC traffic
                new P4::TableKeyNames(&typeMap),
                new P4::TypeChecking(nullptr, &typeMap, true),
            });
            passes.setName("TypeInference");
            passes.setStopOnError(true);
            passes.addDebugHook(hook, true);
            program = program->apply(passes);
        } else {
            program = program->apply(PreserveHeaderResets());
            if (!program || P4::errorCount() > 0) return EXIT_FAILURE;
            P4::FrontEnd fe;
            fe.addDebugHook(hook);
            program = fe.run(options, program);
            if (!program || P4::errorCount() > 0) return EXIT_FAILURE;

            P4::PassManager post({
                new P4::TypeChecking(nullptr, &typeMap, true),
            });
            post.setName("TypeInference");
            post.setStopOnError(true);
            post.addDebugHook(hook, true);
            program = program->apply(post);
        }
    }

    if (P4::errorCount() > 0) return EXIT_FAILURE;

    // BUG_CHECK(options.typeinferenceOnly, "TODO: fill TypeMap");

    log_dump(program, "After frontend");

    // MLIR uses thread local storage which is not registered by GC causing
    // double frees
#if HAVE_LIBGC
    GC_disable();
#endif

    mlir::DialectRegistry registry;
    registry.insert<P4::P4MLIR::P4HIR::P4HIRDialect, P4::P4MLIR::P4CoreLib::P4CoreLibDialect>();
    P4::P4MLIR::registerCommonFrontEndPipeline();

    mlir::MLIRContext context(registry);
    context.loadAllAvailableDialects();

    llvm::SourceMgr sourceMgr;
    mlir::SourceMgrDiagnosticHandler sourceMgrHandler(sourceMgr, &context);

    auto mod = [&]() {
        if (options.typeinferenceOnly || options.parseOnly)
            return P4::P4MLIR::toMLIR(context, program, &typeMap);
        mlir::OpBuilder builder(&context);
        FrontEndConverter converter(builder, &typeMap);
        return P4::P4MLIR::toMLIR(converter, program);
    }();
    if (!mod) return EXIT_FAILURE;

    if (options.mlirFrontend) {
        P4::P4MLIR::CommonFrontEndPipelineOpts mlirFEOptions;
        mlir::PassManager pm(&context);
        P4::P4MLIR::buildCommonFrontEndPassPipeline(pm, mlirFEOptions);

        if (failed(pm.run(*mod))) {
            llvm::errs() << "Failed to run MLIR passes\n";
            return EXIT_FAILURE;
        }
    }

    mlir::OpPrintingFlags flags;
    if (!options.noDump) mod->print(llvm::outs(), flags.enableDebugInfo(options.printLoc));

    if (P4::Log::verbose()) std::cerr << "Done." << std::endl;
    return P4::errorCount() > 0 ? EXIT_FAILURE : EXIT_SUCCESS;
}
