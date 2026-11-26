// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

#include "p4mlir/Transforms/ParserSymbolicExecution.h"

#include <algorithm>
#include <deque>
#include <functional>

#include "llvm/ADT/APSInt.h"
#include "llvm/Support/Debug.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "p4mlir/Dialect/P4HIR/P4HIR_Attrs.h"

#define DEBUG_TYPE "p4hir-parser-unroll"

using namespace mlir;

namespace P4::P4MLIR {

bool StackId::operator<(const StackId &rhs) const {
    if (base != rhs.base) return base < rhs.base;
    return path.getFieldID() < rhs.path.getFieldID();
}

// Fields of the same variable overlap if one is nested in the other.
bool StackId::overlaps(const StackId &rhs) const {
    return base == rhs.base && (P4HIR::FieldPath::canSubtract(path, rhs.path) ||
                                P4HIR::FieldPath::canSubtract(rhs.path, path));
}

// Encode as [base, fieldID]; the base determines the root type of the path.
mlir::Attribute StackId::asAttribute() const {
    return mlir::DenseI64ArrayAttr::get(
        path.getRootType().getContext(),
        {static_cast<int64_t>(base), static_cast<int64_t>(path.getFieldID())});
}

// Restrict a value map to the entries overlapping the given keys.
ValueMap ValueMap::restrictTo(const llvm::DenseSet<StackId> &keep) const {
    ValueMap restricted;
    for (auto &entry : data)
        if (llvm::any_of(keep, [&](StackId keepKey) { return keepKey.overlaps(entry.first); }))
            restricted.insert(entry);
    return restricted;
}

// Keep only the values both maps agree on.
ValueMap ValueMap::intersect(const ValueMap &other) const {
    ValueMap merged;
    for (auto &entry : data) {
        auto it = other.data.find(entry.first);
        if (it != other.data.end() && it->second == entry.second) merged.insert(entry);
    }
    merged.snapshots = snapshots;
    merged.snapshots.insert(other.snapshots.begin(), other.snapshots.end());
    return merged;
}

std::optional<mlir::TypedAttr> ValueMap::findSnapshot(mlir::Value value) const {
    auto it = snapshots.find(value);
    if (it == snapshots.end()) return std::nullopt;
    return it->second;
}

void ValueMap::eraseOverlapping(StackId key) {
    llvm::SmallVector<StackId> overlapping;
    for (auto &entry : data)
        if (entry.first.overlaps(key)) overlapping.push_back(entry.first);
    for (auto stackId : overlapping) data.erase(stackId);
}

// Encode value map as sorted [stackId, value] ArrayAttr.
mlir::ArrayAttr ValueMap::encode(mlir::MLIRContext *context) const {
    auto entries = llvm::to_vector(data);
    llvm::sort(entries, llvm::less_first());
    llvm::SmallVector<mlir::Attribute> encoded;
    for (auto &entry : entries)
        encoded.push_back(mlir::ArrayAttr::get(context, {entry.first.asAttribute(), entry.second}));
    return mlir::ArrayAttr::get(context, encoded);
}

VisitedKey SymbolicResult::makeVisitedKey(mlir::MLIRContext *context,
                                          P4HIR::ParserStateOp state,
                                          const ValueMap &valueMap) {
    return {state, valueMap.encode(context)};
}

void StackNumbering::copyNumbering(mlir::Value original, mlir::Value cloned) {
    if (auto it = valueIds.find(original); it != valueIds.end())
        valueIds[cloned] = it->second;
}

// Stack variable id that a value refers to, if any.
mlir::FailureOr<StackId> StackNumbering::getStackId(mlir::Value value) {
    llvm::SmallVector<unsigned, 4> reversePath;
    unsigned base = 0;

    while (true) {
        if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(value)) {
            if (mlir::isa<P4HIR::ParserOp>(arg.getOwner()->getParentOp())) {
                base = forValue(arg);
                break;
            }
            // Fix cases where block arguments vary through branches.
            auto *block = arg.getOwner();
            unsigned argIndex = arg.getArgNumber();
            mlir::Value resolved;
            for (auto *pred : block->getPredecessors()) {
                auto branchOp =
                    mlir::dyn_cast<mlir::BranchOpInterface>(pred->getTerminator());
                if (!branchOp) return mlir::failure();
                unsigned succIndex = 0;
                for (unsigned i = 0, e = pred->getTerminator()->getNumSuccessors();
                     i < e; ++i) {
                    if (pred->getTerminator()->getSuccessor(i) == block) {
                        succIndex = i;
                        break;
                    }
                }
                mlir::Value forwarded =
                    branchOp.getSuccessorOperands(succIndex)[argIndex];
                if (!forwarded || (resolved && resolved != forwarded))
                    return mlir::failure();
                resolved = forwarded;
            }
            if (!resolved || resolved == arg) return mlir::failure();
            value = resolved;
            continue;
        }
        auto *definingOp = value.getDefiningOp();
        if (!definingOp) return mlir::failure();

        if (auto var = mlir::dyn_cast<P4HIR::VariableOp>(definingOp)) {
            base = forValue(var.getResult());
            break;
        }
        if (auto fieldRef = mlir::dyn_cast<P4HIR::StructFieldRefOp>(definingOp)) {
            reversePath.push_back(fieldRef.getFieldIndex());
            value = fieldRef.getInput();
            continue;
        }
        if (auto structExtract = mlir::dyn_cast<P4HIR::StructExtractOp>(definingOp)) {
            reversePath.push_back(structExtract.getFieldIndex());
            value = structExtract.getInput();
            continue;
        }
        if (auto readOp = mlir::dyn_cast<P4HIR::ReadOp>(definingOp)) {
            value = readOp.getRef();
            continue;
        }
        // Handle value propogation through IfOps
        if (auto regionBranch =
                mlir::dyn_cast<mlir::RegionBranchOpInterface>(definingOp)) {
            auto result = mlir::cast<mlir::OpResult>(value);
            unsigned resultIndex = result.getResultNumber();
            llvm::SmallVector<mlir::Value> predecessorValues;
            regionBranch.getPredecessorValues(
                mlir::RegionSuccessor(definingOp, definingOp->getResults()),
                resultIndex, predecessorValues);
            if (predecessorValues.empty()) return mlir::failure();
            mlir::Value resolved = predecessorValues.front();
            if (!resolved || resolved == value) return mlir::failure();
            for (auto predecessorValue : llvm::drop_begin(predecessorValues))
                if (predecessorValue != resolved) return mlir::failure();
            value = resolved;
            continue;
        }
        return mlir::failure();
    }

    P4HIR::FieldPath path(P4HIR::maybeUnref(value.getType()));
    for (unsigned field : llvm::reverse(reversePath))
        if (!path.try_append(field)) return mlir::failure();
    return StackId(base, path);
}

// Fold a value to constant attribute.
mlir::TypedAttr StackNumbering::foldToConstAttr(mlir::Value value, const ValueMap &valueMap) {
    if (auto snapshot = valueMap.findSnapshot(value)) return *snapshot;

    auto *definingOp = value.getDefiningOp();
    if (!definingOp) return {};

    if (mlir::isa<P4HIR::ReadOp, P4HIR::StructExtractOp>(definingOp)) {
        if (auto key = getStackId(value); succeeded(key)) {
            auto it = valueMap.find(*key);
            if (it != valueMap.end()) return it->second;
        }
        if (mlir::isa<P4HIR::ReadOp>(definingOp)) return {};
    }

    llvm::SmallVector<mlir::Attribute> operandConsts;
    for (mlir::Value operand : definingOp->getOperands()) {
        auto folded = foldToConstAttr(operand, valueMap);
        if (!folded) return {};
        operandConsts.push_back(folded);
    }
    llvm::SmallVector<mlir::OpFoldResult> results;
    if (mlir::failed(definingOp->fold(operandConsts, results)) || results.size() != 1) return {};
    if (auto attr = results[0].dyn_cast<mlir::Attribute>())
        return mlir::dyn_cast<mlir::TypedAttr>(attr);
    if (auto foldedValue = results[0].dyn_cast<mlir::Value>())
        return foldToConstAttr(foldedValue, valueMap);
    return {};
}

// Fold a value to constant integer.
mlir::FailureOr<llvm::APSInt> StackNumbering::foldToConstInt(mlir::Value value,
                                                              const ValueMap &valueMap) {
    if (auto attribute = foldToConstAttr(value, valueMap))
        if (auto constInt = P4HIR::getConstantInt(attribute))
            return *constInt;
    return mlir::failure();
}

// Increment a known nextIndex value after a .next access.
static void advanceNextIndex(ValueMap &valueMap, StackId nextIndexKey) {
    auto it = valueMap.find(nextIndexKey);
    if (it == valueMap.end()) return;
    auto current = P4HIR::getConstantInt(it->second);
    if (!current) {
        valueMap.erase(nextIndexKey);
        return;
    }
    llvm::APSInt advanced = *current;
    ++advanced;
    it->second = P4HIR::IntAttr::get(it->second.getType(), advanced);
}

static void interpretBlock(
    mlir::Block &block, ValueMap &valueMap,
    llvm::function_ref<void(mlir::Operation *, const ValueMap &)> onAccess,
    StackNumbering &numbering);

static ValueMap interpretRegion(
    mlir::Region &region, ValueMap valueMap,
    llvm::function_ref<void(mlir::Operation *, const ValueMap &)> onAccess,
    StackNumbering &numbering) {
    for (auto &regionBlock : region) interpretBlock(regionBlock, valueMap, onAccess, numbering);
    return valueMap;
}

// Collects array accesses, folds assigns and records the value of every read.
static void interpretBlock(
    mlir::Block &block, ValueMap &valueMap,
    llvm::function_ref<void(mlir::Operation *, const ValueMap &)> onAccess,
    StackNumbering &numbering) {
    for (auto &op : block) {
        if (auto extractNext = mlir::dyn_cast<P4HIR::HeaderStackExtractNextOp>(&op)) {
            onAccess(&op, valueMap);
            for (auto &bodyBlock : extractNext.getBody())
                interpretBlock(bodyBlock, valueMap, onAccess, numbering);
            if (auto nextIndexKey = numbering.getNextIndexKey(extractNext); succeeded(nextIndexKey))
                advanceNextIndex(valueMap, *nextIndexKey);
        } else if (mlir::isa<P4HIR::ArrayElementRefOp, P4HIR::ArrayGetOp>(&op)) {
            onAccess(&op, valueMap);
        } else if (auto variable = mlir::dyn_cast<P4HIR::VariableOp>(&op)) {
            numbering.declareVariable(variable, valueMap);
        } else if (mlir::isa<P4HIR::ReadOp, P4HIR::StructExtractOp>(&op)) {
            mlir::Value result = op.getResult(0);
            valueMap.recordSnapshot(result, numbering.foldToConstAttr(result, valueMap));
        } else if (auto assignOp = mlir::dyn_cast<P4HIR::AssignOp>(&op)) {
            auto key = numbering.getStackId(assignOp.getRef());
            if (failed(key)) continue;
            auto attribute = numbering.foldToConstAttr(assignOp.getValue(), valueMap);
            valueMap.eraseOverlapping(*key);
            if (attribute) valueMap[*key] = attribute;
        } else if (auto assignSliceOp = mlir::dyn_cast<P4HIR::AssignSliceOp>(&op)) {
            if (auto key = numbering.getStackId(assignSliceOp.getRef()); succeeded(key))
                valueMap.eraseOverlapping(*key);
        } else if (auto scopeOp = mlir::dyn_cast<P4HIR::ScopeOp>(&op)) {
            for (auto &scopeBlock : scopeOp.getRegion())
                interpretBlock(scopeBlock, valueMap, onAccess, numbering);
        } else if (auto ifOp = mlir::dyn_cast<P4HIR::IfOp>(&op)) {
            // A condition known in this iteration runs only its branch.
            if (auto condition = mlir::dyn_cast_or_null<P4HIR::BoolAttr>(
                    numbering.foldToConstAttr(ifOp.getCondition(), valueMap))) {
                valueMap = interpretRegion(
                    condition.getValue() ? ifOp.getThenRegion() : ifOp.getElseRegion(), valueMap,
                    onAccess, numbering);
                continue;
            }
            valueMap =
                interpretRegion(ifOp.getThenRegion(), valueMap, onAccess, numbering)
                    .intersect(interpretRegion(ifOp.getElseRegion(), valueMap, onAccess, numbering));
        } else if (op.getNumRegions() != 0) {
            // Regions may run any number of times, including not at all.
            ValueMap merged = valueMap;
            for (auto &region : op.getRegions())
                merged = merged.intersect(interpretRegion(region, valueMap, onAccess, numbering));
            valueMap = std::move(merged);
        } else if (!mlir::isa<P4HIR::StructFieldRefOp>(&op)) {
            // Any other op taking a reference, e.g. a call with an inout argument, may write it.
            for (mlir::Value operand : op.getOperands())
                if (mlir::isa<P4HIR::ReferenceType>(operand.getType()))
                    if (auto key = numbering.getStackId(operand); succeeded(key))
                        valueMap.eraseOverlapping(*key);
        }
    }
}

// Symbolically interpret a state's body, updating the value map.
ValueMap StackNumbering::interpretState(
    P4HIR::ParserStateOp state, ValueMap valueMap,
    llvm::function_ref<void(mlir::Operation *, const ValueMap &)> onAccess) {
    valueMap.clearSnapshots();
    interpretBlock(*state.getBlock(), valueMap, onAccess, *this);
    forgetStateLocals(state, valueMap);
    return valueMap;
}

// Stacks start empty only in out parameters and parser-level variables. in/inout parameters
// carry the caller's nextIndex; stacks declared in a state start empty at their declaration.
ValueMap StackNumbering::initialValueMap() const {
    ValueMap valueMap;
    for (auto &fields : stacks) {
        mlir::Value root = baseValues[fields.stackKey.getBase()];
        bool empty = false;
        if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(root)) {
            auto parser = mlir::dyn_cast<P4HIR::ParserOp>(argument.getOwner()->getParentOp());
            empty = parser && parser.getArgumentDirection(argument.getArgNumber()) ==
                                  P4HIR::ParamDirection::Out;
        } else if (auto variable = root.getDefiningOp<P4HIR::VariableOp>()) {
            empty = mlir::isa<P4HIR::ParserOp>(variable->getParentOp());
        }
        if (empty)
            valueMap[fields.nextIndexKey] = P4HIR::IntAttr::get(fields.nextIndexType, int64_t{0});
    }
    return valueMap;
}

// A declaration creates a new variable: forget values of the previous one, stacks start empty.
void StackNumbering::declareVariable(P4HIR::VariableOp variable, ValueMap &valueMap) {
    auto it = valueIds.find(variable.getResult());
    if (it == valueIds.end()) return;
    unsigned base = it->second;
    valueMap.eraseOverlapping(
        StackId(base, P4HIR::FieldPath(P4HIR::maybeUnref(variable.getType()))));
    for (auto &fields : stacks)
        if (fields.stackKey.getBase() == base)
            valueMap[fields.nextIndexKey] = P4HIR::IntAttr::get(fields.nextIndexType, int64_t{0});
}

// Variables declared in a state go out of scope when the state ends.
void StackNumbering::forgetStateLocals(P4HIR::ParserStateOp state, ValueMap &valueMap) {
    state.walk([&](P4HIR::VariableOp variable) {
        auto it = valueIds.find(variable.getResult());
        if (it == valueIds.end()) return;
        valueMap.eraseOverlapping(
            StackId(it->second, P4HIR::FieldPath(P4HIR::maybeUnref(variable.getType()))));
    });
}

bool isConditionalInState(mlir::Operation *op) {
    for (auto *parent = op->getParentOp(); parent && !mlir::isa<P4HIR::ParserStateOp>(parent);
         parent = parent->getParentOp())
        if (!mlir::isa<P4HIR::ScopeOp, P4HIR::HeaderStackExtractNextOp>(parent)) return true;
    return false;
}

// Collect index-variable ids referenced by a value.
void StackNumbering::collectVarsInIndex(mlir::Value value, llvm::DenseSet<StackId> &out) {
    auto *definingOp = value.getDefiningOp();
    if (!definingOp) return;
    if (mlir::isa<P4HIR::ReadOp, P4HIR::StructExtractOp>(definingOp)) {
        if (auto key = getStackId(value); succeeded(key)) {
            out.insert(*key);
            return;
        }
        if (mlir::isa<P4HIR::ReadOp>(definingOp)) return;
    }
    for (mlir::Value operand : definingOp->getOperands())
        collectVarsInIndex(operand, out);
}

// Collect variables used in indices, if conditions and transition_select args of a state.
// If conditions are included because a known condition selects the branch that runs.
llvm::DenseSet<StackId> StackNumbering::collectIndexVars(P4HIR::ParserStateOp state) {
    llvm::DenseSet<StackId> out;
    std::function<void(mlir::Block &)> visitBlock = [&](mlir::Block &block) {
        for (auto &op : block) {
            if (auto arrayElementRef = mlir::dyn_cast<P4HIR::ArrayElementRefOp>(&op)) {
                collectVarsInIndex(arrayElementRef.getIndex(), out);
            } else if (auto scopeOp = mlir::dyn_cast<P4HIR::ScopeOp>(&op)) {
                for (auto &scopeBlock : scopeOp.getRegion()) visitBlock(scopeBlock);
            } else if (auto ifOp = mlir::dyn_cast<P4HIR::IfOp>(&op)) {
                collectVarsInIndex(ifOp.getCondition(), out);
                for (auto *region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()})
                    for (auto &regionBlock : *region) visitBlock(regionBlock);
            }
        }
    };
    visitBlock(*state.getBlock());
    if (auto selectOp = mlir::dyn_cast<P4HIR::ParserTransitionSelectOp>(state.getNextTransition()))
        for (mlir::Value arg : selectOp.getArgs()) collectVarsInIndex(arg, out);
    for (StackId key : llvm::to_vector(out))
        if (llvm::any_of(stacks, [&](const StackFields &fields) {
                return key.overlaps(fields.nextIndexKey);
            }))
            out.erase(key);
    return out;
}

// Finds header stacks a state depends on: accessed with a non-constant index or
// whose nextIndex is read. Only header_stack_extract_next advances the stack.
// Returns failure if any stack identity can't be resolved to prevent incorrect unrolling.
mlir::FailureOr<llvm::SmallVector<StackAccess>> StackNumbering::computeStackAccesses(
    P4HIR::ParserStateOp state) {
    llvm::SmallVector<StackAccess> result;
    llvm::DenseSet<StackId> seen;
    llvm::DenseMap<StackId, unsigned> counts;
    bool unidentified = false;

    auto stackTypeOf = [](mlir::Value input) {
        return P4HIR::maybeUnref<P4HIR::HeaderStackType>(input.getType());
    };

    auto record = [&](mlir::Value input) -> std::optional<StackFields> {
        auto stackType = stackTypeOf(input);
        if (!stackType || stackType.getArraySize() == 0) return std::nullopt;
        auto key = getStackId(input);
        if (failed(key)) {
            unidentified = true;
            return std::nullopt;
        }
        if (seen.insert(*key).second) result.push_back({*key, stackType.getArraySize()});
        return registerStack(*key, stackType);
    };

    auto visitElementRef = [&](P4HIR::ArrayElementRefOp elementRef) {
        mlir::Value index = elementRef.getIndex();
        if (matchPattern(index, m_Constant())) return;

        auto dataRef = elementRef.getInput().getDefiningOp<P4HIR::StructFieldRefOp>();
        if (!dataRef) return;
        record(dataRef.getInput());
    };

    auto visitFieldAccess = [&](mlir::Value input, unsigned fieldIndex) {
        auto stackType = stackTypeOf(input);
        if (stackType && fieldIndex + 1 == stackType.getElements().size() &&
            succeeded(getStackId(input)))
            record(input);
    };

    std::function<void(mlir::Block &)> visitBlock = [&](mlir::Block &block) {
        for (auto &op : block) {
            if (auto elementRef = mlir::dyn_cast<P4HIR::ArrayElementRefOp>(&op))
                visitElementRef(elementRef);
            else if (auto extractNext = mlir::dyn_cast<P4HIR::HeaderStackExtractNextOp>(&op)) {
                if (auto fields = record(extractNext.getStack())) ++counts[fields->stackKey];
                for (auto &bodyBlock : extractNext.getBody()) visitBlock(bodyBlock);
            } else if (auto fieldRef = mlir::dyn_cast<P4HIR::StructFieldRefOp>(&op))
                visitFieldAccess(fieldRef.getInput(), fieldRef.getFieldIndex());
            else if (auto structExtract = mlir::dyn_cast<P4HIR::StructExtractOp>(&op))
                visitFieldAccess(structExtract.getInput(), structExtract.getFieldIndex());
            else if (auto scopeOp = mlir::dyn_cast<P4HIR::ScopeOp>(&op))
                for (auto &scopeBlock : scopeOp.getRegion())
                    visitBlock(scopeBlock);
        }
    };
    visitBlock(*state.getBlock());

    if (unidentified) {
        state.emitWarning()
            << "cannot determine identity of header stack accessed in state '"
            << state.getName() << "'; not unrolling this loop";
        return mlir::failure();
    }
    for (auto &access : result) access.count = counts.lookup(access.key);
    return result;
}

// Remember where data and nextIndex of a stack live. The header stack verifier
// fixes data as the first field and nextIndex as the last one.
StackFields StackNumbering::registerStack(StackId stackKey, P4HIR::HeaderStackType stackType) {
    auto existing = llvm::find_if(
        stacks, [&](const StackFields &fields) { return fields.stackKey == stackKey; });
    if (existing != stacks.end()) return *existing;
    auto elements = stackType.getElements();
    StackFields fields{stackKey, stackKey.child(0),
                       stackKey.child(static_cast<unsigned>(elements.size() - 1)),
                       elements.back().type, stackType.getArraySize()};
    stacks.push_back(fields);
    return fields;
}

StackId StackNumbering::getNextIndexKey(StackId stackKey) const {
    for (auto &fields : stacks)
        if (fields.stackKey == stackKey) return fields.nextIndexKey;
    return {};
}

mlir::FailureOr<StackId> StackNumbering::getNextIndexKey(
    P4HIR::HeaderStackExtractNextOp extractNext) {
    auto stackKey = getStackId(extractNext.getStack());
    if (failed(stackKey)) return mlir::failure();
    if (auto nextIndexKey = getNextIndexKey(*stackKey)) return nextIndexKey;
    return mlir::failure();
}

bool StackNumbering::isNextIndexValue(mlir::Value value) {
    auto key = getStackId(value);
    return succeeded(key) && llvm::any_of(stacks, [&](const StackFields &fields) {
               return fields.nextIndexKey == *key;
           });
}

// Header stack element written at an index that folds outside of the stack.
bool StackNumbering::isOutOfBounds(mlir::Operation *accessOp, const ValueMap &valueMap) {
    if (auto extractNext = mlir::dyn_cast<P4HIR::HeaderStackExtractNextOp>(accessOp)) {
        auto stackKey = getStackId(extractNext.getStack());
        if (failed(stackKey)) return false;
        auto *stackFields = llvm::find_if(
            stacks, [&](const StackFields &fields) { return fields.stackKey == *stackKey; });
        if (stackFields == stacks.end()) return false;
        auto it = valueMap.find(stackFields->nextIndexKey);
        auto nextIndex = it == valueMap.end() ? std::nullopt : P4HIR::getConstantInt(it->second);
        return nextIndex && nextIndex->getLimitedValue() >= stackFields->size;
    }
    auto elementRef = mlir::dyn_cast<P4HIR::ArrayElementRefOp>(accessOp);
    if (!elementRef) return false;
    auto dataKey = getStackId(elementRef.getInput());
    if (failed(dataKey)) return false;
    auto *stackFields = llvm::find_if(
        stacks, [&](const StackFields &fields) { return fields.dataKey == *dataKey; });
    if (stackFields == stacks.end()) return false;
    auto index = foldToConstInt(elementRef.getIndex(), valueMap);
    if (failed(index)) return false;
    return index->isNegative() || index->getLimitedValue() >= stackFields->size;
}

static std::optional<bool> setContains(mlir::Attribute setAttr, mlir::Attribute valueAttr) {
    if (mlir::isa<P4HIR::UniversalSetAttr>(setAttr)) return true;
    auto set = mlir::dyn_cast<P4HIR::SetAttr>(setAttr);
    if (set && set.getKind() == P4HIR::SetKind::Constant && set.getMembers().size() == 1) {
        auto memberBool = mlir::dyn_cast<P4HIR::BoolAttr>(set.getMembers()[0]);
        auto valueBool = mlir::dyn_cast<P4HIR::BoolAttr>(valueAttr);
        if (memberBool && valueBool) return memberBool.getValue() == valueBool.getValue();
    }
    auto valueInt = P4HIR::getConstantInt(valueAttr);
    if (!set || !valueInt) return std::nullopt;
    switch (set.getKind()) {
        case P4HIR::SetKind::Constant: {
            assert(set.getMembers().size() == 1 && "expected single-member constant set");
            auto memberInt = P4HIR::getConstantInt(set.getMembers()[0]);
            if (!memberInt) return std::nullopt;
            return *memberInt == *valueInt;
        }
        case P4HIR::SetKind::Range: {
            auto lowInt = P4HIR::getConstantInt(set.getMembers()[0]);
            auto highInt = P4HIR::getConstantInt(set.getMembers()[1]);
            if (!lowInt || !highInt) return std::nullopt;
            return llvm::APSInt::compareValues(*lowInt, *valueInt) <= 0 &&
                   llvm::APSInt::compareValues(*valueInt, *highInt) <= 0;
        }
        case P4HIR::SetKind::Mask: {
            auto keyInt = P4HIR::getConstantInt(set.getMembers()[0]);
            auto maskInt = P4HIR::getConstantInt(set.getMembers()[1]);
            if (!keyInt || !maskInt || keyInt->getBitWidth() != valueInt->getBitWidth() ||
                maskInt->getBitWidth() != valueInt->getBitWidth())
                return std::nullopt;
            llvm::APInt value = *valueInt, key = *keyInt, mask = *maskInt;
            return ((value ^ key) & mask).isZero();
        }
        default:
            return std::nullopt;
    }
}

SymbolicExecution::SymbolicExecution(P4HIR::ParserOp parser, StackNumbering &numbering,
                                     RelevantKeysProvider getRelevantKeys,
                                     LoopHeadProvider getLoopHead, unsigned maxIterations,
                                     unsigned limit,
                                     const llvm::DenseSet<P4HIR::ParserStateOp> &skipStates)
    : parser(parser),
      numbering(numbering),
      getRelevantKeys(getRelevantKeys),
      getLoopHead(getLoopHead),
      maxIterations(maxIterations),
      limit(limit),
      skipStates(skipStates) {}

// Tries to fold transitionSelects, returns all successors if it doesn't succeed.
llvm::SmallVector<P4HIR::ParserStateOp> SymbolicExecution::resolveSuccessors(
    P4HIR::ParserStateOp state, const ValueMap &valueMap) {
    auto *terminator = state.getNextTransition();
    auto selectOp = mlir::dyn_cast<P4HIR::ParserTransitionSelectOp>(terminator);
    if (!selectOp) return llvm::to_vector(state.getNextStates());

    llvm::SmallVector<mlir::TypedAttr> foldedArgs;
    for (mlir::Value arg : selectOp.getArgs()) {
        auto folded = numbering.foldToConstAttr(arg, valueMap);
        if (!folded) return llvm::to_vector(state.getNextStates());
        foldedArgs.push_back(folded);
    }

    for (auto selectCase : selectOp.selects()) {
        auto selectKeys = selectCase.getSelectKeys();
        if (selectKeys.size() != foldedArgs.size())
            return llvm::to_vector(state.getNextStates());

        bool matches = true;
        for (auto [key, arg] : llvm::zip_equal(selectKeys, foldedArgs)) {
            auto foldedKey = numbering.foldToConstAttr(key, ValueMap{});
            if (!foldedKey) return llvm::to_vector(state.getNextStates());
            auto contained = setContains(foldedKey, arg);
            if (!contained) return llvm::to_vector(state.getNextStates());
            if (!*contained) {
                matches = false;
                break;
            }
        }
        if (matches) {
            auto targetState =
                parser.lookupSymbol<P4HIR::ParserStateOp>(selectCase.getStateAttr());
            if (!targetState) break;
            return {targetState};
        }
    }
    return llvm::to_vector(state.getNextStates());
}

// Traverse through states calculating correct indices for each loop iteration.
SymbolicResult SymbolicExecution::run() {
    SymbolicResult result;

    auto startState = parser.getStartState();
    if (!startState) return result;

    // iteration counts the entries into the head of the loop containing state along the path.
    struct WorkItem {
        P4HIR::ParserStateOp state;
        ValueMap valueMap;
        bool generic = false;
        unsigned iteration = 0;
    };

    auto iterationOf = [&](P4HIR::ParserStateOp from, unsigned fromIteration,
                           P4HIR::ParserStateOp to) -> unsigned {
        auto loopHead = getLoopHead(to);
        if (!loopHead) return 0;
        unsigned current = from && getLoopHead(from) == loopHead ? fromIteration : 0;
        return to == loopHead ? current + 1 : current;
    };

    auto keyOf = [&](P4HIR::ParserStateOp state, const ValueMap &valueMap) {
        return SymbolicResult::makeVisitedKey(parser.getContext(), state,
                                              valueMap.restrictTo(getRelevantKeys(state)));
    };

    llvm::DenseMap<P4HIR::ParserStateOp, unsigned> callsCount;

    std::deque<WorkItem> worklist;
    worklist.push_back(
        {startState, numbering.initialValueMap(), false, iterationOf({}, 0, startState)});

    unsigned instanceCount = 0;

    while (!worklist.empty()) {
        auto [state, valueMap, generic, iteration] = std::move(worklist.front());
        worklist.pop_front();

        if (state.isTerminal()) continue;

        // Skipped loops leave stack positions unknown in every state they reach.
        if (generic || skipStates.contains(state)) {
            if (!result.genericStates.insert(state).second) continue;
            for (auto successor : state.getNextStates())
                worklist.push_back({successor, ValueMap(), true});
            continue;
        }

        VisitedKey key = keyOf(state, valueMap);
        if (result.visitedMap.contains(key)) continue;

        bool oob = false;
        ValueMap valueMapAfter = numbering.interpretState(
            state, valueMap, [&](mlir::Operation *accessOp, const ValueMap &accessValueMap) {
                if (!isConditionalInState(accessOp) &&
                    numbering.isOutOfBounds(accessOp, accessValueMap))
                    oob = true;
            });

        if (oob) {
            result.visitedMap.try_emplace(key, std::nullopt);
            result.outOfBoundIndex.try_emplace(key, result.outOfBoundStates.size());
            result.outOfBoundStates.push_back({state, 0, valueMap});
            continue;
        }

        if (iteration > maxIterations) {
            result = SymbolicResult();
            result.tooDeepLoop = getLoopHead(state);
            return result;
        }

        if (++instanceCount > limit) {
            parser.emitWarning()
                << "symbolic execution exceeded " << limit
                << " state instances; skipping unroll for parser '"
                << parser.getSymName() << "'";
            result.states.clear();
            result.visitedMap.clear();
            result.outOfBoundStates.clear();
            result.outOfBoundIndex.clear();
            return result;
        }

        unsigned &countRef = callsCount[state];
        result.visitedMap.try_emplace(key, countRef);
        unsigned callIndex = countRef++;

        result.states.push_back({state, callIndex, valueMap});
        LLVM_DEBUG(llvm::dbgs() << "  visit " << state.getSymName() << " idx=" << callIndex
                                << "\n");

        auto resolved = resolveSuccessors(state, valueMapAfter);
        valueMapAfter.clearSnapshots();
        llvm::DenseSet<P4HIR::ParserStateOp> resolvedSet(resolved.begin(), resolved.end());

        for (auto successor : state.getNextStates()) {
            if (!resolvedSet.contains(successor)) {
                result.states.back().prunedSuccessors.insert(successor);
                continue;
            }
            if (successor.isTerminal()) continue;
            result.states.back().successorKeys.push_back(keyOf(successor, valueMapAfter));
            worklist.push_back(
                {successor, valueMapAfter, false, iterationOf(state, iteration, successor)});
        }
    }

    LLVM_DEBUG(llvm::dbgs() << "  symbolic execution: " << result.states.size()
                            << " state instances, " << result.visitedMap.size()
                            << " visited keys\n");
    if (auto loopHead = findTooDeepLoop(result)) {
        result = SymbolicResult();
        result.tooDeepLoop = loopHead;
    }
    return result;
}

// Check for longest path to find possible too deep loop
P4HIR::ParserStateOp SymbolicExecution::findTooDeepLoop(const SymbolicResult &result) {
    using InstanceKey = std::pair<P4HIR::ParserStateOp, unsigned>;
    llvm::DenseMap<InstanceKey, unsigned> instanceIndex;
    for (auto [index, symbolicState] : llvm::enumerate(result.states))
        instanceIndex[{symbolicState.state, symbolicState.callIndex}] = index;

    auto successorsOf = [&](unsigned index) {
        llvm::SmallVector<unsigned> successors;
        auto loopHead = getLoopHead(result.states[index].state);
        if (!loopHead) return successors;
        for (auto &successorKey : result.states[index].successorKeys) {
            if (getLoopHead(successorKey.first) != loopHead) continue;
            auto visitedIt = result.visitedMap.find(successorKey);
            if (visitedIt == result.visitedMap.end() || !visitedIt->second) continue;
            successors.push_back(instanceIndex.lookup({successorKey.first, *visitedIt->second}));
        }
        return successors;
    };

    enum class Mark { None, Active, Done };
    llvm::SmallVector<Mark> marks(result.states.size(), Mark::None);
    llvm::SmallVector<unsigned> chain(result.states.size(), 0);
    for (unsigned root = 0; root < result.states.size(); ++root) {
        if (marks[root] != Mark::None) continue;
        llvm::SmallVector<unsigned> worklist{root};
        while (!worklist.empty()) {
            unsigned index = worklist.back();
            if (marks[index] == Mark::None) {
                marks[index] = Mark::Active;
                for (unsigned successor : successorsOf(index))
                    if (marks[successor] == Mark::None) worklist.push_back(successor);
                continue;
            }
            worklist.pop_back();
            if (marks[index] == Mark::Done) continue;
            marks[index] = Mark::Done;
            unsigned longest = 0;
            for (unsigned successor : successorsOf(index))
                if (marks[successor] == Mark::Done) longest = std::max(longest, chain[successor]);
            auto state = result.states[index].state;
            auto loopHead = getLoopHead(state);
            chain[index] = longest + (loopHead == state ? 1 : 0);
            if (chain[index] > maxIterations) return loopHead;
        }
    }
    return {};
}

}  // namespace P4::P4MLIR
