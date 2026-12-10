// SPDX-FileCopyrightText: 2026 The P4 Language Consortium
//
// SPDX-License-Identifier: Apache-2.0

#ifndef P4MLIR_TRANSFORMS_PARSER_SYMBOLIC_EXECUTION_H
#define P4MLIR_TRANSFORMS_PARSER_SYMBOLIC_EXECUTION_H

#include <optional>

#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Support/LogicalResult.h"
#include "p4mlir/Dialect/P4HIR/FieldPath.h"
#include "p4mlir/Dialect/P4HIR/P4HIR_Ops.h"

namespace P4::P4MLIR {

// A field of a variable: the variable's id and the field path within its type.
class StackId {
 public:
    StackId() = default;
    StackId(unsigned base, P4HIR::FieldPath path) : base(base), path(path) {}

    bool operator==(const StackId &rhs) const { return base == rhs.base && path == rhs.path; }
    bool operator!=(const StackId &rhs) const { return !(*this == rhs); }
    bool operator<(const StackId &rhs) const;
    bool overlaps(const StackId &rhs) const;
    StackId child(unsigned field) const { return StackId(base, path[field]); }
    unsigned getBase() const { return base; }

    mlir::Attribute asAttribute() const;
    explicit operator bool() const { return static_cast<bool>(path); }

 private:
    friend struct llvm::DenseMapInfo<StackId>;
    unsigned base = 0;
    P4HIR::FieldPath path;
};

}  // namespace P4::P4MLIR

namespace llvm {
template <>
struct DenseMapInfo<P4::P4MLIR::StackId> {
    static P4::P4MLIR::StackId getEmptyKey() {
        return P4::P4MLIR::StackId(DenseMapInfo<unsigned>::getEmptyKey(),
                                   DenseMapInfo<P4::P4MLIR::P4HIR::FieldPath>::getEmptyKey());
    }
    static P4::P4MLIR::StackId getTombstoneKey() {
        return P4::P4MLIR::StackId(DenseMapInfo<unsigned>::getTombstoneKey(),
                                   DenseMapInfo<P4::P4MLIR::P4HIR::FieldPath>::getTombstoneKey());
    }
    static unsigned getHashValue(const P4::P4MLIR::StackId &id) {
        return llvm::hash_combine(
            id.base, DenseMapInfo<P4::P4MLIR::P4HIR::FieldPath>::getHashValue(id.path));
    }
    static bool isEqual(const P4::P4MLIR::StackId &lhs, const P4::P4MLIR::StackId &rhs) {
        return lhs == rhs;
    }
};
}  // namespace llvm

namespace P4::P4MLIR {

struct StackAccess {
    StackId key;
    size_t size; // Size is stored for OOB checks
    unsigned count = 1;  // number of .next accesses to this stack
};

class ValueMap {
 public:
    using MapType = llvm::DenseMap<StackId, mlir::TypedAttr>;
    using iterator = MapType::iterator;
    using const_iterator = MapType::const_iterator;

    ValueMap() = default;

    ValueMap restrictTo(const llvm::DenseSet<StackId> &keep) const;
    ValueMap intersect(const ValueMap &other) const;
    mlir::ArrayAttr encode(mlir::MLIRContext *context) const;

    mlir::TypedAttr &operator[](StackId key) { return data[key]; }
    iterator find(StackId key) { return data.find(key); }
    const_iterator find(StackId key) const { return data.find(key); }
    void erase(StackId key) { data.erase(key); }
    void eraseOverlapping(StackId key);
    bool empty() const { return data.empty(); }
    auto insert(const std::pair<StackId, mlir::TypedAttr> &entry) { return data.insert(entry); }

    iterator begin() { return data.begin(); }
    iterator end() { return data.end(); }
    const_iterator begin() const { return data.begin(); }
    const_iterator end() const { return data.end(); }

    // Constant value of a read observed at its program point, null if unknown.
    void recordSnapshot(mlir::Value value, mlir::TypedAttr attribute) {
        snapshots[value] = attribute;
    }
    std::optional<mlir::TypedAttr> findSnapshot(mlir::Value value) const;
    const llvm::DenseMap<mlir::Value, mlir::TypedAttr> &getSnapshots() const { return snapshots; }
    void clearSnapshots() { snapshots.clear(); }

 private:
    MapType data;
    llvm::DenseMap<mlir::Value, mlir::TypedAttr> snapshots;
};

struct StackFields {
    StackId stackKey;
    StackId dataKey;
    StackId nextIndexKey;
    mlir::Type nextIndexType;
    size_t size;
};

class StackNumbering {
 public:
    unsigned forValue(mlir::Value base) {
        auto [it, inserted] = valueIds.try_emplace(base, nextId);
        if (inserted) {
            ++nextId;
            baseValues.push_back(base);
        }
        return it->second;
    }

    void copyNumbering(mlir::Value original, mlir::Value cloned);

    mlir::FailureOr<StackId> getStackId(mlir::Value value);

    mlir::TypedAttr foldToConstAttr(mlir::Value value, const ValueMap &valueMap);
    mlir::FailureOr<llvm::APSInt> foldToConstInt(mlir::Value value, const ValueMap &valueMap);

    ValueMap interpretState(P4HIR::ParserStateOp state, ValueMap valueMap,
                            llvm::function_ref<void(mlir::Operation *, const ValueMap &)> onAccess);
    ValueMap initialValueMap() const;
    void declareVariable(P4HIR::VariableOp variable, ValueMap &valueMap);
    void forgetStateLocals(P4HIR::ParserStateOp state, ValueMap &valueMap);

    void collectVarsInIndex(mlir::Value value, llvm::DenseSet<StackId> &out);
    llvm::DenseSet<StackId> collectIndexVars(P4HIR::ParserStateOp state);

    mlir::FailureOr<llvm::SmallVector<StackAccess>> computeStackAccesses(
        P4HIR::ParserStateOp state);

    StackId getNextIndexKey(StackId stackKey) const;
    mlir::FailureOr<StackId> getNextIndexKey(P4HIR::HeaderStackExtractNextOp extractNext);
    bool isNextIndexValue(mlir::Value value);
    bool isOutOfBounds(mlir::Operation *accessOp, const ValueMap &valueMap);

 private:
    StackFields registerStack(StackId stackKey, P4HIR::HeaderStackType stackType);

    llvm::DenseMap<mlir::Value, unsigned> valueIds;
    // Value numbered by each base id, the first one seen for clones sharing an id.
    llvm::SmallVector<mlir::Value> baseValues;
    unsigned nextId = 0;
    llvm::SmallVector<StackFields> stacks;
};

// True if op runs only on some executions of its parser state, e.g. inside a p4hir.if.
bool isConditionalInState(mlir::Operation *op);

using AccessMap = llvm::DenseMap<P4HIR::ParserStateOp, llvm::SmallVector<StackAccess>>;

using VisitedKey = std::pair<P4HIR::ParserStateOp, mlir::ArrayAttr>;

struct SymbolicState {
    P4HIR::ParserStateOp state;
    unsigned callIndex;
    ValueMap entryValueMap;
    P4HIR::ParserStateOp cloneOp;
    llvm::DenseSet<P4HIR::ParserStateOp> prunedSuccessors;
    llvm::SmallVector<VisitedKey> successorKeys;
};

struct SymbolicResult {
    llvm::SmallVector<SymbolicState> states;
    llvm::DenseMap<VisitedKey, std::optional<unsigned>> visitedMap;
    llvm::SmallVector<SymbolicState> outOfBoundStates;
    llvm::DenseMap<VisitedKey, unsigned> outOfBoundIndex;
    // States entered from a loop that is not unrolled; their original op stays generic.
    llvm::DenseSet<P4HIR::ParserStateOp> genericStates;
    // Head of a loop that needs more than the maximum number of iterations; the run was aborted.
    P4HIR::ParserStateOp tooDeepLoop;

    static VisitedKey makeVisitedKey(mlir::MLIRContext *context, P4HIR::ParserStateOp state,
                                     const ValueMap &valueMap);
};

using RelevantKeysProvider =
    llvm::function_ref<const llvm::DenseSet<StackId> &(P4HIR::ParserStateOp)>;
// Head of the unrolled loop containing a state, null if the state is in none.
using LoopHeadProvider = llvm::function_ref<P4HIR::ParserStateOp(P4HIR::ParserStateOp)>;

class SymbolicExecution {
 public:
    SymbolicExecution(P4HIR::ParserOp parser, StackNumbering &numbering,
                      RelevantKeysProvider getRelevantKeys, LoopHeadProvider getLoopHead,
                      unsigned maxIterations, unsigned limit,
                      const llvm::DenseSet<P4HIR::ParserStateOp> &skipStates = {});
    SymbolicResult run();

 private:
    llvm::SmallVector<P4HIR::ParserStateOp> resolveSuccessors(
        P4HIR::ParserStateOp state, const ValueMap &valueMap);
    P4HIR::ParserStateOp findTooDeepLoop(const SymbolicResult &result);

    P4HIR::ParserOp parser;
    StackNumbering &numbering;
    RelevantKeysProvider getRelevantKeys;
    LoopHeadProvider getLoopHead;
    unsigned maxIterations;
    unsigned limit;
    llvm::DenseSet<P4HIR::ParserStateOp> skipStates;
};

}  // namespace P4::P4MLIR

#endif  // P4MLIR_TRANSFORMS_PARSER_SYMBOLIC_EXECUTION_H
