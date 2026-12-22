//===- HexagonSimpleExtendVAPass.cpp - Simple extendVA --------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
//
//===----------------------------------------------------------------------===//
//
// HexagonSimpleExtendVAPass: replaces large buffers with fd-backed mappings.
// Runs post-bufferization after the regular linalg-to-scf lowering.
//
// For each function argument whose byte size >= chunkBytes:
//
//   1. Replace the arg type with an i32 fd.
//   2. At function entry insert:
//        %mapped = hexagonmem.map_pa_to_va(slotIndex_i32, fd) : memref<shape>
//        %va     = memref.cast %mapped → original strided type
//      and replace all uses of the original arg with %va.
//   3. Walk all func.call ops and update call operands that correspond to
//      replaced args: pass the i32 fd instead of the memref.
//   4. For each private callee that now receives an i32 arg (because its
//      caller was updated), apply the same map_pa_to_va insertion at its entry.
//
// No trailing fds memref is appended.
//===----------------------------------------------------------------------===//

#include "hexagon/Dialect/HexagonMem/IR/HexagonMemDialect.h"
#include "hexagon/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

#include "llvm/Support/Debug.h"

#include <functional>

#define DEBUG_TYPE "hexagon-simple-extend-va"

using namespace mlir;

#define GEN_PASS_DEF_HEXAGONSIMPLEEXTENDVA
namespace mlir {
namespace hexagon {
#include "hexagon/Transforms/Passes.h.inc"
} // namespace hexagon
} // namespace mlir

namespace {

// ---- helpers ----------------------------------------------------------------

static std::optional<int64_t> staticByteSize(Type type) {
  auto mt = dyn_cast<MemRefType>(type);
  if (!mt || !mt.hasStaticShape())
    return std::nullopt;
  auto elemType = mt.getElementType();
  if (!elemType.isIntOrFloat())
    return std::nullopt;
  unsigned bw = elemType.getIntOrFloatBitWidth();
  if (bw == 0)
    return std::nullopt;
  return mt.getNumElements() * ((bw + 7) / 8);
}

// Rewire the trace-chain's first op (the subview/cast/etc. that consumed
// `origin`) to read from the mapped VA `va` instead. `va` has type `flatType`;
// if the op originally consumed a different type, a memref.cast is inserted to
// match. For an i32 former-arg, `origin` is now i32, so the original memref
// type is recovered from argOrigTypes (parallel to argIndices).
//
// Runs per operand — including dedup hits — because aliased operands sharing
// one origin each have their OWN firstInChain that must be repointed, otherwise
// the origin keeps live uses and cannot be erased.
static void rewireFirstUse(OpBuilder &b, Operation *firstInChain, Value origin,
                           Value va, MemRefType flatType, Location loc,
                           ArrayRef<unsigned> argIndices,
                           ArrayRef<MemRefType> argOrigTypes) {
  if (!firstInChain)
    return;
  Type targetType = origin.getType();
  if (auto ba = dyn_cast<BlockArgument>(origin)) {
    for (auto [k, idx] : llvm::enumerate(argIndices))
      if (idx == ba.getArgNumber()) {
        targetType = argOrigTypes[k];
        break;
      }
  }
  Value rewired = va;
  if (targetType != flatType) {
    b.setInsertionPoint(firstInChain);
    rewired = memref::CastOp::create(b, loc, targetType, va).getResult();
  }
  firstInChain->replaceUsesOfWith(origin, rewired);
}

// Trace `v` back through casts/shape ops to the defining op's result.
// Also returns the first op in the chain — the earliest op that uses the
// origin's result — which is the correct insertion point for map_pa_to_va.
// (nullptr if `v` is already the origin.)
static std::pair<Value, Operation *> traceToOrigin(Value v) {
  Operation *firstInChain = nullptr;
  while (true) {
    Operation *defOp = v.getDefiningOp();
    if (!defOp) {
      break; // BlockArgument
    }
    if (isa<memref::CastOp, memref::SubViewOp, memref::CollapseShapeOp,
            memref::ExpandShapeOp>(defOp)) {
      LLVM_DEBUG(llvm::dbgs()
                 << "traceToOrigin: hop through " << defOp->getName() << "\n");
      firstInChain = defOp;
      // Use the untyped operand accessor: the source may already have been
      // rewritten to an i32 fd by Step 1 (rewiring happens later), so the
      // typed getSource() would assert. Operand #0 is the source memref for
      // all of these ops.
      v = defOp->getOperand(0);
      continue;
    }
    LLVM_DEBUG(llvm::dbgs() << "traceToOrigin: stop at unhandled op "
                            << defOp->getName() << "\n");
    break;
  }
  return {v, firstInChain};
}

template <typename Destination, typename Source>
static void appendUnique(Destination &destination, const Source &source) {
  for (auto value : source)
    if (!llvm::is_contained(destination, value))
      destination.push_back(value);
}

// ---- pass -------------------------------------------------------------------

} // namespace

struct HexagonSimpleExtendVAPass
    : public mlir::hexagon::impl::HexagonSimpleExtendVABase<
          HexagonSimpleExtendVAPass> {
  using Base::Base;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<func::FuncDialect, memref::MemRefDialect,
                    arith::ArithDialect, hexagonmem::HexagonMemDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto i32Ty = IntegerType::get(module.getContext(), 32);

    // Find the entry (public, non-external, non-dealloc_helper) function.
    func::FuncOp entryFunc;
    for (auto f : module.getOps<func::FuncOp>())
      if (!f.isExternal() && !f.isPrivate() &&
          !f.getName().contains("dealloc_helper")) {
        if (!entryFunc)
          entryFunc = f;
        else {
          entryFunc.emitError("Found more than one top level function");
          signalPassFailure();
        }
      }
    if (!entryFunc)
      return;

    Block &entry = entryFunc.getBody().front();
    OpBuilder b(module.getContext());

    // -----------------------------------------------------------------------
    // Step 1: Replace each large memref arg of the ENTRY function with an i32
    // fd. No map_pa_to_va is inserted here — Phase B inserts one per call site.
    // -----------------------------------------------------------------------
    SmallVector<unsigned> chunkedArgIndices;
    SmallVector<MemRefType> chunkedArgOrigTypes;
    for (auto [i, arg] : llvm::enumerate(entry.getArguments())) {
      if (!isa<MemRefType>(arg.getType())) {
        LLVM_DEBUG(llvm::dbgs()
                   << "step1: arg #" << i << " is not a memref, skipping\n");
        continue;
      }
      auto bytes = staticByteSize(arg.getType());
      if (!bytes) {
        entryFunc.emitError("simpleExtendVA Step 1: cannot compute byte size "
                            "for memref arg ")
            << i << " of @" << entryFunc.getName();
        signalPassFailure();
        return;
      }
      if (*bytes >= chunkBytes) {
        chunkedArgOrigTypes.push_back(cast<MemRefType>(arg.getType()));
        chunkedArgIndices.push_back((unsigned)i);
      }
    }

    // Change arg types to i32 and update the function signature.
    if (!chunkedArgIndices.empty()) {
      SmallVector<Type> newArgTypes(entryFunc.getArgumentTypes().begin(),
                                    entryFunc.getArgumentTypes().end());
      for (unsigned idx : chunkedArgIndices)
        newArgTypes[idx] = i32Ty;
      entryFunc.setType(FunctionType::get(module.getContext(), newArgTypes,
                                          entryFunc.getResultTypes()));
      for (unsigned idx : chunkedArgIndices)
        entry.getArgument(idx).setType(i32Ty);
    }

    // Resolve a private function result to the argument(s) it may alias. This
    // lets the caller keep a VA mapping alive when an outlined function
    // returns one of its output arguments through an scf loop.
    using ArgAliases = SmallVector<unsigned, 4>;
    using ReturnAliases = SmallVector<ArgAliases, 4>;
    DenseMap<Operation *, ReturnAliases> returnAliasesCache;
    DenseSet<Operation *> returnAliasesInProgress;

    // Compute which formal memref arguments can supply a value returned from a
    // private callee. Multiple aliases are preserved because control flow can
    // merge different possible backing buffers; `visiting` breaks cycles.
    std::function<ArgAliases(Value, func::FuncOp, DenseSet<Value> &)>
        resolveCalleeAliases;
    std::function<const ReturnAliases &(func::FuncOp)> getReturnAliases;

    resolveCalleeAliases = [&](Value value, func::FuncOp function,
                               DenseSet<Value> &visiting) -> ArgAliases {
      ArgAliases aliases;
      if (!value || !isa<MemRefType>(value.getType()) ||
          !visiting.insert(value).second)
        return aliases;

      auto finish = [&]() {
        visiting.erase(value);
        return aliases;
      };
      auto add = [&](Value source) {
        appendUnique(aliases, resolveCalleeAliases(source, function, visiting));
      };

      // Function arguments are direct aliases. Loop-carried block arguments
      // inherit aliases from both the initial values and yielded values.
      if (auto blockArg = dyn_cast<BlockArgument>(value)) {
        Block *owner = blockArg.getOwner();
        if (owner == &function.getBody().front()) {
          aliases.push_back(blockArg.getArgNumber());
          return finish();
        }

        if (auto forOp =
                dyn_cast<scf::ForOp>(owner->getParent()->getParentOp())) {
          if (owner == forOp.getBody()) {
            unsigned index = blockArg.getArgNumber();
            unsigned firstIterArg =
                forOp.getBody()->getNumArguments() - forOp.getInitArgs().size();
            if (index >= firstIterArg) {
              index -= firstIterArg;
              if (index < forOp.getInitArgs().size()) {
                add(forOp.getInitArgs()[index]);
                if (auto yield = dyn_cast<scf::YieldOp>(
                        forOp.getBody()->getTerminator()))
                  add(yield.getOperand(index));
              }
            }
          }
        }
        return finish();
      }

      // Follow views, control-flow results, and nested private-call returns to
      // find the formal arguments that may back this SSA value.
      Operation *definingOp = value.getDefiningOp();
      // Cast.
      if (auto castOp = dyn_cast<memref::CastOp>(definingOp)) {
        add(castOp.getSource());
        // Subview.
      } else if (auto subviewOp = dyn_cast<memref::SubViewOp>(definingOp)) {
        add(subviewOp.getSource());
        // Collapse shape.
      } else if (auto collapseOp =
                     dyn_cast<memref::CollapseShapeOp>(definingOp)) {
        add(collapseOp.getSrc());
        // Expand shape.
      } else if (auto expandOp = dyn_cast<memref::ExpandShapeOp>(definingOp)) {
        add(expandOp.getSrc());
        // Reinterpret cast.
      } else if (auto reinterpretOp =
                     dyn_cast<memref::ReinterpretCastOp>(definingOp)) {
        add(reinterpretOp.getSource());
        // SCF loop result.
      } else if (auto forOp = dyn_cast<scf::ForOp>(definingOp)) {
        unsigned resultIndex = cast<OpResult>(value).getResultNumber();
        if (resultIndex < forOp.getInitArgs().size())
          add(forOp.getInitArgs()[resultIndex]);
        if (auto yield =
                dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator()))
          if (resultIndex < yield.getNumOperands())
            add(yield.getOperand(resultIndex));
        // SCF if result.
      } else if (auto ifOp = dyn_cast<scf::IfOp>(definingOp)) {
        unsigned resultIndex = cast<OpResult>(value).getResultNumber();
        for (Region *region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
          if (region->empty())
            continue;
          if (auto yield =
                  dyn_cast<scf::YieldOp>(region->front().getTerminator()))
            if (resultIndex < yield.getNumOperands())
              add(yield.getOperand(resultIndex));
        }
        // Private call result.
      } else if (auto call = dyn_cast<func::CallOp>(definingOp)) {
        auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
        if (callee && callee.isPrivate()) {
          const ReturnAliases &calleeAliases = getReturnAliases(callee);
          unsigned resultIndex = cast<OpResult>(value).getResultNumber();
          if (resultIndex < calleeAliases.size())
            for (unsigned argIndex : calleeAliases[resultIndex])
              if (argIndex < call.getNumOperands())
                add(call.getOperand(argIndex));
        }
      }
      return finish();
    };

    // Summarize each private function result as formal argument indices.
    // Cache summaries and break recursive call graphs while building them.
    getReturnAliases = [&](func::FuncOp function) -> const ReturnAliases & {
      Operation *key = function.getOperation();
      auto cached = returnAliasesCache.find(key);
      if (cached != returnAliasesCache.end())
        return cached->second;

      ReturnAliases empty(function.getNumResults());
      auto [it, inserted] = returnAliasesCache.try_emplace(key, empty);
      if (!inserted)
        return it->second;
      if (!returnAliasesInProgress.insert(key).second)
        return it->second;

      ReturnAliases *aliases = &it->second;
      function.walk([&](func::ReturnOp ret) {
        for (auto [index, operand] : llvm::enumerate(ret.getOperands())) {
          if (index >= aliases->size())
            break;
          DenseSet<Value> visiting;
          appendUnique((*aliases)[index],
                       resolveCalleeAliases(operand, function, visiting));
        }
      });
      returnAliasesInProgress.erase(key);
      return it->second;
    };

    // Resolve an entry-function value to every physical buffer it may denote.
    // This feeds liveness analysis and lets Phase B reject ambiguous mappings.
    using Origins = SmallVector<Value, 2>;
    std::function<Origins(Value, DenseSet<Value> &)> resolveEntryOrigins;
    resolveEntryOrigins = [&](Value value,
                              DenseSet<Value> &visiting) -> Origins {
      Origins origins;
      if (!value || !visiting.insert(value).second)
        return origins;

      auto finish = [&]() {
        visiting.erase(value);
        return origins;
      };
      auto add = [&](Value source) {
        appendUnique(origins, resolveEntryOrigins(source, visiting));
      };

      // Only large entry arguments are valid external origins. Loop-carried
      // values are resolved through their initial values and loop yields.
      if (auto blockArg = dyn_cast<BlockArgument>(value)) {
        Block *owner = blockArg.getOwner();
        if (owner == &entry) {
          if (llvm::is_contained(chunkedArgIndices, blockArg.getArgNumber()))
            origins.push_back(blockArg);
          return finish();
        }
        if (auto forOp =
                dyn_cast<scf::ForOp>(owner->getParent()->getParentOp())) {
          if (owner == forOp.getBody()) {
            unsigned index = blockArg.getArgNumber();
            unsigned firstIterArg =
                forOp.getBody()->getNumArguments() - forOp.getInitArgs().size();
            if (index >= firstIterArg) {
              index -= firstIterArg;
              if (index < forOp.getInitArgs().size()) {
                add(forOp.getInitArgs()[index]);
                if (auto yield = dyn_cast<scf::YieldOp>(
                        forOp.getBody()->getTerminator()))
                  add(yield.getOperand(index));
              }
            }
          }
        }
        return finish();
      }

      // Peel views and follow control-flow results or private-call returns to
      // their origins.
      Operation *definingOp = value.getDefiningOp();
      // Cast.
      if (auto castOp = dyn_cast<memref::CastOp>(definingOp)) {
        // Step 1 may have changed an entry argument to i32 before this walk.
        add(castOp->getOperand(0));
        // Subview.
      } else if (auto subviewOp = dyn_cast<memref::SubViewOp>(definingOp)) {
        add(subviewOp->getOperand(0));
        // Collapse shape.
      } else if (auto collapseOp =
                     dyn_cast<memref::CollapseShapeOp>(definingOp)) {
        add(collapseOp->getOperand(0));
        // Expand shape.
      } else if (auto expandOp = dyn_cast<memref::ExpandShapeOp>(definingOp)) {
        add(expandOp->getOperand(0));
        // Reinterpret cast.
      } else if (auto reinterpretOp =
                     dyn_cast<memref::ReinterpretCastOp>(definingOp)) {
        add(reinterpretOp->getOperand(0));
        // SCF loop result.
      } else if (auto forOp = dyn_cast<scf::ForOp>(definingOp)) {
        unsigned resultIndex = cast<OpResult>(value).getResultNumber();
        if (resultIndex < forOp.getInitArgs().size())
          add(forOp.getInitArgs()[resultIndex]);
        if (auto yield =
                dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator()))
          if (resultIndex < yield.getNumOperands())
            add(yield.getOperand(resultIndex));
        // SCF if result.
      } else if (auto ifOp = dyn_cast<scf::IfOp>(definingOp)) {
        unsigned resultIndex = cast<OpResult>(value).getResultNumber();
        for (Region *region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
          if (region->empty())
            continue;
          if (auto yield =
                  dyn_cast<scf::YieldOp>(region->front().getTerminator()))
            if (resultIndex < yield.getNumOperands())
              add(yield.getOperand(resultIndex));
        }
        // Private call result.
      } else if (auto call = dyn_cast<func::CallOp>(definingOp)) {
        auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
        if (callee && callee.isPrivate()) {
          const ReturnAliases &calleeAliases = getReturnAliases(callee);
          unsigned resultIndex = cast<OpResult>(value).getResultNumber();
          if (resultIndex < calleeAliases.size())
            for (unsigned argIndex : calleeAliases[resultIndex])
              if (argIndex < call.getNumOperands())
                add(call.getOperand(argIndex));
        }
      }
      return finish();
    };

    SmallVector<Operation *> entryOperations;
    DenseMap<Operation *, unsigned> entryOperationIndex;
    entryFunc.walk<WalkOrder::PreOrder>([&](Operation *op) {
      entryOperationIndex[op] = entryOperations.size();
      entryOperations.push_back(op);
    });

    DenseMap<Value, unsigned> lastUse;
    for (Operation *op : entryOperations) {
      unsigned index = entryOperationIndex[op];
      for (Value operand : op->getOperands()) {
        DenseSet<Value> visiting;
        for (Value origin : resolveEntryOrigins(operand, visiting))
          lastUse[origin] = std::max(lastUse.lookup(origin), index);
      }
    }

    // -----------------------------------------------------------------------
    // Step 2 — Phase B: map each large physical buffer at its call sites.
    // VMEM slots are assigned to physical buffers, not call operands. A slot
    // is reused only after the backing buffer's last entry-function use, so
    // call results that alias output operands remain valid across calls.
    // -----------------------------------------------------------------------
    DenseMap<Value, unsigned> originToSlot;
    SmallVector<Value> slotOwners(16);
    func::FuncOp releaseSlotFunc;
    // Before each call, release mappings whose buffers are dead at that point.
    // The generated release call makes those slots safe to reuse.
    auto releaseInactiveSlots = [&](unsigned callIndex, Operation *before) {
      for (unsigned slot = 0; slot < slotOwners.size(); ++slot) {
        Value owner = slotOwners[slot];
        if (!owner || lastUse.lookup(owner) >= callIndex)
          continue;
        if (!releaseSlotFunc) {
          releaseSlotFunc =
              module.lookupSymbol<func::FuncOp>("releaseSlot_dsp");
          if (!releaseSlotFunc) {
            OpBuilder moduleBuilder(module.getContext());
            Block *moduleBody = module.getBody();
            moduleBuilder.setInsertionPoint(moduleBody,
                                            std::prev(moduleBody->end()));
            releaseSlotFunc = func::FuncOp::create(
                moduleBuilder, module.getLoc(), "releaseSlot_dsp",
                FunctionType::get(module.getContext(), {i32Ty}, {}));
            releaseSlotFunc.setPrivate();
          }
        }
        OpBuilder releaseBuilder(module.getContext());
        releaseBuilder.setInsertionPoint(before);
        Value slotValue = arith::ConstantIntOp::create(
            releaseBuilder, before->getLoc(), i32Ty, slot);
        func::CallOp::create(releaseBuilder, before->getLoc(), releaseSlotFunc,
                             ValueRange{slotValue});
        originToSlot.erase(owner);
        slotOwners[slot] = Value();
      }
    };

    // Keep one stable slot for each live buffer, reusing an existing mapping
    // when possible and rejecting more than 16 simultaneous live buffers.
    auto getSlot = [&](Value origin,
                       Operation *call) -> std::optional<unsigned> {
      auto active = originToSlot.find(origin);
      if (active != originToSlot.end())
        return active->second;
      for (unsigned slot = 0; slot < slotOwners.size(); ++slot) {
        if (!slotOwners[slot]) {
          originToSlot[origin] = slot;
          slotOwners[slot] = origin;
          return slot;
        }
      }
      call->emitError("simpleExtendVA: more than 16 large buffers are live "
                      "at call to '")
          << cast<func::CallOp>(call).getCallee()
          << "; VMEM slot assignment cannot preserve their lifetimes";
      signalPassFailure();
      return std::nullopt;
    };

    // Occurrence counter per callee, incremented in walk (pre-order) order so
    // it matches the order calls are visited below.
    DenseMap<StringRef, int> calleeOccurrence;
    auto walkResult = entryFunc.walk([&](func::CallOp call) -> WalkResult {
      auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
      if (!callee || !callee.isPrivate()) {
        LLVM_DEBUG(llvm::dbgs() << "phaseB: callee '" << call.getCallee()
                                << "' is missing or not private, skipping\n");
        return WalkResult::advance();
      }

      // Occurrence index of this call among calls to the same callee (0-based).
      int callOccurrence = calleeOccurrence[call.getCallee()]++;

      unsigned callIndex = entryOperationIndex.lookup(call.getOperation());
      releaseInactiveSlots(callIndex, call);
      b.setInsertionPoint(call);
      Location callLoc = call->getLoc();

      // Dedup: the same physical buffer gets one VA in this call.
      DenseMap<Value, Value> originToVaThisCall;

      for (OpOperand &operand : call->getOpOperands()) {
        // Accept memref operands, and i32 operands that are a large arg's fd
        // (whole large arg passed directly to the call — Step 1 already turned
        // the operand into i32). Everything else (index, small memrefs) skips.
        bool isI32ArgOperand = false;
        if (auto ba = dyn_cast<BlockArgument>(operand.get()))
          isI32ArgOperand =
              ba.getType().isInteger(32) &&
              llvm::is_contained(chunkedArgIndices, ba.getArgNumber());
        if (!isa<MemRefType>(operand.get().getType()) && !isI32ArgOperand) {
          LLVM_DEBUG(llvm::dbgs()
                     << "phaseB: operand is not a memref, skipping\n");
          continue;
        }

        auto [origin, firstInChain] = traceToOrigin(operand.get());

        // The insertion point for map_pa_to_va is before the first op in the
        // cast/shape chain (if any), otherwise before the call itself.
        Operation *insertBefore = firstInChain ? firstInChain : call;

        // If the chain was already rewired by a prior operand sharing this same
        // chain op (a shared cast/subview feeding multiple call operands),
        // traceToOrigin now lands on the map_pa_to_va we already created. The
        // chain already reads from it, so there is nothing more to do here.
        if (origin.getDefiningOp<hexagonmem::MapPAToVAOp>()) {
          LLVM_DEBUG(llvm::dbgs() << "phaseB: origin already mapped (shared "
                                     "chain), reusing VA\n");
          continue;
        }

        DenseSet<Value> visiting;
        Origins origins = resolveEntryOrigins(origin, visiting);
        // The pass owns only buffers it can resolve to a tracked entry argument
        // or allocation. Other unresolved values are skipped; unexpected
        // unresolved IR is rejected below.
        if (origins.empty()) {
          if (isa<BlockArgument>(origin) ||
              origin.getDefiningOp<memref::AllocOp>() ||
              origin.getDefiningOp<memref::GetGlobalOp>() ||
              origin.getDefiningOp<func::CallOp>()) {
            if (origin.getDefiningOp<memref::GetGlobalOp>())
              LLVM_DEBUG(llvm::dbgs() << "phaseB: origin is a module-level "
                                         "global constant, skipping\n");
            if (origin.getDefiningOp<func::CallOp>())
              LLVM_DEBUG(llvm::dbgs() << "phaseB: origin is a private callee "
                                         "return value, skipping\n");
            continue;
          }
          call.emitError("simpleExtendVA Step 2: could not resolve the "
                         "physical origin for memref operand #")
              << operand.getOperandNumber() << " of call to '"
              << call.getCallee() << "' (occurrence #" << callOccurrence
              << " in @" << entryFunc.getName() << "). "
              << "traceToOrigin landed on: " << origin;
          signalPassFailure();
          return WalkResult::interrupt();
        }
        if (origins.size() != 1) {
          call.emitError("simpleExtendVA Step 2: memref operand #")
              << operand.getOperandNumber() << " of call to '"
              << call.getCallee()
              << "' may alias multiple physical buffers; refusing to choose "
                 "an arbitrary VMEM slot";
          signalPassFailure();
          return WalkResult::interrupt();
        }
        Value backing = origins.front();

        // The backing buffer is always an i32 entry arg converted by Step 1;
        // the arg value itself is the fd.
        auto backingArg = cast<BlockArgument>(backing);
        Value fd = backingArg;

        // Determine the flat memref type for map_pa_to_va.
        MemRefType flatType;
        {
          // Recover the original type from chunkedArgOrigTypes.
          auto argNum = backingArg.getArgNumber();
          MemRefType origType;
          for (auto [k, idx] : llvm::enumerate(chunkedArgIndices))
            if (idx == argNum) {
              origType = chunkedArgOrigTypes[k];
              break;
            }
          flatType =
              MemRefType::get(origType.getShape(), origType.getElementType());
        }
        // The type the call expects for this operand. For a chain operand it is
        // the subview/cast result type; for a whole i32-arg operand there is no
        // memref type yet, so use the callee's declared param type.
        MemRefType operandMemType;
        if (auto mt = dyn_cast<MemRefType>(operand.get().getType()))
          operandMemType = mt;
        else
          operandMemType = cast<MemRefType>(
              callee.getArgumentTypes()[operand.getOperandNumber()]);

        // Dedup: same fd source → same VA within this call.
        Value va;
        auto vaIt = originToVaThisCall.find(backing);
        if (vaIt != originToVaThisCall.end()) {
          va = vaIt->second;
        } else {
          auto slot = getSlot(backing, call.getOperation());
          if (!slot)
            return WalkResult::interrupt();
          b.setInsertionPoint(insertBefore);
          Value slotValue =
              arith::ConstantIntOp::create(b, callLoc, i32Ty, *slot);
          va = hexagonmem::MapPAToVAOp::create(b, callLoc, flatType, slotValue,
                                               fd);
          originToVaThisCall[backing] = va;
        }

        // Rewire this operand's trace-chain source to read from the mapped VA.
        rewireFirstUse(b, firstInChain, origin, va, flatType, callLoc,
                       chunkedArgIndices, chunkedArgOrigTypes);

        // Only rewrite the call operand directly when there was NO chain
        // (buffer passed whole to the call). If firstInChain is set, we already
        // rewired the chain's source (e.g. the subview) to read from va above,
        // so the subview/cast feeds the call correctly — casting va to the
        // post-subview operand type here would be illegal and would bypass the
        // subview.
        if (!firstInChain) {
          Value finalVa = va;
          if (operandMemType != flatType)
            finalVa = memref::CastOp::create(b, callLoc, operandMemType, va)
                          .getResult();
          operand.set(finalVa);
        }
      }
      return WalkResult::advance();
    });
    if (walkResult.wasInterrupted())
      return;

    // -----------------------------------------------------------------------
    // Step 3: catch-all for large i32 args that still have uses not handled by
    // Phase B (e.g. a large arg consumed directly by memref.load, not through a
    // call). Map each such arg once on the reserved slot 14 at function entry
    // and rewire all remaining uses. Assumes these special cases are not live
    // simultaneously with each other (they all share slot 14).
    // -----------------------------------------------------------------------
    for (auto [k, idx] : llvm::enumerate(chunkedArgIndices)) {
      BlockArgument fdArg = entry.getArgument(idx); // now i32

      // Only fire when the arg still has a use that is NOT a map_pa_to_va.
      // Phase B legitimately leaves the fd consumed by the map(s) it created;
      // those are not leftovers. A remaining non-map use (e.g. memref.load on
      // the raw arg) means Phase B did not handle it.
      bool hasLeftoverUse = false;
      for (Operation *user : fdArg.getUsers())
        if (!isa<hexagonmem::MapPAToVAOp>(user)) {
          hasLeftoverUse = true;
          break;
        }
      if (!hasLeftoverUse)
        continue; // fully handled by Phase B already

      MemRefType origType = chunkedArgOrigTypes[k];
      MemRefType flatType =
          MemRefType::get(origType.getShape(), origType.getElementType());

      b.setInsertionPointToStart(&entry);
      Location loc = entryFunc.getLoc();
      Value slot = arith::ConstantIntOp::create(b, loc, i32Ty, /*slot=*/14);
      Value mapped =
          hexagonmem::MapPAToVAOp::create(b, loc, flatType, slot, fdArg);
      Value va = mapped;
      if (origType != flatType)
        va = memref::CastOp::create(b, loc, origType, mapped).getResult();

      // Rewire remaining non-map uses of the i32 arg to the mapped VA. Exclude
      // the map op we just created (and any pre-existing map_pa_to_va), which
      // legitimately consume the raw i32 fd.
      fdArg.replaceUsesWithIf(va, [&](OpOperand &use) {
        return !isa<hexagonmem::MapPAToVAOp>(use.getOwner());
      });
      LLVM_DEBUG(llvm::dbgs() << "step3: mapped leftover arg #" << idx
                              << " on slot 14 and rewired remaining uses\n");
    }

    // -----------------------------------------------------------------------
    // Step 4: release every slot still holding a VA window at function exit.
    // Phase B's releaseInactiveSlots only runs *before* each call, so the slots
    // used by the final call(s) are never released — their VA windows stay
    // reserved until process teardown. Emit one releaseAllSlots_dsp() call
    // before each return so the DSP VA is handed back when @main finishes.
    // -----------------------------------------------------------------------
    {
      func::FuncOp releaseAllFunc =
          module.lookupSymbol<func::FuncOp>("releaseAllSlots_dsp");
      if (!releaseAllFunc) {
        OpBuilder moduleBuilder(module.getContext());
        Block *moduleBody = module.getBody();
        moduleBuilder.setInsertionPoint(moduleBody,
                                        std::prev(moduleBody->end()));
        releaseAllFunc = func::FuncOp::create(
            moduleBuilder, module.getLoc(), "releaseAllSlots_dsp",
            FunctionType::get(module.getContext(), {}, {}));
        releaseAllFunc.setPrivate();
      }
      entryFunc.walk([&](func::ReturnOp ret) {
        OpBuilder retBuilder(ret);
        func::CallOp::create(retBuilder, ret.getLoc(), releaseAllFunc,
                             ValueRange{});
      });
      LLVM_DEBUG(
          llvm::dbgs()
          << "step4: inserted releaseAllSlots_dsp() before return(s) in @"
          << entryFunc.getName() << "\n");
    }
  }
};

namespace mlir {
namespace hexagon {

std::unique_ptr<Pass> createHexagonSimpleExtendVAPass(int64_t chunkBytesVal) {
  HexagonSimpleExtendVAOptions opts;
  opts.chunkBytes = chunkBytesVal;
  return std::make_unique<HexagonSimpleExtendVAPass>(opts);
}

std::unique_ptr<Pass> createHexagonSimpleExtendVAPass() {
  return std::make_unique<HexagonSimpleExtendVAPass>();
}

} // namespace hexagon
} // namespace mlir
