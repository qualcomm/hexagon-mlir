//===-- PrepareHexKLPrepackedInputsPass.cpp - Prepare external WH inputs
//----===//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//===----------------------------------------------------------------------===//

// Prepare external weight arguments for host-packed WH storage. Weight
// bindings identify archive tensors; this pass decides which uses are legal.
// It replaces eligible transpose/optional signed-cast chains with packed RHS
// operands, adapts supported shared gather readers, and emits the host plan.
// The host packer supplies the WH bytes. This pass does not pack tensor data.

#include "hexagon/Transforms/Transforms.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ToolOutputFile.h"
#include <map>
#include <set>

using namespace mlir;

namespace mlir::hexagon {
#define GEN_PASS_DEF_PREPAREHEXKLPREPACKEDINPUTS
#include "hexagon/Transforms/Passes.h.inc"
} // namespace mlir::hexagon

namespace {
struct Candidate {
  func::FuncOp function;
  linalg::MatmulOp matmul;
  BlockArgument original;
  RankedTensorType sourceType;
  RankedTensorType packedType;
  std::string name;
  linalg::MapOp widening;
  bool sharedGather = false;
  // Shared FP32 weight: keep the original argument for its other readers and
  // append a separate packed FP16 argument that feeds only this matmul.
  bool appendPacked = false;
};

static bool hasOnlyExtracts(Value value) {
  if (value.use_empty())
    return false;
  for (OpOperand &use : value.getUses()) {
    auto extract = dyn_cast<tensor::ExtractOp>(use.getOwner());
    if (!extract || use.getOperandNumber() != 0 ||
        extract.getIndices().size() != 2)
      return false;
  }
  return true;
}

// A shared gather call is supported only when the private helper reads this
// argument through rank-2 extracts. Clone that helper for the packed caller;
// leave the original helper unchanged for callers with row-major weights.
static func::FuncOp gatherCallee(OpOperand &use, RankedTensorType sourceType) {
  auto call = dyn_cast<func::CallOp>(use.getOwner());
  if (!call)
    return {};
  auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      call, call.getCalleeAttr());
  unsigned index = use.getOperandNumber();
  if (!callee || !callee.isPrivate() || callee.isExternal() ||
      index >= callee.getNumArguments() ||
      callee.getArgument(index).getType() != sourceType ||
      !hasOnlyExtracts(callee.getArgument(index)))
    return {};
  for (unsigned other = 0; other < call.getNumOperands(); ++other)
    if (other != index && call.getOperand(other) == use.get())
      return {};
  return callee;
}

static void rewriteGatherExtracts(BlockArgument source, Value flat,
                                  RankedTensorType logical, OpBuilder &view,
                                  Location loc) {
  SmallVector<tensor::ExtractOp> extracts;
  for (Operation *user : source.getUsers())
    if (auto extract = dyn_cast<tensor::ExtractOp>(user))
      extracts.push_back(extract);
  if (extracts.empty())
    return;
  // The source weight is [N, K], while the transposed matmul RHS is [K, N].
  // WH storage is [N / 32, K / 2, 32, 2]. A source read at [row, col] becomes
  // [row / 32, col / 2, row % 32, col % 2] without moving tensor bytes.
  auto whType = RankedTensorType::get(
      {logical.getDimSize(1) / 32, logical.getDimSize(0) / 2, 32, 2},
      logical.getElementType());
  Value wh = tensor::ExpandShapeOp::create(
      view, loc, whType, flat, SmallVector<ReassociationIndices>{{0, 1, 2, 3}});
  for (auto extract : extracts) {
    OpBuilder indices(extract);
    Value five = arith::ConstantIndexOp::create(indices, loc, 5);
    Value one = arith::ConstantIndexOp::create(indices, loc, 1);
    Value mask = arith::ConstantIndexOp::create(indices, loc, 31);
    Value row = extract.getIndices()[0], col = extract.getIndices()[1];
    SmallVector<Value> coords{arith::ShRUIOp::create(indices, loc, row, five),
                              arith::ShRUIOp::create(indices, loc, col, one),
                              arith::AndIOp::create(indices, loc, row, mask),
                              arith::AndIOp::create(indices, loc, col, one)};
    Value value = tensor::ExtractOp::create(indices, loc, wh, coords);
    extract.replaceAllUsesWith(value);
    extract.erase();
  }
}

static llvm::json::Array shapeJSON(RankedTensorType type) {
  llvm::json::Array result;
  for (int64_t dimension : type.getShape())
    result.push_back(dimension);
  return result;
}

static std::string typeString(Type type) {
  std::string result;
  llvm::raw_string_ostream stream(result);
  type.print(stream);
  return result;
}

struct PrepareHexKLPrepackedInputsPass final
    : mlir::hexagon::impl::PrepareHexKLPrepackedInputsBase<
          PrepareHexKLPrepackedInputsPass> {
  using PrepareHexKLPrepackedInputsBase::PrepareHexKLPrepackedInputsBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (weightBindings.empty() || planOutput.empty()) {
      module.emitError("weight-bindings and plan-output are required");
      return signalPassFailure();
    }
    auto file = llvm::MemoryBuffer::getFile(weightBindings);
    if (!file) {
      module.emitError("cannot read weight bindings");
      return signalPassFailure();
    }
    auto parsed = llvm::json::parse((*file)->getBuffer());
    if (!parsed) {
      module.emitError("invalid weight bindings JSON: ")
          << llvm::toString(parsed.takeError());
      return signalPassFailure();
    }
    auto *object = parsed->getAsObject();
    auto *weights = object ? object->getArray("weights") : nullptr;
    if (!weights || object->getString("format") != "hexkl_weight_bindings_v1") {
      module.emitError("expected hexkl_weight_bindings_v1");
      return signalPassFailure();
    }
    // Bind archive tensor names to existing entry argument positions. These
    // identities alone do not authorize packing; the use and type checks below
    // do.
    std::map<std::pair<std::string, unsigned>, std::string> identities;
    for (auto &value : *weights) {
      auto *weight = value.getAsObject();
      auto symbol =
          weight ? weight->getString("function_symbol") : std::nullopt;
      auto index = weight ? weight->getInteger("argument_index") : std::nullopt;
      auto name = weight ? weight->getString("tensor_name") : std::nullopt;
      auto function =
          symbol ? module.lookupSymbol<func::FuncOp>(*symbol) : func::FuncOp();
      if (!function || function.isExternal() || !index || *index < 0 ||
          *index >= function.getNumArguments() || !name || name->empty() ||
          !identities
               .emplace(std::make_pair(symbol->str(), unsigned(*index)),
                        name->str())
               .second) {
        module.emitError("invalid or duplicate weight identity");
        return signalPassFailure();
      }
    }

    // Select candidates before changing IR, so every check sees the original
    // argument types and users. Only entry functions without in-module symbol
    // uses are selected; internal call signatures are not changed here.
    SmallVector<Candidate> candidates;
    std::set<std::pair<std::string, unsigned>> selected;
    std::set<std::string> selectedNames;
    bool invalid = false;
    for (auto function : module.getOps<func::FuncOp>()) {
      if (function.isExternal())
        continue;
      bool alreadyPacked = false;
      function.walk([&](linalg::MatmulOp op) {
        alreadyPacked |= op->hasAttr("rhs_prepacked_wh") ||
                         op->hasAttr("rhs_prepacked_layout");
      });
      if (alreadyPacked) {
        function.emitError("entry already has packed operands");
        return signalPassFailure();
      }
      if (!SymbolTable::symbolKnownUseEmpty(function, module))
        continue; // Do not change internal call ABIs.
      function.walk([&](linalg::MatmulOp matmul) {
        Value rhs = matmul.getDpsInputOperand(1)->get();
        // Match entry weight -> optional signed INT8-to-FP32 map -> transpose
        // -> RHS. The transpose and optional map must have no other users.
        // Other arithmetic or layout chains stay on the existing row-major
        // path.
        auto transpose = rhs.getDefiningOp<linalg::TransposeOp>();
        if (!transpose || transpose.getPermutation() != ArrayRef<int64_t>{1, 0})
          return;
        auto widening = transpose.getInput().getDefiningOp<linalg::MapOp>();
        Value sourceValue = transpose.getInput();
        if (widening) {
          if (widening.getNumDpsInputs() != 1 ||
              !widening->getResult(0).hasOneUse() ||
              !transpose->getResult(0).hasOneUse())
            return;
          auto &body = widening.getRegion().front();
          auto cast = dyn_cast<arith::SIToFPOp>(body.front());
          if (!cast || cast.getIn() != body.getArgument(0) ||
              !isa<linalg::YieldOp>(body.back()) ||
              body.back().getOperand(0) != cast.getResult() ||
              std::distance(body.begin(), body.end()) != 2)
            return;
          sourceValue = widening.getDpsInputOperand(0)->get();
        }
        auto argument = dyn_cast<BlockArgument>(sourceValue);
        if (!argument || argument.getOwner() != &function.getBody().front())
          return;
        if (!transpose->getResult(0).hasOneUse())
          return;
        const bool sharedGather = !argument.hasOneUse();
        auto key = std::make_pair(function.getSymName().str(),
                                  argument.getArgNumber());
        auto identity = identities.find(key);
        if (identity == identities.end())
          return;
        auto source = dyn_cast<RankedTensorType>(argument.getType());
        auto logical = dyn_cast<RankedTensorType>(rhs.getType());
        auto output = dyn_cast<RankedTensorType>(
            matmul.getDpsInitOperand(0)->get().getType());
        if (!source || !logical || !output || source.getRank() != 2 ||
            logical.getRank() != 2 || !logical.hasStaticShape() ||
            !source.hasStaticShape() ||
            !(logical.getElementType().isF32() ||
              (!widening && logical.getElementType().isF16())) ||
            source.getEncoding() || logical.getEncoding() ||
            !(widening ? source.getElementType().isInteger(8)
                       : (source.getElementType().isF32() ||
                          source.getElementType().isF16())) ||
            !(output.getElementType().isF32() ||
              (!widening && output.getElementType().isF16())) ||
            logical.getDimSize(0) <= 0 || logical.getDimSize(1) <= 0 ||
            logical.getDimSize(0) % 32 || logical.getDimSize(1) % 32 ||
            matmul.getIndexingMapsArray() !=
                linalg::MatmulOp::getDefaultIndexingMaps(&getContext()))
          return;
        // Replacing this entry slot changes the bytes seen by every reader.
        // Allow shared readers only when they are rank-2 extracts, directly or
        // through a supported private helper, and the source element type can
        // stay unchanged. This excludes shared FP32 weights that would need
        // FP16 descriptor storage.
        // A shared FP32 weight cannot be repacked in place because its other
        // readers need the row-major FP32 bytes. Keep that argument untouched
        // and append a separate packed FP16 argument for this matmul only.
        const bool appendPacked =
            sharedGather && !widening && source.getElementType().isF32();
        if (sharedGather && !appendPacked) {
          if (!(source.getElementType().isF16() || widening))
            return;
          Operation *head =
              widening ? widening.getOperation() : transpose.getOperation();
          for (OpOperand &use : argument.getUses()) {
            if (use.getOwner() == head)
              continue;
            auto extract = dyn_cast<tensor::ExtractOp>(use.getOwner());
            if (extract && use.getOperandNumber() == 0 &&
                extract.getIndices().size() == 2)
              continue;
            if (!gatherCallee(use, source))
              return;
          }
        }
        if (!selected.insert(key).second ||
            !selectedNames.insert(identity->second).second) {
          matmul.emitError("duplicate selected packed weight identity");
          invalid = true;
          return;
        }
        candidates.push_back(
            {function, matmul, argument, source,
             RankedTensorType::get(logical.getShape(),
                                   widening ? source.getElementType()
                                            : Float16Type::get(&getContext())),
             identity->second, widening, sharedGather && !appendPacked,
             appendPacked});
      });
    }
    if (invalid)
      return signalPassFailure();

    std::error_code error;
    llvm::ToolOutputFile plan(planOutput, error, llvm::sys::fs::OF_Text);
    if (error) {
      module.emitError("cannot write packing mapping");
      return signalPassFailure();
    }
    llvm::json::Array skipped;
    for (const auto &[key, name] : identities)
      if (!selected.count(key))
        skipped.push_back(
            llvm::json::Object{{"function_symbol", key.first},
                               {"argument_index", key.second},
                               {"tensor_name", name},
                               {"reason", "unsupported_shape_or_use"}});
    llvm::json::Array tensors;
    std::map<std::pair<std::string, unsigned>, std::string> appended;
    for (auto &candidate : candidates) {
      auto function = candidate.function;
      auto transpose = candidate.matmul.getDpsInputOperand(1)
                           ->get()
                           .getDefiningOp<linalg::TransposeOp>();
      const bool int8 = static_cast<bool>(candidate.widening);
      // Replace the weight in the same entry argument slot. FP16-only weights
      // can use the logical RHS shape. INT8 and shared-gather weights keep the
      // source descriptor shape and expose the logical RHS through
      // byte-preserving views.
      unsigned packedIndex = candidate.original.getArgNumber();
      SmallVector<Type> inputs(function.getArgumentTypes());
      Value packed = candidate.original;
      if (candidate.appendPacked) {
        // Append the packed argument after all existing entry arguments so no
        // existing argument index changes.
        packedIndex = function.getNumArguments();
        if (failed(function.insertArgument(packedIndex, candidate.packedType,
                                           {}, candidate.matmul.getLoc()))) {
          function.emitError("cannot append packed argument");
          return signalPassFailure();
        }
        inputs.assign(function.getArgumentTypes().begin(),
                      function.getArgumentTypes().end());
        packed = function.getArgument(packedIndex);
        appended[{function.getSymName().str(), packedIndex}] = candidate.name;
      } else if (candidate.sharedGather) {
        SmallVector<std::pair<func::CallOp, unsigned>> calls;
        for (OpOperand &use : candidate.original.getUses())
          if (auto call = dyn_cast<func::CallOp>(use.getOwner()))
            calls.emplace_back(call, use.getOperandNumber());
        OpBuilder view = OpBuilder::atBlockBegin(&function.getBody().front());
        Location loc = candidate.matmul.getLoc();
        auto flatType =
            RankedTensorType::get({candidate.sourceType.getNumElements()},
                                  candidate.sourceType.getElementType());
        Value flat = tensor::CollapseShapeOp::create(
            view, loc, flatType, candidate.original,
            SmallVector<ReassociationIndices>{{0, 1}});
        packed = tensor::ExpandShapeOp::create(
            view, loc, candidate.packedType, flat,
            SmallVector<ReassociationIndices>{{0, 1}});
        rewriteGatherExtracts(candidate.original, flat, candidate.packedType,
                              view, loc);
        // Redirect only calls that read this selected packed argument. Rewrite
        // the clone's extracts to WH coordinates; other callers keep the
        // original helper.
        for (auto [call, index] : calls) {
          auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
              call, call.getCalleeAttr());
          auto clone = cast<func::FuncOp>(callee->clone());
          clone.setSymName(callee.getSymName().str() + "_hexkl_wh");
          StringAttr symbol = SymbolTable(module).insert(clone);
          call.setCalleeAttr(
              FlatSymbolRefAttr::get(&getContext(), symbol.getValue()));
          OpBuilder helper = OpBuilder::atBlockBegin(&clone.getBody().front());
          BlockArgument arg = clone.getArgument(index);
          Value helperFlat = tensor::CollapseShapeOp::create(
              helper, loc, flatType, arg,
              SmallVector<ReassociationIndices>{{0, 1}});
          rewriteGatherExtracts(arg, helperFlat, candidate.packedType, helper,
                                loc);
        }
      } else if (!int8) {
        inputs[packedIndex] = candidate.packedType;
        candidate.original.setType(candidate.packedType);
      } else {
        // Keep the original INT8 descriptor shape. Views change no bytes.
        OpBuilder viewBuilder(candidate.matmul);
        SmallVector<ReassociationIndices> reassociation{{0, 1}};
        auto flatType =
            RankedTensorType::get({candidate.sourceType.getNumElements()},
                                  candidate.sourceType.getElementType());
        auto flat = tensor::CollapseShapeOp::create(
            viewBuilder, candidate.matmul.getLoc(), flatType,
            candidate.original, reassociation);
        packed = tensor::ExpandShapeOp::create(
                     viewBuilder, candidate.matmul.getLoc(),
                     candidate.packedType, flat, reassociation)
                     .getResult();
      }
      function.setType(
          FunctionType::get(&getContext(), inputs, function.getResultTypes()));
      // Store packed-layout meaning on the matmul consumer, not on the function
      // argument. Later HexKL conversion must preserve both markers.
      candidate.matmul->setAttr("rhs_prepacked_wh",
                                UnitAttr::get(&getContext()));
      candidate.matmul->setAttr("rhs_prepacked_layout",
                                StringAttr::get(&getContext(), "hexkl_wh"));
      candidate.matmul.getDpsInputOperand(1)->set(packed);
      // Retype the RHS region argument to match its packed storage. Cast it
      // back to the original arithmetic element type where needed: signed
      // sitofp for INT8, or extf for FP16. This keeps the matmul region
      // well-typed.
      BlockArgument rhs = candidate.matmul.getRegion().front().getArgument(1);
      Type originalElement = rhs.getType();
      rhs.setType(candidate.packedType.getElementType());
      OpBuilder builder =
          OpBuilder::atBlockBegin(&candidate.matmul.getRegion().front());
      if (originalElement != candidate.packedType.getElementType()) {
        Operation *cast =
            int8 ? arith::SIToFPOp::create(builder, candidate.matmul.getLoc(),
                                           originalElement, rhs)
                       .getOperation()
                 : arith::ExtFOp::create(builder, candidate.matmul.getLoc(),
                                         originalElement, rhs)
                       .getOperation();
        rhs.replaceAllUsesExcept(cast->getResult(0), cast);
      }
      Value transposeInit = transpose.getInit();
      transpose.erase();
      if (int8) {
        Value wideningInit = candidate.widening.getDpsInitOperand(0)->get();
        candidate.widening.erase();
        if (auto empty = wideningInit.getDefiningOp<tensor::EmptyOp>();
            empty && empty->use_empty())
          empty.erase();
        if (auto empty = transposeInit.getDefiningOp<tensor::EmptyOp>();
            empty && empty->use_empty())
          empty.erase();
      }
      // Record source orientation, logical RHS shape, and stored descriptor
      // shape separately. The host uses these fields to produce WH bytes for
      // this exact entry slot; it does not infer shapes or select additional
      // weight uses.
      llvm::json::Object mapping{
          {"tensor_name", candidate.name},
          {"function_symbol", function.getSymName()},
          {"argument_index", candidate.original.getArgNumber()},
          {"packed_argument_index", packedIndex},
          {"uses", llvm::json::Array{"rhs"}},
          {"source_transform", int8 ? "sitofp_transpose_2d" : "transpose_2d"},
          {"layout", int8 ? "hexkl_wh_i8_v1" : "hexkl_wh"},
          {"original_shape", shapeJSON(candidate.sourceType)},
          {"original_dtype", int8 ? "int8"
                             : candidate.sourceType.getElementType().isF16()
                                 ? "float16"
                                 : "float32"},
          {"logical_shape", shapeJSON(candidate.packedType)},
          {"stored_shape",
           shapeJSON(int8 || candidate.sharedGather ? candidate.sourceType
                                                    : candidate.packedType)},
          {"stored_dtype", int8 ? "int8" : "float16"}};
      mapping["binding"] = candidate.appendPacked ? "append" : "replace";
      if (candidate.sharedGather)
        mapping["shared_gather"] = true;
      if (candidate.appendPacked)
        mapping["packed_tensor_name"] = candidate.name + ".hexkl_wh";
      tensors.push_back(std::move(mapping));
    }
    llvm::json::Array functions;
    for (auto function : module.getOps<func::FuncOp>()) {
      if (function.isExternal())
        continue;
      llvm::json::Array inputs;
      for (auto argument : function.getArguments()) {
        unsigned index = argument.getArgNumber();
        auto key = std::make_pair(function.getSymName().str(), index);
        llvm::json::Object input{
            {"argument_index", index},
            {"source", selected.count(key) ? "packed" : "original"},
            {"type", typeString(argument.getType())}};
        if (auto identity = identities.find(key); identity != identities.end())
          input["tensor_name"] = identity->second;
        if (auto extra = appended.find(key); extra != appended.end()) {
          input["source"] = "appended_packed";
          input["tensor_name"] = extra->second + ".hexkl_wh";
        }
        inputs.push_back(std::move(input));
      }
      functions.push_back(
          llvm::json::Object{{"function_symbol", function.getSymName()},
                             {"argument_count", function.getNumArguments()},
                             {"inputs", std::move(inputs)}});
    }
    plan.os() << llvm::formatv(
        "{0:2}\n", llvm::json::Value(
                       llvm::json::Object{{"format", "hexkl_wh_mapping_v3"},
                                          {"tensors", std::move(tensors)},
                                          {"functions", std::move(functions)},
                                          {"skipped", std::move(skipped)}}));
    plan.os().flush();
    if (plan.os().has_error()) {
      module.emitError("failed to write packing mapping");
      return signalPassFailure();
    }
    plan.keep();
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::hexagon::createPrepareHexKLPrepackedInputsPass() {
  return std::make_unique<PrepareHexKLPrepackedInputsPass>();
}
