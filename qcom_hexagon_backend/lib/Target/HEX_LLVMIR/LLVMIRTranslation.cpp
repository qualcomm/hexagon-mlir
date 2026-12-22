//===-- LLVMIRTranslation.cpp - Hexagon LLVM IR Translation ---------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// This file implements the Hexagon target LLVM IR translation registration.
//===----------------------------------------------------------------------===//

#include "hexagon/Target/HEX_LLVMIR/LLVMIRTranslation.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"

#include "hexagon/Common/Common.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/InitializePasses.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/PassRegistry.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/StringSaver.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/IPO/AlwaysInliner.h"

namespace mlir {
namespace hexagon {

void cond_run_inliner(std::unique_ptr<llvm::Module> &llvmModule,
                      bool enableInlining) {
  if (enableInlining) {
    llvm::PassRegistry *registry = llvm::PassRegistry::getPassRegistry();
    initializeAlwaysInlinerLegacyPassPass(*registry);
    llvm::legacy::PassManager inlinerPM;
    inlinerPM.add(llvm::createAlwaysInlinerLegacyPass());
    inlinerPM.run(*llvmModule);
  }
}

static bool linkHexExternLib(llvm::Module &module, llvm::StringRef name,
                             llvm::StringRef path) {
  return true;
  // nothing for now.
}

void initializeHexagonTarget() {
  static bool isInitialized = false;
  if (isInitialized)
    return;
  isInitialized = true;
  // Initialize LLVM targets for Hexagon.
  LLVMInitializeHexagonTargetInfo();
  LLVMInitializeHexagonTarget();
  LLVMInitializeHexagonTargetMC();
  LLVMInitializeHexagonAsmParser();
  LLVMInitializeHexagonAsmPrinter();

  // Forward arbitrary flags into LLVM's cl::opt registry. Format is
  // shell-style, e.g.:
  //   HEXAGON_LLVM_ARGS='-hexagon-vector-combine=false'
  // Applied once — the outer isInitialized guard ensures we don't parse
  // twice. Called after target init so the Hexagon backend's cl::opts are
  // registered by the time we try to look them up.
  if (const char *envArgs = std::getenv("HEXAGON_LLVM_ARGS");
      envArgs && envArgs[0] != '\0') {
    llvm::BumpPtrAllocator alloc;
    llvm::StringSaver saver(alloc);
    llvm::SmallVector<const char *, 8> argv;
    argv.push_back("hexagon-mlir"); // fake program name
    llvm::cl::TokenizeGNUCommandLine(envArgs, saver, argv);
    llvm::cl::ParseCommandLineOptions(
        static_cast<int>(argv.size()), argv.data(),
        /*Overview=*/"Hexagon MLIR translation extra LLVM args", &llvm::errs());
  }
}

// Returns true if any non-declaration function in the module carries the
// +long-calls target feature, which translateLLVMToLLVMIR stamps on every
// function when outlineLinalgGeneric is enabled. Used by callers of
// create_target_machine that don't hold arch_kwargs directly.
static bool moduleHasLongCalls(const llvm::Module &m) {
  for (const llvm::Function &f : m) {
    if (f.isDeclaration())
      continue;
    if (f.getFnAttribute("target-features")
            .getValueAsString()
            .contains("+long-calls"))
      return true;
  }
  return false;
}

// Module flag recording the backend opt level ("hexagonOptLevel" arch kwarg)
// so that callers of create_target_machine that don't hold arch_kwargs can
// recover it from the module.
static constexpr llvm::StringLiteral kHexagonOptLevelFlag = "hexagon.opt_level";

// 0 selects CodeGenOptLevel::None; anything else (including an absent flag)
// selects Aggressive.
static llvm::CodeGenOptLevel moduleCodeGenOptLevel(const llvm::Module &m) {
  if (auto *md = llvm::dyn_cast_or_null<llvm::MDString>(
          m.getModuleFlag(kHexagonOptLevelFlag)))
    if (md->getString() == "0")
      return llvm::CodeGenOptLevel::None;
  return llvm::CodeGenOptLevel::Aggressive;
}

static std::unique_ptr<llvm::TargetMachine>
create_target_machine(const llvm::Triple &target_triple,
                      bool outlineLinalgGeneric = false,
                      llvm::CodeGenOptLevel codegen_optlevel =
                          llvm::CodeGenOptLevel::Aggressive) {

  // Hexagon target instance is needed to give a broader description of the
  // target platform
  std::string error;
  const llvm::Target *target_instance =
      llvm::TargetRegistry::lookupTarget(target_triple, error);
  if (!target_instance) {
    llvm::report_fatal_error(
        "Target_triple" + llvm::Twine(target_triple.str()) +
        "is not supported failed to create TargetInstance");
  }

  // Create the target machine using the target.
  // Provides a detailed configuration for generating optimized machine code.
  llvm::TargetOptions target_options = {};
  // With linalg.generic outlining enabled the module has thousands of
  // functions that otherwise pack into a single multi-MB .text section, whose
  // size exceeds the Hexagon R_HEX_B22_PCREL +-8MB branch reach. Emit each
  // function in its own .text.<name> section so the linker can place them
  // (and keep prebuilt runtime/EH archive functions adjacent). Pairs with the
  // +long-calls feature added in translateLLVMToLLVMIR.
  if (outlineLinalgGeneric) {
    target_options.FunctionSections = true;
    target_options.DataSections = true;
  }
  const llvm::Reloc::Model &reloc_model = llvm::Reloc::PIC_;
  const llvm::CodeModel::Model &code_model = llvm::CodeModel::Small;

  llvm::TargetMachine *targetMachine = target_instance->createTargetMachine(
      target_triple, "", "", target_options, reloc_model, code_model,
      codegen_optlevel);

  if (!targetMachine)
    llvm::report_fatal_error("Error while creating create TargetMachine");
  return std::unique_ptr<llvm::TargetMachine>(targetMachine);
}

void dumpHexagonAssembly(llvm::Module &module, unsigned moduleId,
                         const std::string &archVersion) {
  initializeHexagonTarget();
  // Construct output file name.
  // Check if env var HEXAGON_ASM_DUMP_FILE is set to override default name.
  const char *envAsmFile = std::getenv("HEXAGON_ASM_DUMP_FILE");
  std::string fileName;
  if (envAsmFile) {
    fileName = std::string(envAsmFile);
  } else {
    fileName = "hexagon_module_" + std::to_string(moduleId);
  }
  std::string asmFileName = fileName + ".s";
  llvm::errs() << "Dumping Hexagon assembly to " << asmFileName << "\n";
  // Remove the assembly file if it already exists.
  llvm::sys::fs::remove(asmFileName);

  auto targetTriple = module.getTargetTriple();
  std::unique_ptr<llvm::TargetMachine> targetMachine = create_target_machine(
      targetTriple, moduleHasLongCalls(module), moduleCodeGenOptLevel(module));

  auto emitFile = [&](llvm::CodeGenFileType fileType,
                      const std::string &filename, const char *label) {
    std::error_code ec;
    llvm::raw_fd_ostream out(filename, ec, llvm::sys::fs::OF_None);
    if (ec) {
      llvm::errs() << "Error opening " << label
                   << " file for writing: " << ec.message() << "\n";
      return;
    }
    llvm::legacy::PassManager pass;
    if (targetMachine->addPassesToEmitFile(pass, out, nullptr, fileType)) {
      llvm::errs() << "Target doesn't support generation of this file type\n";
      return;
    }
    pass.run(module);
    out.flush();
    llvm::errs() << "[Info] " << label << " emitted to " << filename << "\n";
  };

  // Emit assembly to file.
  emitFile(llvm::CodeGenFileType::AssemblyFile, asmFileName, "Assembly");

  // Emit object file if HEXAGON_ASM_TO_OBJ is set.
  if (std::getenv("HEXAGON_ASM_TO_OBJ")) {
    std::string objFileName = fileName + ".o";
    llvm::errs() << "Emitting object file to " << objFileName << "\n";
    std::vector<char> objBytes = llvm_module_to_obj_string(module);

    std::error_code ec;
    llvm::raw_fd_ostream objOut(objFileName, ec, llvm::sys::fs::OF_None);
    if (ec) {
      llvm::errs() << "Error opening object file for writing: " << ec.message()
                   << "\n";
      return;
    }
    objOut.write(objBytes.data(), objBytes.size());
    objOut.flush();

    llvm::errs() << "[Info] Object file emitted to " << objFileName << "\n";
  }
}

/// Helper function to convert raw opt level values to llvm.
static std::optional<llvm::OptimizationLevel> mapToLevel(unsigned optLevel,
                                                         unsigned sizeLevel) {
  static const std::optional<llvm::OptimizationLevel> mapTable[4][3] = {
      {llvm::OptimizationLevel::O0, std::nullopt, std::nullopt},
      {llvm::OptimizationLevel::O1, std::nullopt, std::nullopt},
      {llvm::OptimizationLevel::O2, llvm::OptimizationLevel::Os,
       llvm::OptimizationLevel::Oz},
      {llvm::OptimizationLevel::O3, std::nullopt, std::nullopt}};

  if (optLevel > 3 || sizeLevel > 2)
    return std::nullopt;
  return mapTable[optLevel][sizeLevel];
}

/// Run llvm optimizers on the lowered llvm-ir.
std::function<llvm::Error(llvm::Module *)>
runLLVMOptimizer(unsigned optLevel, unsigned sizeLevel,
                 llvm::TargetMachine *targetMachine) {

  return [optLevel, sizeLevel, targetMachine](llvm::Module *m) -> llvm::Error {
    std::optional<llvm::OptimizationLevel> ol = mapToLevel(optLevel, sizeLevel);
    if (!ol) {
      return llvm::make_error<llvm::StringError>(
          llvm::formatv("invalid optimization/size level {0}/{1}", optLevel,
                        sizeLevel)
              .str(),
          llvm::inconvertibleErrorCode());
    }
    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;

    llvm::PipelineTuningOptions tuningOptions;
    tuningOptions.LoopUnrolling = true;
    tuningOptions.LoopInterleaving = true;
    tuningOptions.LoopVectorization = true;
    tuningOptions.SLPVectorization = true;

    // Create PassInstrumentationCallbacks for IR printing
    llvm::PassInstrumentationCallbacks pic;
    llvm::StandardInstrumentations si(m->getContext(), /*DebugLogging=*/false);
    si.registerCallbacks(pic, &mam);

    // Register custom callbacks to print IR after each pass if env var is set
    const char *dumpPasses = std::getenv("HEXAGON_LLVM_PASSES_DUMP");
    if (dumpPasses && std::string(dumpPasses) == "1") {
      pic.registerAfterPassCallback([](llvm::StringRef passName, llvm::Any ir,
                                       const llvm::PreservedAnalyses &pa) {
        llvm::errs() << "\n========================================\n";
        llvm::errs() << "After LLVM-Pass: " << passName << "\n";
        llvm::errs() << "========================================\n";
        if (llvm::any_cast<const llvm::Module *>(&ir)) {
          const llvm::Module *module = llvm::any_cast<const llvm::Module *>(ir);
          module->print(llvm::errs(), nullptr);
        } else if (llvm::any_cast<const llvm::Function *>(&ir)) {
          const llvm::Function *func =
              llvm::any_cast<const llvm::Function *>(ir);
          llvm::errs() << "Function: " << func->getName() << "\n";
          func->print(llvm::errs());
        }
      });
    }

    llvm::PassBuilder pb(targetMachine, tuningOptions, std::nullopt, &pic);
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);

    llvm::ModulePassManager mpm;
    mpm.addPass(pb.buildPerModuleDefaultPipeline(*ol));
    mpm.run(*m, mam);
    return llvm::Error::success();
  };
}

static std::unique_ptr<llvm::Module> translateLLVMToLLVMIR(
    llvm::LLVMContext *llvmContext, mlir::ModuleOp module,
    const std::unordered_map<std::string, std::string> &arch_kwargs,
    LLVMOptimizationLevel optLevel) {
  DialectRegistry registry;
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  module->getContext()->appendDialectRegistry(registry);

  auto llvmModule = mlir::translateModuleToLLVMIR(module, *llvmContext);
  if (!llvmModule) {
    llvm::errs() << "Failed to emit LLVM IR\n";
    return nullptr;
  }
  llvmModule->setTargetTriple(llvm::Triple(arch_kwargs.at("arch_triple")));
  llvmModule->setDataLayout(arch_kwargs.at("data_layout"));
  auto optLevelIt = arch_kwargs.find("hexagonOptLevel");
  if (optLevelIt != arch_kwargs.end())
    llvmModule->addModuleFlag(
        llvm::Module::Override, kHexagonOptLevelFlag,
        llvm::MDString::get(*llvmContext, optLevelIt->second));
  std::string archFeatures = arch_kwargs.at("arch_features");
  auto outlineIt = arch_kwargs.find("outlineLinalgGeneric");
  bool outlineLinalgGeneric =
      outlineIt != arch_kwargs.end() && outlineIt->second == "True";

  if (outlineLinalgGeneric &&
      archFeatures.find("+long-calls") == std::string::npos) {
    if (!archFeatures.empty())
      archFeatures += ",";
    archFeatures += "+long-calls";
  }
  for (llvm::Function &f : llvmModule->functions())
    f.addFnAttr("target-features", archFeatures);

  if (optLevel != LLVMOptimizationLevel::NoOptimization) {
    auto optPipeline = runLLVMOptimizer(
        static_cast<int>(optLevel), /*sizeLevel=*/0, /*targetMachine=*/nullptr);

    if (auto err = optPipeline(llvmModule.get())) {
      llvm::errs() << "Failed to optimize LLVM IR " << err << "\n";
      return nullptr;
    }
  }
  return llvmModule;
}

std::unique_ptr<llvm::Module> translateHexagonMlirLlvmToLLVMIR(
    llvm::LLVMContext *llvmContext, mlir::ModuleOp module,
    const std::unordered_map<std::string, std::string> &arch_kwargs,
    LLVMOptimizationLevel optLevel) {

  auto llvmIR =
      translateLLVMToLLVMIR(llvmContext, module, arch_kwargs, optLevel);
  if (!llvmIR) {
    llvm::errs() << "Translate to LLVM IR failed";
    return nullptr;
  }

  return llvmIR;
}

inline std::vector<char> llvm_module_to_obj_string(llvm::Module &llvmModule,
                                                   bool emitBitcode) {
  auto dummy = std::unique_ptr<llvm::Module>(&llvmModule);
  auto result = llvm_module_to_obj_string(dummy, emitBitcode);
  dummy.release();
  return result;
}

// LLVM_IR_ENABLE_DUMP: Dump IR after each pass while lowering LLVM IR to obj
// LLVM_IR_DUMP_ONLY_PASSES: Dump IR after selective passes
// LLVM_IR_LIST_PASSES: Print the list of passes running
// LLVM_IR_DEBUG_ONLY_PASSES: Set --debug-only flag for selective passes
static void setupCodegenDumpOptions() {
  bool dumpAll = mlir::hexagon::isEnvTrue("LLVM_IR_ENABLE_DUMP");
  const char *dumpSelectivePasses = std::getenv("LLVM_IR_DUMP_ONLY_PASSES");
  bool listPasses = mlir::hexagon::isEnvTrue("LLVM_IR_LIST_PASSES");
  const char *debugOnly = std::getenv("LLVM_IR_DEBUG_ONLY_PASSES");

  if (!dumpAll && !listPasses &&
      (!dumpSelectivePasses || dumpSelectivePasses[0] == '\0') &&
      (!debugOnly || debugOnly[0] == '\0'))
    return;

  static bool alreadyParsed = false;
  if (alreadyParsed)
    return;
  alreadyParsed = true;

  std::vector<std::string> argStorage;
  argStorage.push_back("program");

  // e.g. LLVM_IR_DUMP_ONLY_PASSES="prologepilog,hexagon-packetizer"
  // This can be updated to -print-before as per need.
  if (dumpSelectivePasses) {
    argStorage.push_back(std::string("-print-after=") + dumpSelectivePasses);
  } else if (dumpAll) {
    argStorage.push_back("-print-after-all");
  }

  // Note: -debug-only requires LLVM built with assertions enabled
  // (CMAKE_BUILD_TYPE=Debug or LLVM_ENABLE_ASSERTIONS=ON).
  if (debugOnly) {
    argStorage.push_back(std::string("-debug-only=") + debugOnly);
  }

  // Dump the list of passes while converting from LLVM IR to obj
  if (listPasses) {
    // Prints the pass pipeline structure to stderr before running
    argStorage.push_back("-debug-pass=Structure");
  }

  std::vector<const char *> args;
  for (auto &s : argStorage)
    args.push_back(s.c_str());

  llvm::cl::ParseCommandLineOptions(args.size(), args.data());
}

/// Generate object file from mlir-llvm module. If emitBitcode is set, writes
/// LLVM bitcode instead of a native object (mirrors clang's `-flto` object
/// output), skipping target codegen entirely so an LTO-aware linker performs
/// it later.
std::vector<char>
llvm_module_to_obj_string(std::unique_ptr<llvm::Module> &llvmModule,
                          bool emitBitcode) {

  llvm::SmallVector<char, 0> binaryData; // Will grow dyamically as needed.
  // Create a raw_svector_ostream that uses the SmallVector as
  // its buffer for binary data.
  llvm::raw_svector_ostream stream(binaryData);

  if (emitBitcode) {
    llvm::WriteBitcodeToFile(*llvmModule, stream);
  } else {
    initializeHexagonTarget();

    auto target_triple = llvmModule->getTargetTriple();
    std::unique_ptr<llvm::TargetMachine> targetMachine =
        create_target_machine(target_triple, moduleHasLongCalls(*llvmModule),
                              moduleCodeGenOptLevel(*llvmModule));

    // Set options for debugging
    setupCodegenDumpOptions();

    llvm::legacy::PassManager codegenPasses;
    llvmModule->setDataLayout(targetMachine->createDataLayout());

    // 'addPassesToEmitFile' adds the necessary passes to the pass manager
    // to transform the LLVM IR into the specified file type.
    // If successful, the output will be written to the raw_svector_ostream.
    if (targetMachine->addPassesToEmitFile(codegenPasses, stream, nullptr,
                                           llvm::CodeGenFileType::ObjectFile))
      llvm::errs() << "Error while emitting target code. \n";

    codegenPasses.run(*llvmModule);
  }

  // Once the pass runs and the value is populated in the SmallVector,
  // the data is dumped to obj_bc (vector<char>).
  // This format is helpful for binary data.
  std::vector<char> obj_bc;
  obj_bc = std::vector<char>(binaryData.begin(), binaryData.end());
  if (obj_bc.empty())
    llvm::errs() << "The object string dumped for the llvm module for this "
                    "target is empty. \n";

  // We prefer returning vector of char since byte data is saved and
  // vector<char> is similar to storing array of bytes.
  return obj_bc;
}

} // namespace hexagon
} // namespace mlir
