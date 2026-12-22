add_mlir_translation_library(TritonLinalgLLVM
        MLLVMIRTranslation.cpp

        DEPENDS
        HexagonBackendTableGen

        LINK_COMPONENTS
        Core

        LINK_LIBS PUBLIC
        MLIRIR
        MLIRSupport
        MLIRTargetLLVMIRExport
        )
