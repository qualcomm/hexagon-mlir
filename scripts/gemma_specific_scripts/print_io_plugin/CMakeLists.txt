cmake_minimum_required(VERSION 3.20)
project(PrintFuncIOPlugin CXX C)

set(CMAKE_CXX_STANDARD 17)

# ─── find the upstream LLVM/MLIR install ─────────────────────────────────────
if(NOT DEFINED LLVM_DIR)
  if(DEFINED ENV{LLVM_DIR})
    set(LLVM_DIR "$ENV{LLVM_DIR}")
  else()
    message(FATAL_ERROR
      "LLVM_DIR is not set. Pass -DLLVM_DIR=<llvm install> or "
      "source scripts/set_local_env.sh.")
  endif()
endif()

list(APPEND CMAKE_PREFIX_PATH "${LLVM_DIR}/lib/cmake/llvm"
                               "${LLVM_DIR}/lib/cmake/mlir")

find_package(MLIR REQUIRED CONFIG)
find_package(LLVM REQUIRED CONFIG)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(AddMLIR)
include(AddLLVM)
include(HandleLLVMOptions)

include_directories(${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS}
                    ${CMAKE_CURRENT_SOURCE_DIR})

# ─── pass source as an OBJECT lib shared by both targets ─────────────────────
add_library(PrintFuncIOPassObj OBJECT PrintFuncIOPass.cpp)

# ─── mlir_opt_print_io: standalone driver (static link) ──────────────────────
# This is the binary used instead of mlir-opt when --print-func-io is needed.
add_executable(mlir_opt_print_io
  mlir_opt_print_io.cpp
  $<TARGET_OBJECTS:PrintFuncIOPassObj>
)

get_property(dialect_libs    GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs  GLOBAL PROPERTY MLIR_EXTENSION_LIBS)

target_link_libraries(mlir_opt_print_io PRIVATE
  ${dialect_libs}
  ${conversion_libs}
  ${extension_libs}
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIROptLib
  MLIRPass
  MLIRIR
  MLIRSupport
  LLVMSupport
)

# ─── runtime utility (linked into the final kernel executable) ───────────────
add_library(X86PrintRuntimeUtils STATIC X86PrintRuntimeUtils.c)
set_target_properties(X86PrintRuntimeUtils PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)
