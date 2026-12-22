// RUN: split-file %s %t
// RUN: for input in zero negative nonnumeric float-overflow float-underflow reciprocal-overflow reciprocal-underflow; do not linalg-hexagon-opt %S/decompose-hexkl-matmul-output-scale.mlir --pass-pipeline="builtin.module(func.func(decompose-hexkl-matmul{activation-scale-file=%t/$input.json}))" 2>&1 | FileCheck %s --check-prefix=BAD || exit 1; done
// RUN: not linalg-hexagon-opt %S/decompose-hexkl-matmul-output-scale.mlir --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul{activation-scale-file=%t/array.json}))' 2>&1 | FileCheck %s --check-prefix=OBJECT
// RUN: linalg-hexagon-opt %S/decompose-hexkl-matmul-output-scale.mlir --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul{activation-scale-file=%t/valid.json}))' | FileCheck %S/decompose-hexkl-matmul-output-scale.mlir --check-prefix=SCALED

// A nonzero FP16 subnormal reciprocal is valid; do not require a normal value.
// BAD: error: DecomposeHexKLMatmul: invalid activation scale for 'bad'
// OBJECT: error: DecomposeHexKLMatmul: activation scales must be a JSON object

//--- zero.json
{"bad": 0}
//--- negative.json
{"bad": -1}
//--- nonnumeric.json
{"bad": "not a number"}
//--- float-overflow.json
{"bad": 1e300}
//--- float-underflow.json
{"bad": 1e-300}
//--- reciprocal-overflow.json
{"bad": 1e-20}
//--- reciprocal-underflow.json
{"bad": 1e20}
//--- array.json
[]
//--- valid.json
{"__outlined_generic_144": 100000, "unscaled": 1}
