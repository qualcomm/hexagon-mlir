func.func private @lwp_record_mode_callee(%value: i32) -> i32 {
  %one = arith.constant 1 : i32
  %result = arith.addi %value, %one : i32
  return %result : i32
} loc("lwp_record_mode_fixture":1001:1)

func.func @lwp_record_mode_kernel(%value: i32) -> i32 {
  %first = func.call @lwp_record_mode_callee(%value) : (i32) -> i32 loc("lwp_record_mode_fixture":1003:1)
  %second = func.call @lwp_record_mode_callee(%first) : (i32) -> i32 loc("lwp_record_mode_fixture":1004:1)
  return %second : i32
} loc("lwp_record_mode_fixture":1002:1)
