func.func @lwp_nested_child() {
  return
}

func.func @lwp_nested_parent(%count: i32) {
  %count_index = arith.index_cast %count : i32 to index
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  scf.for %index = %zero to %count_index step %one {
    func.call @lwp_nested_child() : () -> ()
  }
  return
}
