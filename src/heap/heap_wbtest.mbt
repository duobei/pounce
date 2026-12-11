///|
test "search scratch stamp wraparound stays isolated across resets" {
  let scratch = SearchScratch::new(4)
  scratch.cur_stamp = 2147483639
  scratch.reset()
  scratch.mark_visited(2)
  assert_true(scratch.is_visited(2))
  assert_true(!scratch.is_visited(1))

  scratch.reset()
  assert_true(!scratch.is_visited(2))
  scratch.mark_visited(1)
  assert_true(scratch.is_visited(1))

  scratch.reset()
  assert_true(!scratch.is_visited(1))
}
