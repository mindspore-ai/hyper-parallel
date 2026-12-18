```python
# Correct - f-string with both values, properly formatted
assert np.allclose(standalone_output.asnumpy(), parallel_output.asnumpy(), 1e-3, 1e-3), \
    (f"Softmax data parallel test failed: "
     f"standalone={standalone_output.asnumpy()}, "
     f"parallel={parallel_output.asnumpy()}")

# Correct - layout comparison
assert dist_output.layout == expected_layout, \
    (f"Softmax data parallel layout mismatch: "
     f"expected={expected_layout}, got={dist_output.layout}")

# Wrong - f-string without interpolation (no variables)
assert np.allclose(a, b, 1e-3, 1e-3), \
    f"Test failed"

# Wrong - line exceeds 120 characters
assert np.allclose(standalone_output.asnumpy(), parallel_output.asnumpy(), 1e-3, 1e-3), \
    f"Softmax data parallel test failed: standalone={standalone_output.asnumpy()}, parallel={parallel_output.asnumpy()}"

# Wrong - using format() instead of f-string
assert dist_output.layout == expected_layout, \
    "Softmax layout mismatch: expected {}, got {}".format(expected_layout, dist_output.layout)

# Wrong - trailing whitespace (line ends with space)
assert np.allclose(a, b, 1e-3, 1e-3), \
    f"Test failed: a={a}, b={b}"  # <-- No space at end of line!
```
```python
# Correct - no trailing whitespace, proper indentation
def test_example():
    x = 1
    y = 2
    assert x == y, \
        (f"Values not equal: "
         f"x={x}, y={y}")

# Wrong - trailing whitespace after closing parenthesis
def test_example():
    x = 1
    y = 2
    assert x == y, \
        (f"Values not equal: "
         f"x={x}, y={y}")  # <-- Trailing space here!
```
```python
# Correct - direct assertion without variable assignment
assert op.get_expand_impl(None, output_layout, (x_layout,), extra_args) is None, (
    f"get_expand_impl should return None, "
    f"got{op.get_expand_impl(None, output_layout, (x_layout,), extra_args)}"
)

# Wrong - assigning None result to variable triggers linter warning
impl = op.get_expand_impl(None, output_layout, (x_layout,), extra_args)
assert impl is None, (
    f"get_expand_impl should return None, got {impl}"
)

# Correct - for callable return value, variable assignment is fine
impl = op.get_expand_impl(None, output_layout, (x_layout,), extra_args)
assert callable(impl), (
    f"get_expand_impl should return callable, got {type(impl)}"
)
```
```python
@patch("hyper_parallel.core.dtensor.device_mesh.dist")
def test_softmax_data_parallel_success(self, mock_dist):
    """Test softmax with data parallel."""
    mesh = self._make_2x2x2_mesh(mock_dist)
    placements = (Shard(0), Replicate(), Replicate())
    x_layout = _build_layout(mesh, placements, 3)

    output_layout = self.op.infer_layout((x_layout,), (-1,))

    assert output_layout.tensor_map == (2, -1, -1), (
        f"Expected (2, -1, -1), got {output_layout.tensor_map}"
    )

    # Since `get_expand_impl` is not overridden, it returns None by default.
    # The same applies to other test classes, so it is unnecessary to test its return value.
    assert self.op.get_expand_impl(None, output_layout, (x_layout,), (-1,)) is None

@patch("hyper_parallel.core.dtensor.device_mesh.dist")
def test_softmax_model_parallel_success(self, mock_dist):
    """Test softmax with model parallel."""
    mesh = self._make_2x2x2_mesh(mock_dist)
    placements = (Replicate(), Replicate(), Shard(2))
    x_layout = _build_layout(mesh, placements, 3)

    output_layout = self.op.infer_layout((x_layout,), (-1,))

    assert output_layout.tensor_map == (-1, -1, 0), (
        f"Expected (-1, -1, 0), got {output_layout.tensor_map}"
    )
    # No need to verify get_expand_impl here - already verified in test_softmax_data_parallel_success
```
```python
@patch("hyper_parallel.core.dtensor.device_mesh.dist")
def test_matmul_data_parallel_success(self, mock_dist):
    """Test matmul with data parallel."""
    mesh = self._make_2x2x2_mesh(mock_dist)
    # ... setup code ...

    output_layout = self.op.infer_layout((x_layout, w_layout), extra_args)

    assert output_layout.tensor_map == expected_map, f"..."

    # Must verify in every test since get_expand_impl is overridden
    impl = self.op.get_expand_impl(None, output_layout, (x_layout, w_layout), extra_args)
    assert callable(impl), f"Expected callable, got {type(impl)}"
```