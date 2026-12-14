from frobeniusrs import BinaryField, GRSCode, decode

code = GRSCode(BinaryField(0b1011), dimension=3, nodes=range(6))
original = code.encode([1, 2, 4])
masks = [1, 2, 4, 1, 2, 4]
received = [value & ~mask for value, mask in zip(original, masks)]
result = decode(code, received, masks)
print("Received:", received)
print("Masks:", masks)
print("Recovered:", result.recovered_word)
print("Status:", result.status)
print("Binary dimension:", result.dimension)
print("Selected depth:", result.optimal_depth)
assert result.status == "unique"
assert result.recovered_word == original
